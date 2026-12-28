//! ★ G-PARENT-STORY: THE BOOK OF PARENTS AGAINST A WORLD THAT MOVES (the physics track's F8-15e, ruling PH83; the step 1
//! plan's §3.123 item 3 (a)).
//!
//! Owns: a small world that is the truth, the words that it says to a gateway, and the check of the gateway's chains.
//!
//! Does NOT own: the words' own form and the sessions; the gates of `chains.rs` speak to the whole gateway.
//!
//! THE WORLD: the universe, the galaxy and System 7, which the gateway booted with; three star systems that it did not,
//! and a planet in one of them; six hulls, which fly out of the realm round them and into one beside them, a hull's bay
//! among these; five players, who walk the same ways. Now and then a hull that nobody is in leaves the world and a new
//! one comes, and another computer takes a realm over.
//!
//! THE WORDS: the orchestrator's note of each flight; the word of each player's new computer; now and then the path of a
//! home that an account stored long ago; and at each beat the gateway's questions (where the hulls stand, where a player
//! is, who serves the realms round the players) and what the orchestrator answers. In a CALM story each word is there at
//! once. In a ROUGH one it takes up to forty ticks, a note, a question or an answer in three is lost, and where a player
//! crosses again soon, the word of the realm between can be missing. ★ And now and then the cable to the orchestrator is
//! cut for up to 600 ticks, more than twice as long as the book keeps a word that nobody names: nothing of the
//! orchestrator comes, no player crosses, and after 150 ticks the sessions pause, while the hulls fly on. When the world
//! comes to rest nothing is lost any more.
//!
//! WHAT MUST HOLD:
//! - in a calm story each player's chain is the world's own, after each tick;
//! - ★ a chain that is whole never ends open while its player stays, in a pause as in play;
//! - no computer serves a realm that is not its own;
//! - twenty beats after the world came to rest each chain is the world's own;
//! - ★ after each beat the book holds the realms of the boot, the realms round the players, and what a word named in the
//!   last 256 ticks, and nothing else, however many hulls came and went; the same for the computers.
//!
//! **Example.** Seed 12: a pilot flies a hull into the bay of another one, and both notes are lost. The other hull leaves
//! System 8 meanwhile. The gateway holds each of the two hulls in the other one for some beats, asks for both, and hears
//! where they are.

use super::chains::{hull, place};
use super::*;
use vd_core::worldgen::GALAXY;

const SYSTEM: RealmId = RealmId::System(7);
/// The star systems that the boot does not name.
const FAR: [RealmId; 3] = [
    RealmId::System(8),
    RealmId::System(9),
    RealmId::System(9_999),
];
const PLANET: RealmId = RealmId::Planet(80);
const HULLS: u32 = 6;
const PLAYERS: usize = 5;
/// The gateway's beat, ticks.
const BEAT: u64 = 25;
/// How long the cable to the orchestrator is cut before the sessions pause, ticks.
const GRACE: u64 = 150;
/// The realms that the gateway booted with.
const BOOT: [RealmId; 3] = [RealmId::Universe, GALAXY, SYSTEM];

/// The dice of a story (a splitmix64 stream).
struct Dice(u64);

impl Dice {
    fn roll(&mut self, sides: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (z ^ (z >> 31)) % sides
    }

    fn one_in(&mut self, times: u64) -> bool {
        self.roll(times) == 0
    }

    fn of<T: Copy>(&mut self, choices: &[T]) -> T {
        choices[self.roll(choices.len() as u64) as usize]
    }
}

/// ★ THE TRUTH: what stands in what, who serves it, and where the players are.
struct World {
    round: BTreeMap<RealmId, RealmId>,
    computer: BTreeMap<RealmId, NodeId>,
    /// Each computer that ever ran, with its realm.
    served: BTreeMap<NodeId, RealmId>,
    players: [RealmId; PLAYERS],
    /// The number of the newest hull.
    newest: u32,
}

impl World {
    fn new() -> World {
        let far = FAR.map(|system| (system, GALAXY));
        let mut round = BTreeMap::from(far);
        round.extend([
            (GALAXY, RealmId::Universe),
            (SYSTEM, GALAXY),
            (PLANET, FAR[0]),
        ]);
        round.extend((1..=HULLS).map(|n| (hull(n), SYSTEM)));
        let mut world = World {
            round,
            computer: BTreeMap::new(),
            served: BTreeMap::new(),
            players: [SYSTEM; PLAYERS],
            newest: HULLS,
        };
        let realms: Vec<RealmId> = world.round.keys().copied().collect();
        for realm in realms.into_iter().chain([RealmId::Universe]) {
            world.takes_over(realm);
        }
        world
    }

    /// A new computer serves the realm.
    fn takes_over(&mut self, realm: RealmId) {
        let node = NodeId(2_000 + self.served.len() as u64);
        let _ = self.computer.insert(realm, node);
        let _ = self.served.insert(node, realm);
    }

    /// The realms from the universe down to `realm`.
    fn path(&self, realm: RealmId) -> Vec<RealmId> {
        let up = std::iter::successors(Some(realm), |realm| self.round.get(realm).copied());
        let mut path: Vec<RealmId> = up.collect();
        path.reverse();
        path
    }

    /// Where a thing in `realm` can go: out, or into what stands beside it. `own`: the hull that goes, which never goes
    /// into itself.
    fn ways(&self, realm: RealmId, own: Option<RealmId>) -> Vec<RealmId> {
        let beside = self
            .round
            .iter()
            .filter(|&(inner, round)| (*round == realm) & (Some(*inner) != own));
        let out = self.round.get(&realm).copied();
        // (Nothing goes out of the galaxy.)
        let out = out.filter(|out| *out != RealmId::Universe);
        out.into_iter()
            .chain(beside.map(|(inner, _)| *inner))
            .collect()
    }
}

/// A word on its way.
enum Word {
    /// The orchestrator says where a realm stood: the path to it, the computer of the realm round it, and when.
    Stands {
        path: Vec<RealmId>,
        parent_node: NodeId,
        at: u64,
    },
    /// The new computer of a player, and the realm that it serves. The player comes from the computer `source`.
    Crossed {
        player: usize,
        source: NodeId,
        realm: RealmId,
        node: NodeId,
    },
    /// The gateway asks where the realm is that a player, or a hull, stands in.
    AsksHull(RealmId),
    AsksPlayer(usize),
    /// It asks which computer serves a realm, and hears it.
    AsksServer(RealmId),
    Serves {
        realm: RealmId,
        node: NodeId,
    },
}

/// What a story held.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Told {
    flights: u32,
    crossings: u32,
    lost: u32,
    /// How many beats came in a pause, and how many logins brought an old home.
    paused: u32,
    homes: u32,
    /// How often a chain was not the world's own after a tick, and how often one ended open.
    wrong: u32,
    open: u32,
}

struct Story {
    dice: Dice,
    world: World,
    parents: Parents,
    /// Where the gateway stands each player, and in which realm each one's chain was whole after the last tick.
    stands: [RealmId; PLAYERS],
    whole: [Option<RealmId>; PLAYERS],
    /// The computers of the realms round the players, as the gateway heard last.
    heads: BTreeMap<RealmId, NodeId>,
    /// When a word last named each realm, and each computer with its realm.
    named: BTreeMap<RealmId, u64>,
    served: BTreeMap<NodeId, u64>,
    /// The paths of some homes, as they were stored.
    homes: Vec<Vec<RealmId>>,
    /// The words by the tick in which they come, and then in the order in which they were said.
    words: BTreeMap<(u64, u64), Word>,
    /// When the last word about each player comes: the words of one player keep their order.
    last: [u64; PLAYERS],
    said: u64,
    tick: u64,
    /// Whether the words take their time, and whether some are lost.
    is_slow: bool,
    loses: bool,
    /// The cable to the orchestrator is cut from the first of these ticks until the second.
    cut: (u64, u64),
    told: Told,
}

impl Story {
    fn new(seed: u64, is_rough: bool) -> Story {
        let world = World::new();
        let mut parents = Parents::default();
        parents.stand(&BOOT);
        let first = world.computer[&SYSTEM];
        parents.is_served(SYSTEM, first, TickId(0));
        Story {
            dice: Dice(seed),
            world,
            parents,
            stands: [SYSTEM; PLAYERS],
            whole: [None; PLAYERS],
            heads: BTreeMap::from([(SYSTEM, first)]),
            named: BTreeMap::new(),
            served: BTreeMap::from([(first, 0)]),
            homes: Vec::new(),
            words: BTreeMap::new(),
            last: [0; PLAYERS],
            said: 0,
            tick: 0,
            is_slow: is_rough,
            loses: is_rough,
            cut: (0, 0),
            told: Told::default(),
        }
    }

    fn is_cut(&self) -> bool {
        self.tick < self.cut.1
    }

    /// Whether the sessions pause: the cable is cut for longer than their grace.
    fn is_paused(&self) -> bool {
        self.is_cut() & (self.tick >= self.cut.0 + GRACE)
    }

    /// A word leaves; it comes at the tick `due` or later.
    fn says(&mut self, word: Word, due: u64) -> u64 {
        let slow = self.is_slow && self.dice.one_in(2);
        let late = if slow { self.dice.roll(40) } else { 0 };
        let due = due.max(self.tick + late);
        self.said += 1;
        let _ = self.words.insert((due, self.said), word);
        due
    }

    /// The same for a word that a cut can take: a note, a question or an answer.
    fn says_if_it_lives(&mut self, word: Word) {
        if self.is_cut() || (self.loses && self.dice.one_in(3)) {
            self.told.lost += 1;
        } else {
            let _ = self.says(word, self.tick);
        }
    }

    /// Where `realm` stands now, in the orchestrator's words.
    fn where_is(&self, realm: RealmId) -> Word {
        let round = self.world.round[&realm];
        Word::Stands {
            path: self.world.path(realm),
            parent_node: self.world.computer[&round],
            at: self.tick,
        }
    }

    /// The world moves: a hull flies, a player walks, a hull leaves and another one comes, a computer is replaced, an
    /// account logs in; and the cable to the orchestrator breaks.
    fn moves(&mut self) {
        if self.loses && !self.is_cut() && self.dice.one_in(700) {
            let long = 100 + self.dice.roll(500);
            self.cut = (self.tick, self.tick + long);
        }
        self.logs_in();
        let hulls = self.world.round.keys().copied();
        let hulls: Vec<RealmId> = hulls.filter(|realm| is_a_hull(*realm)).collect();
        if self.dice.one_in(12) {
            let hull = self.dice.of(&hulls);
            let ways = self.world.ways(self.world.round[&hull], Some(hull));
            // (No hull flies into one that stands in it, however deep.)
            let ways: Vec<RealmId> = ways
                .into_iter()
                .filter(|to| !self.world.path(*to).contains(&hull))
                .collect();
            if !ways.is_empty() {
                let to = self.dice.of(&ways);
                let _ = self.world.round.insert(hull, to);
                let note = self.where_is(hull);
                self.says_if_it_lives(note);
                self.told.flights += 1;
            }
        }
        // (A hand-over needs the gateway's word to the orchestrator.)
        if self.dice.one_in(6) && !self.is_cut() {
            let player = self.dice.roll(PLAYERS as u64) as usize;
            let left = self.world.players[player];
            let ways = self.world.ways(left, None);
            if !ways.is_empty() {
                let realm = self.dice.of(&ways);
                self.crosses(player, left, realm);
            }
        }
        if self.dice.one_in(200) {
            self.leaves(&hulls);
        }
        if self.dice.one_in(150) {
            let realms: Vec<RealmId> = self.world.computer.keys().copied().collect();
            let realm = self.dice.of(&realms);
            let source = self.world.computer[&realm];
            self.world.takes_over(realm);
            // (The new computer has the players of the old one, and says so.)
            for player in 0..PLAYERS {
                if self.world.players[player] == realm {
                    self.says_where(player, source);
                }
            }
        }
    }

    /// Now and then an account stores its home, and one logs in with what it stored, which can be old.
    fn logs_in(&mut self) {
        if self.dice.one_in(40) {
            let realms: Vec<RealmId> = self.world.round.keys().copied().collect();
            let path = self.world.path(self.dice.of(&realms));
            self.homes.push(path);
            let too_many = self.homes.len().saturating_sub(8);
            let _ = self.homes.drain(..too_many);
        }
        if self.dice.one_in(60) && !self.is_cut() && !self.homes.is_empty() {
            let nth = self.dice.roll(self.homes.len() as u64) as usize;
            let path = self.homes[nth].clone();
            self.parents.stored(&place(&path), TickId(self.tick));
            self.names(&path);
            self.told.homes += 1;
        }
    }

    /// A word names these realms now.
    fn names(&mut self, realms: &[RealmId]) {
        let now = self.tick;
        self.named.extend(realms.iter().map(|realm| (*realm, now)));
    }

    fn crosses(&mut self, player: usize, left: RealmId, realm: RealmId) {
        self.world.players[player] = realm;
        // (The word of the realm between is still on its way: it can be missing.)
        if (self.last[player] > self.tick) && self.dice.one_in(2) {
            let is_its =
                |word: &Word| matches!(word, Word::Crossed { player: p, .. } if *p == player);
            let newest = self.words.iter().rev().find(|(_, word)| is_its(word));
            let newest = newest.map(|(at, _)| *at);
            newest.into_iter().for_each(|at| {
                let _ = self.words.remove(&at);
            });
        }
        self.says_where(player, self.world.computer[&left]);
        self.told.crossings += 1;
    }

    /// The computer that has the player says so; the player comes from `source`.
    fn says_where(&mut self, player: usize, source: NodeId) {
        let realm = self.world.players[player];
        let word = Word::Crossed {
            player,
            source,
            realm,
            node: self.world.computer[&realm],
        };
        // (Another computer has the player only after a word of the orchestrator to this gateway.)
        self.last[player] = self.says(word, self.last[player].max(self.cut.1));
    }

    /// A hull that holds nobody and nothing leaves the world, and a new one comes into System 7.
    fn leaves(&mut self, hulls: &[RealmId]) {
        let hull_gone = self.dice.of(hulls);
        let holds = self.world.round.values().any(|round| *round == hull_gone);
        if holds | self.world.players.contains(&hull_gone) {
            return;
        }
        let _ = self.world.round.remove(&hull_gone);
        let _ = self.world.computer.remove(&hull_gone);
        self.world.newest += 1;
        let new = hull(self.world.newest);
        let _ = self.world.round.insert(new, SYSTEM);
        self.world.takes_over(new);
        let note = self.where_is(new);
        self.says_if_it_lives(note);
    }

    /// The gateway hears what is there by now, the oldest word first.
    fn hears(&mut self) {
        while let Some(first) = self.words.first_entry()
            && first.key().0 <= self.tick
        {
            let word = first.remove();
            let now = TickId(self.tick);
            match word {
                Word::Stands {
                    path,
                    parent_node,
                    at,
                } => {
                    let at = UniverseTick(at);
                    let moved = self.parents.moved(&place(&path), parent_node, at, now);
                    self.names(&path);
                    let _ = self.served.insert(parent_node, self.tick);
                    // (As `home.rs` reads the note.)
                    if let (Some(parent), Heard::Same | Heard::Moves) = moved {
                        let _ = self.heads.insert(parent, parent_node);
                    }
                }
                Word::Crossed {
                    player,
                    source,
                    realm,
                    node,
                } => {
                    // (As `shard.rs` reads the word of a player's new computer.)
                    self.parents.is_served(realm, node, now);
                    if let Some(left) = self.parents.served_by(source) {
                        self.parents.came(realm, left, now);
                    }
                    self.names(&[realm]);
                    let _ = self.served.insert(node, self.tick);
                    let _ = self.heads.insert(realm, node);
                    self.stands[player] = realm;
                }
                Word::AsksHull(realm) => {
                    // (A hull that left the world has no place.)
                    if self.world.round.contains_key(&realm) {
                        let answer = self.where_is(realm);
                        self.says_if_it_lives(answer);
                    }
                }
                Word::AsksPlayer(player) => {
                    let answer = self.where_is(self.world.players[player]);
                    self.says_if_it_lives(answer);
                }
                Word::AsksServer(realm) => {
                    if let Some(node) = self.world.computer.get(&realm).copied() {
                        self.says_if_it_lives(Word::Serves { realm, node });
                    }
                }
                Word::Serves { realm, node } => {
                    let _ = self.heads.insert(realm, node);
                }
            }
        }
    }

    /// The gateway's beat (as `window_lane.rs` does it).
    fn beats(&mut self) {
        let stood: BTreeSet<RealmId> = self.stands.into_iter().collect();
        let chains: Vec<Chain> = stood
            .iter()
            .map(|realm| self.parents.chain(*realm))
            .collect();
        let named = chains.iter().flat_map(|chain| chain.realms.iter().copied());
        let named: BTreeSet<RealmId> = named.collect();
        let (now, asks) = (TickId(self.tick), asks());
        // (Also in a pause the gateway keeps what is round the players.)
        self.heads.retain(|realm, _| named.contains(realm));
        let heads = &self.heads;
        let holds = |node, realm| heads.get(&realm) == Some(&node);
        self.parents.let_go(&named, holds, now, &asks);
        self.holds_what_it_needs(&named, asks.place_life_ticks);
        if self.is_paused() {
            // Nobody plays, so the beat asks for nothing.
            assert_eq!(self.parents.turn(&BTreeSet::new(), &asks), []);
            assert_eq!(self.parents.open_turn(&[], &asks), BTreeSet::new());
            self.told.paused += 1;
            return;
        }
        let keys = self.parents.turn(&named, &asks).into_iter();
        let asked: Vec<RealmId> = keys.filter_map(|key| key.exterior_realm()).collect();
        let open = self.parents.open_turn(&chains, &asks);
        for realm in asked {
            self.says_if_it_lives(Word::AsksHull(realm));
        }
        for realm in open {
            let there = (0..PLAYERS).filter(|player| self.stands[*player] == realm);
            let there: Vec<usize> = there.collect();
            let next = (self.tick / BEAT) as usize % there.len();
            self.says_if_it_lives(Word::AsksPlayer(there[next]));
        }
        let round = chains.iter().flat_map(|chain| chain.realms.windows(2));
        let round: BTreeSet<RealmId> = round.map(|pair| pair[0]).collect();
        for realm in round {
            self.says_if_it_lives(Word::AsksServer(realm));
        }
    }

    /// ★ WHAT THE BOOK HOLDS AFTER A BEAT (see the module's head).
    fn holds_what_it_needs(&self, named: &BTreeSet<RealmId>, life: u64) {
        let is_young = |at: Option<&u64>| at.is_some_and(|at| self.tick - at <= life);
        let needs = |realm: &RealmId| {
            BOOT.contains(realm) | named.contains(realm) | is_young(self.named.get(realm))
        };
        let extra: Vec<RealmId> = self
            .parents
            .realms()
            .filter(|realm| !needs(realm))
            .collect();
        assert_eq!(extra, [], "at {}", self.tick);
        let boot = self.parents.chain(SYSTEM);
        assert_eq!((boot.realms.as_slice(), boot.is_open), (&BOOT[..], false));
        for (node, realm) in &self.world.served {
            let is_needed = is_young(self.served.get(node)) | (self.heads.get(realm) == Some(node));
            let is_known = self.parents.served_by(*node).is_some();
            assert!(is_needed | !is_known, "{node:?} at {}", self.tick);
        }
    }

    /// One tick; `moves` while the world is not at rest.
    fn tick(&mut self, moves: bool) {
        self.tick += 1;
        if moves {
            self.moves();
        }
        self.hears();
        if self.tick.is_multiple_of(BEAT) {
            self.beats();
            self.hears();
        }
        self.looks();
    }

    /// ★ WHAT MUST HOLD after a tick (see the module's head).
    fn looks(&mut self) {
        for player in 0..PLAYERS {
            let stands = self.stands[player];
            let chain = self.parents.chain(stands);
            let was_whole = self.whole[player] == Some(stands);
            assert!(!(was_whole & chain.is_open), "{}: {chain:?}", self.tick);
            self.whole[player] = (!chain.is_open).then_some(stands);
            let is_right = self.is_right(player);
            assert!(is_right | self.is_slow, "{}: {chain:?}", self.tick);
            self.told.wrong += u32::from(!is_right);
            self.told.open += u32::from(chain.is_open);
        }
        for (node, realm) in &self.world.served {
            let heard = self.parents.served_by(*node);
            assert!(heard.is_none_or(|heard| heard == *realm), "{node:?}");
        }
    }

    fn is_right(&self, player: usize) -> bool {
        let realms = self.world.path(self.world.players[player]);
        let truth = Chain {
            realms,
            is_open: false,
        };
        self.parents.chain(self.stands[player]) == truth
    }
}

fn is_a_hull(realm: RealmId) -> bool {
    DirectoryKey::exterior_of(realm).is_some()
}

/// One story: 3 000 ticks, and twenty beats of rest in which nothing is lost.
fn story(seed: u64, is_rough: bool) -> Told {
    let mut story = Story::new(seed, is_rough);
    for _ in 0..3_000 {
        story.tick(true);
    }
    let told = story.told;
    (story.loses, story.cut) = (false, (0, 0));
    for _ in 0..20 * BEAT {
        story.tick(false);
    }
    for player in 0..PLAYERS {
        let chain = story.parents.chain(story.stands[player]);
        assert!(story.is_right(player), "seed {seed}: {chain:?}");
    }
    told
}

/// The sum of a number over the stories.
fn all(told: &[Told], of: fn(&Told) -> u32) -> u32 {
    told.iter().map(of).sum()
}

/// ★ G-PARENT-STORY, CALM (written before its run): where each word is there at once, each player's chain is the world's
/// own after each tick (see the module's head).
///
/// PREDICTED: PASSES.
#[test]
fn g_parent_story_calm_each_chain_is_the_worlds_own_at_each_tick() {
    let told: Vec<Told> = (0..20).map(|seed| story(seed, false)).collect();
    println!("{told:?}");
    let [flights, crossings] =
        [|t: &Told| t.flights, |t: &Told| t.crossings].map(|of| all(&told, of));
    assert!(flights.min(crossings) > 2_000, "{flights} {crossings}");
    assert!(all(&told, |t| t.homes) > 200, "old homes are read");
    assert_eq!(all(&told, |t| t.wrong + t.open + t.lost + t.paused), 0);
}

/// ★ G-PARENT-STORY, ROUGH (written before its run): words come late, out of their order, or never, and the cable to the
/// orchestrator breaks for longer than the book keeps a word that nobody names. No whole chain opens while its player
/// stays, and twenty beats after the world came to rest each player's chain is the world's own.
///
/// PREDICTED: PASSES; and FAILS where the beat asks for nothing, where a pause names nobody, and where nothing leaves
/// the book.
#[test]
fn g_parent_story_rough_every_chain_comes_right_after_late_and_lost_words() {
    let told: Vec<Told> = (0..60).map(|seed| story(seed, true)).collect();
    println!("{told:?}");
    assert!(all(&told, |t| t.lost) > 1_000, "many words are lost");
    assert!(all(&told, |t| t.wrong) > 1_000, "and many chains are wrong");
    assert!(all(&told, |t| t.open) > 100, "and some end open");
    assert!(all(&told, |t| t.paused) > 500, "and the sessions pause");
}
