//! ★ WHO HAS WHOM IN RANGE, BY THE WORD OF THE OLDER PASS (F8-17b, rule (l); ruling PH83; the step 1 plan's §3.128):
//! G-RANGE-SAME.
//!
//! The older pass kept one latch for each pair of a looker and a child, and asked each looker about each child at each tick. It was
//! slow and plain. It stays here as the specification: random star systems are judged by it and by the lists of
//! [`crate::stub::ranges`], and at each tick the two must say the same words to everybody, in the same order.
//!
//! The two differ in three points, and the specification states the new ones:
//! - Where nobody looks, each list goes. (Before, the latches stood until somebody looked again.)
//! - A child that nobody can have in range by its band, that stands and that does not look itself is nobody's. (Before, it was
//!   asked about where it was a ship.)
//! - A child hears how near the nearest of the lookers is that have it in range. (Before, any looker of the realm counted, so a
//!   crewed ship heard twice a second that somebody looks in from 300 000 km away.)
//!
//! ★ And it states rule (m): a wish that stands is said at the child's own turn of each beat (the turn is the lists' own), and "empty" in the tick in
//! which it becomes so and at each beat. (Before, both went at each tick.)
//!
//! ★ And stage S4t: a window is told its whole list where that is due ([`WholeDue`]), and else what changed. (Before, each keep-alive brought the whole list.)

use super::held_lists::{HeldList, WholeDue, number_of};
use super::long_gap::system_rig_with;
use super::*;
use crate::stub::aoi::{AoiObserver, ObserverOrigin, SaidEmpty, lookers_of};
use crate::stub::authored::{AuthoredMotion, MovingChildren};
use crate::stub::ranges::Ranges;
use crate::stub::relay::{InterestEntry, InterestHeld, emit_realm_interest};
use bevy_ecs::schedule::Schedule;
use vd_core::geometry::AoiConfig;
use vd_core::glam::DQuat;
use vd_core::pose::Tier;
use vd_core::rng::SplitMix64;

// ---- The older pass, as it was ----------------------------------------------------------------------------------------------------

/// One direct child's state for one looker: `was_in` (it was in range) and for how many ticks it is still held.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct AoiState {
    pub(super) was_in: bool,
    pub(super) grace_remaining: u32,
}

/// How near ONE looker is to a child: the LESSER of the distance now and of the one where its own speed leads it to in the time in
/// which a realm starts. Both ends are places on the lattice.
pub(super) fn occupant_child_dist(
    occ_pos: LatticePos,
    occ_vel: DVec3,
    child_pos: LatticePos,
    tier: Tier,
    horizon_s: f64,
) -> f64 {
    let to_child = child_pos.delta_m(occ_pos, tier);
    let live = to_child.length();
    let pred = (to_child - occ_vel * horizon_s).length();
    live.min(pred)
}

/// The word about a child: the union over its lookers.
pub(super) fn union_verb(was: bool, now: bool) -> Option<DemandVerb> {
    match (was, now) {
        (false, true) => Some(DemandVerb::SpinUp),
        (true, true) => Some(DemandVerb::KeepAlive),
        (_, false) => None,
    }
}

/// One looker's latch for one child: in range, out of it and held for its grace, gone.
pub(super) fn aoi_transition(
    state: AoiState,
    now_in: bool,
    grace_ticks: u32,
) -> (Option<DemandVerb>, Option<AoiState>) {
    match (state.was_in, now_in) {
        (false, true) => (
            Some(DemandVerb::SpinUp),
            Some(AoiState {
                was_in: true,
                grace_remaining: grace_ticks,
            }),
        ),
        (true, true) => (
            Some(DemandVerb::KeepAlive),
            Some(AoiState {
                was_in: true,
                grace_remaining: grace_ticks,
            }),
        ),
        (true, false) => {
            if state.grace_remaining > 0 {
                (
                    Some(DemandVerb::KeepAlive),
                    Some(AoiState {
                        was_in: true,
                        grace_remaining: state.grace_remaining - 1,
                    }),
                )
            } else {
                (None, None) // drop the key; NO TearDown
            }
        }
        (false, false) => (None, None),
    }
}

/// A message as it is compared: to whom, on which lane, and what it says.
pub(super) type Word = (NodeId, MsgClass, String);

/// A window of lookers as the older pass knew it: the ones who are inside of that realm. (F8-17b, rule (n): of the players of the window's gateway
/// where that is the judging realm itself.)
#[derive(Debug)]
pub(super) struct Told {
    pub(super) inside: RealmId,
    /// The list as this realm told it since the window opened here.
    pub(super) list: BTreeSet<RealmId>,
    pub(super) due: WholeDue,
    /// What the gateway holds, by the words alone.
    pub(super) held: HeldList,
    /// Whether the gateway holds nobody whom this realm does not know of: not where it came with a list of its own, until the next whole list.
    pub(super) is_exact: bool,
}

impl Told {
    /// The gateway says the window again, and the number of the list that it holds. `is_new`: this realm had let go of the window.
    fn is_said_again(&mut self, held: Option<u64>, is_new: bool, (now, life): (TickId, u64)) {
        if is_new {
            self.due = WholeDue::opened(held, now, life);
            self.list.clear();
            self.is_exact = false;
        } else {
            self.due.hears(held, now);
        }
    }

    /// The realm says `list` in the tick `now`. Whether it has to say the whole one.
    pub(super) fn says(&mut self, list: BTreeSet<RealmId>, now: TickId) -> bool {
        let is_whole = self.due.says(number_of(&list), now);
        self.is_exact |= is_whole;
        self.list = list;
        is_whole
    }
}

/// The older pass with its memory.
#[derive(Debug, Default)]
pub(super) struct Spec {
    latches: BTreeMap<(ObserverId, RealmId), AoiState>,
    interest: BTreeSet<RealmId>,
    was_occupied: bool,
    said_empty: bool,
    pub(super) windows: BTreeMap<(NodeId, WindowId), Told>,
    /// The words of this tick that say a wish again: where each one stands, and of which child.
    again: Vec<(usize, RealmId)>,
}

impl Spec {
    /// Whom `looker` has in range by the older pass.
    pub(super) fn list_of(&self, looker: ObserverId) -> BTreeSet<RealmId> {
        let pairs = self.latches.keys();
        let own = pairs.filter(|(of, _)| *of == looker);
        own.map(|(_, child)| *child).collect()
    }

    /// What the older pass says in this tick, of the world as the new one finds it.
    pub(super) fn said(&mut self, world: &World) -> Vec<Word> {
        let config = world.resource::<StubConfig>();
        let clock = world.resource::<ClockSample>();
        let (local, tick) = (clock.local_tick, clock.universe_tick);
        let regions = world.resource::<RealmRegions>();
        let book = world.resource::<Placements>().0.head(config.realm);
        let book = book.expect("the places of this tick");
        let driven = world.resource::<MovingChildren>();
        let owned = world.resource::<OwnedTransients>();
        let nodes = world.resource::<ChildRealmNodes>();
        let fence = world.resource::<RealmAuthority>().0.expect("the lease");
        let ttl = retain_ttl_ticks(config);
        let mut bits = world.resource::<ChildLiveness>().0.clone();
        bits.retain(|_, e| ttl_alive(e.last_seen, local, ttl));
        let outside = world.resource::<InterestHeld>().0;
        let outside = InterestHeld(outside.filter(|e| ttl_alive(e.seen, local, ttl)));
        let windows = world.resource::<OpenWindows>();
        let lookers = lookers_of(
            config,
            local,
            (regions, book),
            (world.resource(), world.resource(), owned),
            &bits,
            windows,
            &outside,
        );
        let (mut outbox, mut stats) = (OutboundBox::default(), StubStats::default());
        let own_coord = &config.own_coord;
        let beat = local.0.is_multiple_of(aoi_recheck_cadence(config));
        let heads_due = head_reads_due(config, regions, clock);
        if let Some(key) = parent_headread_due(config, regions, clock) {
            let read = InterShardFlow::Directory(DirectoryOp::HeadRead { key });
            outbox.push_flow(config.orchestrator, MsgClass::Saga, &read);
        }
        let is_occupancy = |o: &AoiObserver| o.origin == ObserverOrigin::Occupancy;
        let occupied = lookers.iter().any(is_occupancy) | owned.still().any_awake();
        self.was_occupied &= occupied;
        self.again.clear();
        if (occupied == self.said_empty) | (beat & !occupied) {
            self.said_empty = !occupied;
            let verbs = [DemandVerb::Empty, DemandVerb::KeepAlive];
            push_demand(
                &mut outbox,
                config.orchestrator,
                own_coord,
                own_coord.clone(),
                fence,
                verbs[usize::from(occupied)],
                tick,
                &mut stats,
            );
        }
        let parent = world.resource::<ParentRealmNode>().0;
        let says = occupied & (beat | !self.was_occupied);
        if let Some(parent) = parent.filter(|_| says) {
            let bit = InterShardFlow::ChildLive(vd_wire::intershard::ChildLive {
                child: own_coord.clone(),
                fence,
                at: tick,
            });
            outbox.push_flow(parent, MsgClass::SignalDelta, &bit);
            self.was_occupied = true;
        }
        if lookers.is_empty() {
            self.latches.clear();
            return words_of(&outbox);
        }
        let horizon_s = f64::from(config.boot_ticks_p99) * config.tick_dt_s;
        let tier = config.frame.tier();
        let mut in_range: BTreeMap<ObserverId, BTreeSet<RealmId>> = BTreeMap::new();
        let mut asked = BTreeSet::new();
        // (A ship that came behind the places of this tick has no row in its book.)
        let children = regions.direct_children(config.realm).map(|r| r.realm);
        let children = regions
            .child_rows_for(config.realm, book, children)
            .into_iter();
        let children: BTreeMap<RealmId, _> = children.map(|row| (row.0.realm, row)).collect();
        for (child, (region, pose)) in children {
            let looks = lookers.iter().any(|o| o.id == ObserverId::Child(child));
            let stands = !regions.child_moves(child)
                & !driven.moves(child)
                & (regions.lift_of(child) == DVec3::ZERO);
            // (The second stated point: nobody has this one in range.)
            let is_nobodys = stands & !looks & (region.aoi.spin_up_r_m() <= 0.0);
            let latches = &mut self.latches;
            let latch = |of: ObserverId| latches.get(&(of, child));
            let was = lookers
                .iter()
                .any(|o| latch(o.id).is_some_and(|s| s.was_in));
            let mut now = false;
            let mut near_m = f64::INFINITY;
            for o in lookers.iter().filter(|_| !is_nobodys) {
                asked.insert((o.id, child));
                let raw = occupant_child_dist(o.pos, o.vel, pose.pos, tier, horizon_s);
                let dist = match o.outside_from_m {
                    Some(from_m) => (from_m - raw).max(0.0),
                    None => (raw - o.reach).max(0.0),
                };
                let state = latches.get(&(o.id, child)).copied().unwrap_or_default();
                let now_in = region.aoi.in_range_padded(state.was_in, dist, o.pad_m);
                let (_, next) = aoi_transition(state, now_in, region.aoi.grace_ticks());
                match next {
                    Some(state) => {
                        now = true;
                        // (The third stated point: of those who have it in range.)
                        if o.id != ObserverId::Child(child) {
                            near_m = near_m.min(dist);
                        }
                        in_range.entry(o.id).or_default().insert(child);
                        latches.insert((o.id, child), state);
                    }
                    None => {
                        latches.remove(&(o.id, child));
                    }
                }
            }
            let child_coord = own_coord.child(region_level(region));
            let verb = union_verb(was, now);
            if let Some(verb) = verb {
                let says_it_again = verb == DemandVerb::KeepAlive;
                self.again
                    .extend(says_it_again.then_some((outbox.0.len(), child)));
                push_demand(
                    &mut outbox,
                    config.orchestrator,
                    own_coord,
                    child_coord.clone(),
                    fence,
                    verb,
                    tick,
                    &mut stats,
                );
            }
            if heads_due & (verb.is_some() | bits.contains_key(&child)) {
                let key = DirectoryKey::Realm(child);
                let read = InterShardFlow::Directory(DirectoryOp::HeadRead { key });
                outbox.push_flow(config.orchestrator, MsgClass::Saga, &read);
            }
            emit_realm_interest(
                now,
                child,
                &child_coord,
                nodes.0.get(&child),
                near_m,
                beat,
                &mut self.interest,
                fence,
                tick,
                &mut outbox,
                &mut stats,
            );
        }
        self.latches.retain(|pair, _| asked.contains(pair));
        let own = config.realm;
        self.interest
            .retain(|child| regions.direct_child(own, *child).is_some());
        let here = (own, local);
        self.tells_the_windows(here, world.resource(), (&lookers, &in_range), &mut outbox);
        words_of(&outbox)
    }

    /// Each window's list: of the players of its gateway together, or of the child that it looks out of. The gateway hears these words, and the end of a whole
    /// list, which the realm says behind them.
    fn tells_the_windows(
        &mut self,
        (here, now): (RealmId, TickId),
        dots: &Dots,
        (lookers, in_range): (&[AoiObserver], &BTreeMap<ObserverId, BTreeSet<RealmId>>),
        outbox: &mut OutboundBox,
    ) {
        for ((gateway, window), told) in &mut self.windows {
            let is_its_own = |o: &&AoiObserver| match o.id {
                ObserverId::Dot(session) => {
                    (told.inside == here) & (dots.0[&session].gateway == *gateway)
                }
                id => id == ObserverId::Child(told.inside),
            };
            let own: Vec<&AoiObserver> = lookers.iter().filter(is_its_own).collect();
            if own.is_empty() {
                continue; // nobody was judged for it
            }
            let lists = own.iter().filter_map(|o| in_range.get(&o.id));
            let list: BTreeSet<RealmId> = lists.flatten().copied().collect();
            let before = std::mem::take(&mut told.list);
            let is_whole = told.says(list.clone(), now);
            let before = if is_whole { BTreeSet::new() } else { before };
            let added: Vec<RealmId> = list.difference(&before).copied().collect();
            let removed: Vec<RealmId> = before.difference(&list).copied().collect();
            let beginning = is_whole.then(|| (vec![], vec![]));
            let is_changed = !added.is_empty() | !removed.is_empty();
            let change = is_changed.then_some((added, removed));
            for (added, removed) in beginning.into_iter().chain(change) {
                told.held.hear_names(&added, &removed);
                let window = *window;
                let word = ShardToGateway::WindowMembership {
                    window,
                    added,
                    removed,
                };
                crate::stub::session::push_session_reply(outbox, *gateway, &word);
            }
            if is_whole {
                told.held.hear_rows(&[]);
            }
        }
    }
}

/// The messages of an outbox, read.
fn words_of(outbox: &OutboundBox) -> Vec<Word> {
    let read = |class: MsgClass, bytes: &[u8]| {
        if class == MsgClass::Control {
            format!("{:?}", postcard::from_bytes::<ShardToGateway>(bytes))
        } else {
            format!("{:?}", postcard::from_bytes::<InterShardFlow>(bytes))
        }
    };
    let words = outbox.0.iter();
    words
        .map(|(to, class, bytes, _)| (*to, *class, read(*class, bytes)))
        .collect()
}

// ---- The random star systems ------------------------------------------------------------------------------------------------------

/// How far from the middle things are, metres.
pub(super) const WIDE_M: f64 = 120_000.0;
const GATEWAYS: u64 = 3;

/// A star system in which ships come and go, fly, rest and stand, with players, crates, crews and windows; and the specification that
/// hears the same.
pub(super) struct Skies {
    pub(super) rig: Rig,
    pub(super) spec: Spec,
    pub(super) dice: SplitMix64,
    pub(super) t: u64,
    ships: u32,
    here: Vec<RealmId>,
    crewed: BTreeSet<RealmId>,
    players: u64,
    crates: u32,
    windows: u64,
    /// The middles of the groups of ships ([`Skies::crowded`]).
    groups: Vec<DVec3>,
    /// How many ships are here at the most.
    most: usize,
    places: Schedule,
    interest: Schedule,
}

fn station(n: u64) -> RealmId {
    RealmId::Station(n)
}

fn a_ship(n: u32) -> RealmId {
    RealmId::Ship(EntityId::pack(EntityKind::Ship, 1, 7, n))
}

impl Skies {
    pub(super) fn new(seed: u64, kind: NodeKind) -> Skies {
        let config = StubConfig {
            boot_ticks_p99: 20,
            ..config()
        };
        let mut rig = system_rig_with(kind, config);
        rig.world.insert_resource(ParentRealmNode(Some(ANCESTOR)));
        rig.world.resource_mut::<RealmAuthority>().0 = Some(Fence(1));
        let mut dice = SplitMix64::new(seed);
        // The own realm, eight stations (each fourth one with no range), and the planet of the rig, which a function of the time
        // moves.
        let stations = (0..8).map(|n| RealmRegion {
            aoi: a_band(&mut dice, n % 4 == 0),
            ..region_box(
                station(n),
                Some(OWN_REALM),
                a_place(&mut dice, WIDE_M),
                DVec3::splat(200.0),
            )
        });
        let mut regions = rig.world.resource_mut::<RealmRegions>();
        for station in stations {
            regions.adopt_child(station);
        }
        let one = |systems: fn(&mut Schedule)| {
            let mut schedule = Schedule::default();
            systems(&mut schedule);
            schedule
        };
        let places = one(|s| {
            s.add_systems(author_placements);
        });
        let interest = one(|s| {
            s.add_systems(evaluate_realm_aoi);
        });
        // (The rig went through some ticks with nobody there.)
        let spec = Spec {
            said_empty: rig.world.resource::<SaidEmpty>().0,
            ..Spec::default()
        };
        Skies {
            rig,
            spec,
            dice,
            t: 1_000,
            ships: 0,
            here: Vec::new(),
            crewed: BTreeSet::new(),
            players: 0,
            crates: 0,
            windows: 0,
            groups: Vec::new(),
            most: 14,
            places,
            interest,
        }
    }

    /// ★ A crowded star system: three groups of forty ships far from each other, each one half of ships that stand and half of ships
    /// that fly on together, and pilots who fly through them. The ships are seen from near by alone, so each group has nodes of its own in the
    /// index, and a look passes over most of them. (With fewer than 33 ships an index is one node, and it is always handed out.)
    pub(super) fn crowded(seed: u64, kind: NodeKind) -> Skies {
        let mut skies = Skies::new(seed, kind);
        skies.most = 135;
        for _ in 0..3 {
            let middle = a_place(&mut skies.dice, WIDE_M);
            let together = a_place(&mut skies.dice, 2_000.0);
            skies.groups.push(middle);
            for n in 0..40 {
                let place = middle + a_place(&mut skies.dice, 2_000.0);
                let band = a_narrow_band(&mut skies.dice);
                let ship = skies.comes(place, band);
                if n < 20 {
                    let vel = together + a_place(&mut skies.dice, 50.0);
                    skies.flies(ship, vel);
                }
            }
        }
        skies
    }

    /// How somebody at `from` flies on: anywhere, one in four twenty times as fast (what it is let go at follows its own speed then). In a
    /// crowded star system one in two flies at a group, to be in its middle in one to six seconds.
    fn a_way(&mut self, from: DVec3) -> DVec3 {
        let groups = self.groups.len() as u64;
        if groups > 0 && self.one_in(2) {
            let middle = self.groups[self.dice.range_u64(0, groups) as usize];
            return (middle - from) / self.dice.range_u64(1, 7) as f64;
        }
        let times = if self.one_in(4) { 20.0 } else { 1.0 };
        a_place(&mut self.dice, 6_000.0) * times
    }

    /// Where `ship` is, metres from the middle of the star system.
    fn place_of(&self, ship: RealmId) -> DVec3 {
        let flies = self.rig.world.resource::<MovingChildren>().motion_of(ship);
        let stands = self
            .rig
            .world
            .resource::<RealmRegions>()
            .stood_place(ship)
            .0;
        let place = flies.map_or(stands, |motion| motion.place());
        place.delta_m(LatticePos::ORIGIN, Tier::Fine)
    }

    fn one_in(&mut self, n: u64) -> bool {
        self.dice.range_u64(0, n) == 0
    }

    /// One of the ships that are here.
    fn any_ship(&mut self) -> Option<RealmId> {
        let n = self.here.len() as u64;
        (n > 0).then(|| self.here[self.dice.range_u64(0, n) as usize])
    }

    fn now(&self) -> TickId {
        self.rig.world.resource::<ClockSample>().local_tick
    }

    /// The clock goes on by one tick.
    pub(super) fn next_tick(&mut self) {
        self.goes_on(1);
    }

    /// The next tick of a computer that is too slow: the clock goes on by `covers` ticks.
    pub(super) fn goes_on(&mut self, covers: u64) {
        self.t += covers;
        let mut clock = self.rig.world.resource_mut::<ClockSample>();
        clock.universe_tick = UniverseTick(self.t);
        clock.local_tick = TickId(self.t - 90);
    }

    /// A new ship stands at `place`.
    pub(super) fn comes(&mut self, place: DVec3, band: AoiConfig) -> RealmId {
        self.ships += 1;
        let ship = a_ship(self.ships);
        let region = RealmRegion {
            aoi: band,
            ..region_box(ship, Some(OWN_REALM), place, DVec3::splat(50.0))
        };
        let mut regions = self.rig.world.resource_mut::<RealmRegions>();
        regions.adopt_child(region);
        self.here.push(ship);
        ship
    }

    /// `ship` leaves this realm.
    pub(super) fn goes(&mut self, ship: RealmId) {
        self.here.retain(|s| *s != ship);
        let world = &mut self.rig.world;
        world.resource_mut::<MovingChildren>().release(ship);
        world.resource_mut::<RealmRegions>().release_child(ship);
    }

    /// `ship` flies from where it stands, or on from where it is.
    pub(super) fn flies(&mut self, ship: RealmId, vel: DVec3) {
        let place = self.rig.world.resource::<RealmRegions>();
        let place = place.stood_place(ship).0;
        self.rig
            .world
            .resource_mut::<RealmRegions>()
            .set_lift(ship, DVec3::ZERO);
        let motion = AuthoredMotion::new(place, vel, DQuat::IDENTITY, DVec3::ZERO, Tier::Fine);
        let mut book = self.rig.world.resource_mut::<MovingChildren>();
        book.adopt(ship, motion, UniverseTick(self.t - 1));
    }

    /// What happens to the ships before a tick.
    pub(super) fn ships_do(&mut self) {
        if self.one_in(5) {
            let is_inert = self.one_in(8);
            let band = a_band(&mut self.dice, is_inert);
            let place = a_place(&mut self.dice, WIDE_M);
            let ship = self.comes(place, band);
            let node = NodeId(30_000 + u64::from(self.ships));
            if !self.one_in(4) {
                let mut nodes = self.rig.world.resource_mut::<ChildRealmNodes>();
                nodes.0.insert(ship, node);
            }
            if self.one_in(2) {
                let vel = a_place(&mut self.dice, 4_000.0);
                self.flies(ship, vel);
            }
        }
        let is_leaving = self.here.len() > self.most || self.one_in(9);
        if is_leaving && let Some(ship) = self.any_ship() {
            self.goes(ship);
        }
        if self.one_in(3)
            && let Some(ship) = self.any_ship()
        {
            let moves = self.rig.world.resource::<MovingChildren>().moves(ship);
            let vel = self.a_way(self.place_of(ship));
            if !moves {
                self.flies(ship, vel);
            } else if self.one_in(2) {
                // It rests: its place is the realm's own word from now on.
                let mut book = self.rig.world.resource_mut::<MovingChildren>();
                let motion = book.motion_of(ship).expect("it moves");
                book.release(ship);
                let mut regions = self.rig.world.resource_mut::<RealmRegions>();
                regions.rest_at(ship, motion.place(), motion.orient());
            } else {
                self.rig
                    .world
                    .resource_mut::<MovingChildren>()
                    .release(ship);
                self.flies(ship, vel);
            }
        }
        if self.one_in(4)
            && let Some(ship) = self.any_ship()
        {
            let moves = self.rig.world.resource::<MovingChildren>().moves(ship);
            let lift = a_place(&mut self.dice, 900.0);
            let lands = self.one_in(2);
            let mut regions = self.rig.world.resource_mut::<RealmRegions>();
            if !moves & lands {
                regions.fold_lift(ship);
            } else if !moves {
                regions.set_lift(ship, lift);
            }
        }
        if self.one_in(6)
            && let Some(ship) = self.any_ship()
        {
            let most_m = if self.groups.is_empty() {
                60_000
            } else {
                4_000
            };
            let reach = self.dice.range_u64(500, most_m);
            let at = (Fence(1), UniverseTick(self.t));
            let mut regions = self.rig.world.resource_mut::<RealmRegions>();
            regions.set_child_reach(ship, at, reach, 0);
        }
        if self.one_in(150) {
            // The realm's table is planted anew, as a start does it.
            let world = &mut self.rig.world;
            let older = world.resource::<RealmRegions>();
            let own = RealmId::System(7);
            let above = [ROOT_REALM, own];
            let rows = above.iter().filter_map(|r| older.region_of(*r));
            let children = older
                .direct_children(own)
                .filter(|r| !older.child_moves(r.realm));
            let all: Vec<RealmRegion> = rows.chain(children).copied().collect();
            let lifts: Vec<(RealmId, DVec3)> = all
                .iter()
                .map(|r| (r.realm, older.lift_of(r.realm)))
                .collect();
            let mut newer = RealmRegions::new(all).with_own_realm(own);
            for (child, lift) in lifts {
                newer.set_lift(child, lift);
            }
            world.insert_resource(newer);
        }
    }

    /// What happens to those who look.
    pub(super) fn lookers_do(&mut self) {
        if self.one_in(3)
            && let Some(ship) = self.any_ship()
            && !self.crewed.insert(ship)
        {
            self.crewed.remove(&ship);
        }
        for ship in self.crewed.clone() {
            // (A crew's word can be lost, or its ship is gone while the word is still on its way.)
            if !self.one_in(5) {
                inject_bit(&mut self.rig, ship);
            }
        }
        if (self.players < 3) | self.one_in(20) {
            self.players += 1;
            let place = a_place(&mut self.dice, WIDE_M);
            let (session, entity) = (
                SessionId(u128::from(self.players)),
                player(self.players as u32),
            );
            insert_owned_dot(&mut self.rig, session, entity, place);
            let vel = self.a_way(place);
            let gateway = NodeId(20_000 + self.dice.range_u64(0, GATEWAYS));
            let mut dots = self.rig.world.resource_mut::<Dots>();
            let dot = dots.0.get_mut(&session).expect("the player");
            dot.pose.vel = vel;
            dot.gateway = gateway;
        }
        let sessions: Vec<SessionId> = {
            let dots = self.rig.world.resource::<Dots>();
            dots.0.keys().copied().collect()
        };
        for session in sessions {
            let (turns, leaves, moves_over) = (self.one_in(12), self.one_in(60), self.one_in(40));
            let from = self.rig.world.resource::<Dots>().0[&session].pose.pos;
            let vel = self.a_way(from.delta_m(LatticePos::ORIGIN, Tier::Fine));
            let gateway = NodeId(20_000 + self.dice.range_u64(0, GATEWAYS));
            let mut dots = self.rig.world.resource_mut::<Dots>();
            let dot = dots.0.get_mut(&session).expect("the player");
            let way = dot.pose.vel * 0.05;
            dot.pose.pos = dot.pose.pos.translated(way, Tier::Fine);
            if turns {
                dot.pose.vel = vel;
            }
            if moves_over {
                dot.gateway = gateway;
            }
            if leaves {
                dots.0.remove(&session);
            }
        }
        if self.one_in(12) {
            self.crates += 1;
            let mut thing = a_crate(a_place(&mut self.dice, WIDE_M));
            thing.pose.vel = a_place(&mut self.dice, 500.0);
            let id = EntityId::pack(EntityKind::Debris, 1, 7, self.crates);
            let mut book = self.rig.world.resource_mut::<OwnedTransients>();
            book.0.insert(id, thing);
        }
        if self.one_in(15) && self.crates > 0 {
            let n = self.dice.range_u64(1, u64::from(self.crates) + 1) as u32;
            let id = EntityId::pack(EntityKind::Debris, 1, 7, n);
            let mut book = self.rig.world.resource_mut::<OwnedTransients>();
            if book.0.contains_key(&id) {
                book.rest(id, Vec::new());
            } else {
                book.1.sleep(id);
            }
        }
        self.windows_do();
        if self.one_in(10) {
            let is_near = !self.one_in(3);
            let from_m = self.dice.range_u64(0, 2 * WIDE_M as u64) as f64;
            let (now, at) = (self.now(), UniverseTick(self.t));
            self.rig.world.resource_mut::<InterestHeld>().0 = Some(InterestEntry {
                fence: Fence(1),
                at,
                seen: now,
                from_m: is_near.then_some(from_m),
            });
        }
    }

    /// The gateways open windows, say them again and close them. ★ A gateway says the number of the list that it holds, and one of four times that it holds none.
    /// One of sixteen times this realm had let go of the window, and it opens anew. (None of that is a draw of the dice, so the stories are the ones from before.)
    fn windows_do(&mut self) {
        if self.one_in(6) {
            let of_a_child = !self.one_in(3);
            let ship = self.any_ship().filter(|_| of_a_child);
            let gateway = NodeId(20_000 + self.dice.range_u64(0, GATEWAYS));
            self.opens(gateway, ship.unwrap_or(OWN_REALM));
        }
        let ids: Vec<_> = self.spec.windows.keys().copied().collect();
        let now = self.now_and_life();
        for id in ids {
            let (is_kept, closes) = (self.one_in(10), self.one_in(50));
            let draw = (self.t + id.1.0) % 16;
            let mut windows = self.rig.world.resource_mut::<OpenWindows>();
            let told = self.spec.windows.get_mut(&id).expect("open");
            if is_kept {
                let is_let_go = (draw == 5) && windows.close(id);
                let held = told.held.number().filter(|_| !draw.is_multiple_of(4));
                let is_new = windows.open(id, WindowScope::Child(told.inside), held, now);
                assert_eq!(is_new, is_let_go);
                told.is_said_again(held, is_new, now);
            }
            if closes {
                assert!(windows.close(id));
                self.spec.windows.remove(&id);
            }
        }
    }

    /// The local tick, and the life of a window.
    fn now_and_life(&self) -> (TickId, u64) {
        let config = self.rig.world.resource::<StubConfig>();
        (self.now(), window_life_ticks(config))
    }

    /// `gateway` opens a window for the lookers who are in the realm `inside`.
    pub(super) fn opens(&mut self, gateway: NodeId, inside: RealmId) {
        self.windows += 1;
        let id = (gateway, WindowId(self.windows));
        let (now, life) = self.now_and_life();
        let mut windows = self.rig.world.resource_mut::<OpenWindows>();
        assert!(windows.open(id, WindowScope::Child(inside), None, (now, life)));
        let told = Told {
            inside,
            list: BTreeSet::new(),
            due: WholeDue::opened(None, now, life),
            held: HeldList::of(WindowScope::Child(inside)),
            is_exact: true,
        };
        self.spec.windows.insert(id, told);
    }

    /// The places of this tick, then the words of both.
    pub(super) fn hears(&mut self) -> (Vec<Word>, Vec<Word>) {
        self.stands();
        self.says()
    }

    /// The realm writes the places of this tick.
    pub(super) fn stands(&mut self) {
        self.places.run(&mut self.rig.world);
    }

    /// What the lists say in this tick, and what the older pass says: of a wish that it says again only what has its turn in this tick.
    fn says(&mut self) -> (Vec<Word>, Vec<Word>) {
        let mut expected = self.spec.said(&self.rig.world);
        self.rig.world.resource_mut::<OutboundBox>().0.clear();
        self.interest.run(&mut self.rig.world);
        let said = words_of(self.rig.world.resource::<OutboundBox>());
        let (local, beat) = (
            self.rig.world.resource::<ClockSample>().local_tick.0,
            aoi_recheck_cadence(self.rig.world.resource::<StubConfig>()),
        );
        let ranges = self.rig.world.resource::<Ranges>();
        for (at, child) in self.spec.again.iter().rev() {
            if !(local + ranges.turn_of(*child)).is_multiple_of(beat) {
                expected.remove(*at);
            }
        }
        (said, expected)
    }

    /// What the messages of a tick do to the ships: they come behind the places of the tick, so a ship that flies in with them has no
    /// place in its book.
    pub(super) fn the_messages_do(&mut self) {
        if self.one_in(6) {
            let band = a_band(&mut self.dice, false);
            let place = a_place(&mut self.dice, WIDE_M);
            let ship = self.comes(place, band);
            if self.one_in(2) {
                let vel = a_place(&mut self.dice, 4_000.0);
                self.flies(ship, vel);
            }
        }
        if self.one_in(12)
            && let Some(ship) = self.any_ship()
        {
            self.goes(ship);
        }
    }

    /// What must hold behind each tick, whatever the pace.
    pub(super) fn is_sound(&self) {
        let ranges = self.rig.world.resource::<Ranges>();
        let regions = self.rig.world.resource::<RealmRegions>();
        assert_eq!(ranges.is_wrong(OWN_REALM, regions), None, "tick {}", self.t);
        assert!(ranges.is_clean(), "tick {}", self.t);
        let windows = self.rig.world.resource::<OpenWindows>();
        assert_eq!(windows.is_wrong(ranges, OWN_REALM), None, "tick {}", self.t);
    }
}

/// A place in a ball of `wide_m`, or a speed.
pub(super) fn a_place(dice: &mut SplitMix64, wide_m: f64) -> DVec3 {
    let mut unit = || (dice.next_u64() >> 11) as f64 / (1_u64 << 53) as f64 * 2.0 - 1.0;
    DVec3::new(unit(), unit(), unit()) * wide_m
}

/// A band of a random range and grace, or one that nobody can be in.
fn a_band(dice: &mut SplitMix64, is_inert: bool) -> AoiConfig {
    let in_m = dice.range_u64(1_000, 60_000) as f64;
    let grace = dice.range_u64(0, 6) as u32;
    let band = AoiConfig::for_velocity_safe(in_m, 1.0, 2.0, 0.0, 0.05, grace, 0.0);
    let band = band.expect("a live band");
    if is_inert { AoiConfig::inert() } else { band }
}

/// A band of up to 4 km that ends close behind its inner edge.
fn a_narrow_band(dice: &mut SplitMix64) -> AoiConfig {
    let in_m = dice.range_u64(500, 4_000) as f64;
    let out = 1.0 + dice.range_u64(2, 100) as f64 / 100.0;
    let grace = dice.range_u64(0, 6) as u32;
    let band = AoiConfig::for_velocity_safe(in_m, 1.0, out, 0.0, 0.05, grace, 0.0);
    band.expect("a live band")
}

/// A crate that this realm holds.
fn a_crate(place: DVec3) -> Transient {
    let pose = StampedPose {
        pos: seated_pos(place),
        ..StampedPose::at_rest(config().frame, place, UniverseTick(100))
    };
    Transient {
        pose,
        anchor_fence: Fence(1),
        status: TransientStatus::Held { outbound: None },
        prev_offset: pose.pos,
        prev_at: UniverseTick(100),
        stay: vd_wire::intershard::GENESIS_STAY,
    }
}

// ---- G-RANGE-SAME -----------------------------------------------------------------------------------------------------------------

/// What the random star systems of one run held.
#[derive(Debug, Default)]
struct Heard {
    /// The words of each kind: what is asked for, who hears that somebody looks in, what the windows are told.
    words: [u64; 3],
    /// The pairs of a looker and a child, and how many of them were judged.
    pairs: u64,
    judged: u64,
    /// How many whole lists were said again, because the gateway said another number.
    lists_again: u64,
}

/// The random star systems of `seeds`, each one as `makes` makes it: at each tick the lists say what the older pass says.
fn says_the_same(
    seeds: std::ops::Range<u64>,
    ticks: u64,
    heard: &mut Heard,
    makes: impl Fn(u64) -> Skies,
) {
    for seed in seeds {
        let mut skies = makes(seed);
        for _ in 0..ticks {
            skies.next_tick();
            skies.ships_do();
            skies.lookers_do();
            skies.stands();
            skies.the_messages_do();
            let (said, expected) = skies.says();
            assert_eq!(said, expected, "seed {seed}, tick {}", skies.t);
            skies.is_sound();
            let ranges = skies.rig.world.resource::<Ranges>();
            assert_eq!(
                ranges.waiting, 0,
                "seed {seed}: under the pace each looker looks"
            );
            let of = |part: &str| said.iter().filter(|w| w.2.contains(part)).count() as u64;
            let parts = ["RealmDemand", "RealmInterest", "WindowMembership"].map(of);
            std::iter::zip(&mut heard.words, parts).for_each(|(sum, n)| *sum += n);
            heard.judged += ranges.judged;
            heard.pairs += (ranges.lookers().count() * skies.here.len()) as u64;
        }
        let windows = skies.rig.world.resource::<OpenWindows>();
        heard.lists_again += windows.put_right().lists_again;
    }
}

/// ★ G-RANGE-SAME (HR4: on two shard kinds): in random star systems the lists say, word for word and in the same order, what the older
/// pass says: whom the realm asks for, who hears that somebody looks in and from how near, and what each window is told.
///
/// **Example.** A pilot flies past a station. The station is asked for from the tick on in which the pilot's lead comes into its range,
/// it is held for its grace behind the way out, and the pilot's window hears its name at the same two ticks as before.
#[test]
fn g_range_same_the_lists_say_what_the_older_pass_says() {
    let mut heard = Heard::default();
    says_the_same(0..40, 150, &mut heard, |seed| {
        Skies::new(seed, system_kind())
    });
    says_the_same(40..80, 150, &mut heard, |seed| {
        Skies::new(seed, planet_kind())
    });
    // (The stories hold what they are for: thousands of words of each kind, and lists that are said again.)
    assert!(heard.words.iter().all(|n| *n > 1_000), "{heard:?}");
    assert!(heard.lists_again > 10, "{heard:?}");
}

/// ★ G-RANGE-SAME 2: the same in crowded star systems, where a look passes over most of the ships.
///
/// **Example.** A pilot flies with 40 km/s at forty ships that stand together. The index hands out no one of them until the place to which the
/// pilot's speed leads comes near to their node, and all of them then. Each of them is asked for at the tick in which the older
/// pass asks for it.
#[test]
fn g_range_same_2_in_a_crowded_star_system_too() {
    let mut heard = Heard::default();
    says_the_same(0..6, 120, &mut heard, |seed| {
        Skies::crowded(seed, system_kind())
    });
    says_the_same(6..12, 120, &mut heard, |seed| {
        Skies::crowded(seed, planet_kind())
    });
    assert!(heard.words.iter().all(|n| *n > 500), "{heard:?}");
    assert!(
        heard.judged * 2 < heard.pairs,
        "a look passes over most: {heard:?}"
    );
}

/// The same over many more star systems, by hand and in a release build: `VD_SEEDS=<first>-<last>`, each tenth one crowded.
#[test]
#[ignore = "a wide run: thousands of star systems, in a release build"]
fn g_range_same_wide() {
    let seeds = std::env::var("VD_SEEDS").unwrap_or("100-3099".to_owned());
    let (first, last) = seeds.split_once('-').expect("two numbers");
    let [first, last] = [first, last].map(|n| n.parse::<u64>().expect("a number"));
    let half = first.midpoint(last + 1);
    let one = |seed: u64, kind: NodeKind| match seed % 10 {
        0 => Skies::crowded(seed, kind),
        _ => Skies::new(seed, kind),
    };
    let mut heard = Heard::default();
    says_the_same(first..half, 400, &mut heard, |seed| {
        one(seed, system_kind())
    });
    says_the_same(half..last + 1, 400, &mut heard, |seed| {
        one(seed, planet_kind())
    });
    println!("{heard:?}");
}
