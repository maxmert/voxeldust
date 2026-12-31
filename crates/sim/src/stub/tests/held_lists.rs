//! ★ THE LISTS OF A REALM'S WINDOWS, READ BY THE WORDS ALONE (F8-17b, rule (n), stage S4t; ruling PH83; the step 1 plan's §3.128): what a gateway holds of them. The
//! reader takes the words of a realm in the order in which they come, as the gateway does (`vd_connection_plane::{in_range, still}`), and it says a window again
//! with the number of the list that it holds.
//!
//! - Names on a window of lookers: who came into their range, and who left it. Names on the window for everybody: who stands still no more, from the next rows on.
//! - Rows: who stands still, and where.
//! - Names that name nobody: the whole list comes now. Rows that name nobody, with nobody named to go before them: that was all. Whoever was not named between
//!   the two is not in the list.
//!
//! **Example.** Ann's freighter comes into Bob's range. The realm says one name. Bob's gateway adds it to a list of fifty, and from then on it says the number of
//! fifty-one names.

use super::*;
use vd_core::geometry::{Boundary, VISIBILITY_THETA_MIN_RAD, visibility_reach_m};
use vd_wire::held::{ListDigest, ListEntry};

/// The gateway's beat, ticks: half a second.
pub(super) const BEAT: u64 = 10;
/// The life of a window, ticks: the game's at 20 Hz.
pub(super) const LIFE: u64 = 78;

/// A star system or a planet at the game's beats and holds, with the lease of its realm and with nobody in it; and its frame.
pub(super) fn a_realm(is_planet: bool) -> (Rig, RealmId, FrameRef) {
    let (kind, own, frame) = if is_planet {
        let frame = FrameRef::PlanetCentered { planet_seed: 42 };
        (planet_kind(), RealmId::Planet(42), frame)
    } else {
        (system_kind(), OWN_REALM, frame_of(OWN_REALM))
    };
    let cfg = StubConfig {
        realm: own,
        held_realms: StubConfig::single_realm(own),
        frame,
        own_coord: StubConfig::root_coord(own),
        realm_recheck_interval: BEAT,
        tick_dt_s: 1.0 / 20.0,
        // (The game's hold of a hand-over: a window lives one window of time behind its last keep-alive.)
        handoff_hold_ttl_ticks: 56,
        ..config()
    };
    assert_eq!(window_life_ticks(&cfg), LIFE);
    let mut rig = Rig::with_config_and_kind(cfg, kind);
    grant_realm_for(&mut rig, own);
    (rig, own, frame)
}

/// The realm of [`a_realm`] gets its place and these children.
pub(super) fn has_children(
    rig: &mut Rig,
    (own, frame): (RealmId, FrameRef),
    children: Vec<RealmRegion>,
) {
    let root = region(ROOT_REALM, None, DVec3::ZERO, 1.0e9);
    let space = region_framed(own, Some(ROOT_REALM), DVec3::ZERO, 100_000.0, frame);
    let forest = [root, space].into_iter().chain(children).collect();
    *rig.world.resource_mut::<RealmRegions>() = RealmRegions::new(forest).with_own_realm(own);
}

/// `region` is in range within a kilometre. (A realm knows how far away a child of its boot is seen by the child's look.)
pub(super) fn seen_from_a_kilometre(region: RealmRegion) -> RealmRegion {
    let seen_m = visibility_reach_m(1.0, VISIBILITY_THETA_MIN_RAD);
    let look = Boundary::Shell {
        r: 1_000.0 / seen_m,
    };
    RealmRegion {
        aoi: aoi_band(3),
        look: Some(look),
        ..region
    }
}

/// One list of one window.
#[derive(Clone, Debug, Default)]
pub(super) struct HeldList {
    /// Whether it says who stands still. (Else whom the lookers have in range.)
    is_still: bool,
    entries: BTreeMap<RealmId, (ListEntry, Option<RealmSnap>)>,
    /// Whether a word of names came.
    pub(super) is_listed: bool,
    /// While the whole list comes: whom of the list no word named yet.
    unsaid: Option<BTreeSet<RealmId>>,
    /// Who goes with the next rows.
    going: BTreeSet<RealmId>,
    /// How many whole lists came to their end.
    pub(super) wholes: u64,
}

impl HeldList {
    pub(super) fn of(scope: WindowScope) -> HeldList {
        HeldList {
            is_still: scope == WindowScope::Occupants,
            ..HeldList::default()
        }
    }

    pub(super) fn names(&self) -> BTreeSet<RealmId> {
        self.entries.keys().copied().collect()
    }

    pub(super) fn rows(&self) -> BTreeMap<RealmId, RealmSnap> {
        let rows = self.entries.iter();
        rows.filter_map(|(name, (_, row))| Some((*name, (*row)?)))
            .collect()
    }

    /// Whether the whole list is on its way.
    pub(super) fn is_coming(&self) -> bool {
        self.unsaid.is_some()
    }

    /// The number of the list, as the gateway says it. None before a whole list came.
    pub(super) fn number(&self) -> Option<u64> {
        let entries = self.entries.values().map(|(entry, _)| *entry);
        let is_held = (self.wholes > 0) & (self.is_still | self.is_listed);
        is_held.then(|| entries.collect::<ListDigest>().number())
    }

    /// A word of names. Whether each of them is news to the gateway; the beginning of a whole list is.
    pub(super) fn hear_names(&mut self, came: &[RealmId], left: &[RealmId]) -> bool {
        self.is_listed = true;
        if came.is_empty() & left.is_empty() {
            self.unsaid = Some(self.names());
            self.going.clear();
            return true;
        }
        let mut is_news = left.iter().all(|name| self.entries.contains_key(name));
        if self.is_still {
            assert_eq!(came, [], "who stands still comes by a row");
            self.going.extend(left);
        } else {
            self.entries.retain(|name, _| !left.contains(name));
        }
        for name in came {
            let entry = (ListEntry::name(*name), None);
            is_news &= self.entries.insert(*name, entry).is_none();
        }
        if let Some(unsaid) = &mut self.unsaid {
            unsaid.retain(|name| !came.contains(name) & !left.contains(name));
        }
        is_news
    }

    /// A word of rows: whether it ends a whole list, and whether each of its rows is news to the gateway.
    pub(super) fn hear_rows(&mut self, rows: &[RealmSnap]) -> (bool, bool) {
        let mut gone = std::mem::take(&mut self.going);
        let is_the_end = rows.is_empty() & gone.is_empty();
        if is_the_end {
            self.wholes += 1;
            gone = self.unsaid.take().unwrap_or_default();
        }
        self.entries.retain(|name, _| !gone.contains(name));
        let mut is_news = true;
        for row in rows {
            let entry = ListEntry::row(row);
            let before = self.entries.insert(row.realm, (entry, Some(*row)));
            is_news &= before.is_none_or(|(before, _)| before != entry);
        }
        if let Some(unsaid) = &mut self.unsaid {
            let said: BTreeSet<RealmId> = rows.iter().map(|row| row.realm).collect();
            unsaid.retain(|name| !said.contains(name));
        }
        (is_the_end, is_news)
    }
}

/// The lists that some gateways hold, by their windows on one realm.
#[derive(Clone, Debug, Default)]
pub(super) struct HeldLists(BTreeMap<(NodeId, WindowId), HeldList>);

impl HeldLists {
    /// `gateway` opens a window, or says it again with the number of the list that it holds.
    pub(super) fn says(&mut self, gateway: NodeId, window: u64, scope: WindowScope) -> Inbound {
        let window = WindowId(window);
        let list = self.0.entry((gateway, window));
        let static_held = list.or_insert_with(|| HeldList::of(scope)).number();
        let open = GatewayToShard::WindowOpen {
            window,
            scope,
            static_held,
        };
        wire_msg(gateway, MsgClass::Control, &open)
    }

    /// The two windows of [`opens_inside`], opened or said again so.
    pub(super) fn says_inside(&mut self, own: RealmId) -> Vec<Inbound> {
        let everybodys = self.says(GATEWAY, 1, WindowScope::Occupants);
        vec![everybodys, self.says(GATEWAY, 2, WindowScope::Child(own))]
    }

    /// One word, where it is one of a list. (Of a window that no gateway here opened, nothing is heard.)
    pub(super) fn hear(&mut self, to: NodeId, bytes: &[u8]) {
        let word = postcard::from_bytes::<ShardToGateway>(bytes);
        if let Ok(ShardToGateway::WindowMembership {
            window,
            added,
            removed,
        }) = &word
            && let Some(list) = self.0.get_mut(&(to, *window))
        {
            list.hear_names(added, removed);
        }
        if let Ok(ShardToGateway::WindowStaticRows { window, rows, .. }) = &word
            && let Some(list) = self.0.get_mut(&(to, *window))
        {
            list.hear_rows(rows);
        }
    }

    /// The words of one tick, in their order.
    pub(super) fn hear_all(&mut self, sent: &[(NodeId, MsgClass, Vec<u8>)]) {
        sent.iter().for_each(|(to, _, bytes)| self.hear(*to, bytes));
    }

    pub(super) fn list(&self, gateway: NodeId, window: u64) -> &HeldList {
        &self.0[&(gateway, WindowId(window))]
    }
}

/// ★ WHEN A REALM SAYS A WHOLE LIST, as the plain rule: at the open of a window whose gateway holds none; and where the gateway says a number that the list has not
/// and had not within the last window's life, once in a window's life at most.
#[derive(Clone, Debug)]
pub(super) struct WholeDue {
    life: u64,
    /// The tick of the last whole list, or of the open where the gateway came with a list.
    since: Option<u64>,
    pub(super) is_due: bool,
    /// ★ The gateway came with a list that this realm did not tell it, and has said no other number since, and no whole list was said (stage S5).
    is_strange: bool,
    /// Each number that the list had, and the tick in which it got another one.
    had: Vec<(u64, u64)>,
}

impl WholeDue {
    pub(super) fn opened(held: Option<u64>, now: TickId, life: u64) -> WholeDue {
        WholeDue {
            life,
            since: held.map(|_| now.0),
            is_due: held.is_none(),
            is_strange: held.is_some_and(|held| held != ListDigest::NOBODY.number()),
            had: vec![(ListDigest::NOBODY.number(), u64::MAX)],
        }
    }

    /// Until which tick the list had the number `held`, where that is no longer ago than a window's life: the first time, where it had the number twice.
    pub(super) fn had_until(&self, held: Option<u64>, now: TickId) -> Option<u64> {
        let is_in_time = |until: u64| now.0 <= until.saturating_add(self.life);
        let mut had = self.had.iter();
        let is_it = had.find(|(number, until)| (held == Some(*number)) & is_in_time(*until));
        is_it.map(|(_, until)| *until)
    }

    /// The gateway says the window again and holds the list of the number `held`.
    pub(super) fn hears(&mut self, held: Option<u64>, now: TickId) {
        let is_known = self.had_until(held, now).is_some();
        self.is_strange &= !is_known;
        let is_over = self.since.is_some_and(|since| now.0 > since + self.life);
        self.is_due |= !is_known & is_over;
    }

    /// Whether nobody here knows the list that the gateway holds: for a window's life behind the open at most.
    pub(super) fn is_a_stranger(&self, now: TickId) -> bool {
        let is_young = self.since.is_some_and(|open| now.0 <= open + self.life);
        self.is_strange & is_young
    }

    /// The number that the list had before it got the present one.
    pub(super) fn older(&self) -> Option<u64> {
        let before = self.had.iter().rev().nth(1);
        before.map(|(number, _)| *number)
    }

    /// The realm says the list of the number `number` in this tick, whole or by what changed. Whether it has to say the whole one.
    pub(super) fn says(&mut self, number: u64, now: TickId) -> bool {
        let last = self.had.last_mut().expect("the one that it has");
        if last.0 != number {
            last.1 = now.0;
            self.had.push((number, u64::MAX));
        }
        let is_said = std::mem::take(&mut self.is_due);
        self.since = if is_said { Some(now.0) } else { self.since };
        self.is_strange &= !is_said;
        is_said
    }
}

/// The number of a list of names.
pub(super) fn number_of<'a>(names: impl IntoIterator<Item = &'a RealmId>) -> u64 {
    let entries = names.into_iter().map(|name| ListEntry::name(*name));
    entries.collect::<ListDigest>().number()
}
