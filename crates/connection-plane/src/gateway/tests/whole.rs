//! ★ A REALM'S WHOLE WORD AND ITS TWO HALVES (F8-17b, ruling PH83; the step 1 plan's §3.128, rule (n)).
//!
//! The gates that are older than that rule have computers which say all that the lookers of one window read as ONE word on ONE window: where the lookers' realm
//! stands, who else is there, whom the list names. A shard says it in two halves on two windows now (`window_book.rs`). What such a gate claims of a picture
//! holds as before, so its computers go on to say whole words, and here each of them is cut in two as a shard cuts it.
//!
//! - Its word of who stands still is the WHOLE list of them. A shard says such a list with a beginning and an end (stage S4t), and so it comes from here.
//! - In a gate with a whole gateway ([`Rig`]) a gate names the LOOKERS' windows alone, by their number in the order in which they opened: `WindowId(1)` is the first one.
//!   The gateway opens the windows for everybody beside them.
//! - A gate that makes its windows by hand opens them in pairs ([`opens_whole`]) and says its words by [`hears_whole`] and [`relays_whole`].
//!
//! A gate about the halves themselves says them one by one ([`Rig::says_whole`] is false there), and so do the stories.

use super::*;

/// The window for everybody that [`opens_whole`] opens beside the lookers' window `n` has the number `FOR_ALL + n`.
const FOR_ALL: u64 = 1 << 32;

/// The window on which the computer `shard` speaks to everybody, where one is open.
fn open_for_all(windows: &WindowBook, shard: NodeId) -> Option<WindowId> {
    let place = (shard, WindowScope::Occupants);
    let open = || {
        let mut open = windows.all();
        open.find(|(_, held)| (held.shard(), held.scope()) == place)
            .map(|(id, _)| id)
    };
    crate::tally::uncounted(open)
}

/// The window on which the computer of the window `id` speaks to everybody.
pub(super) fn for_all(windows: &WindowBook, id: WindowId) -> WindowId {
    let open = open_for_all(windows, windows[&id].shard());
    open.expect("a realm speaks to everybody wherever one looks at it")
}

/// Open the window `id` of the lookers that `whole` is for, with their half of what `whole` heard. Beside it opens the window for everybody on that computer, with
/// the other half, where none stands open there.
pub(super) fn opens_whole(windows: &mut WindowBook, id: WindowId, whole: GatewayWindow) {
    let (shard, realm) = (whole.shard(), whole.author().expect("a named realm"));
    let lookers = child_of(whole.scope()).unwrap_or(realm);
    let [own, said] = whole.ingest.halves();
    if open_for_all(windows, shard).is_none() {
        let mut for_all = GatewayWindow::new(shard, WindowScope::Occupants, realm);
        (for_all.ingest, for_all.waiting) = (said, whole.waiting);
        windows.open(WindowId(FOR_ALL + id.0), for_all);
    }
    let mut inside = GatewayWindow::new(shard, WindowScope::Child(lookers), realm);
    inside.ingest = own;
    windows.open(id, inside);
}

/// Close the lookers' window `id`, and with the last one of a computer the window for everybody there, as the plan of the gateway does it.
pub(super) fn closes_whole(windows: &mut WindowBook, id: WindowId) {
    let (shard, for_all) = (windows[&id].shard(), for_all(windows, id));
    let _ = windows.close(id);
    let looks_on =
        |(other, held): (WindowId, &GatewayWindow)| (held.shard() == shard) & (other != for_all);
    if !crate::tally::uncounted(|| windows.all().any(looks_on)) {
        let _ = windows.close(for_all);
    }
}

/// The computer `from` says the whole word `row` at the lookers' window `id`: each half of it comes on its own window, the lookers' one first.
pub(super) fn hears_whole(
    from: NodeId,
    id: WindowId,
    row: WindowRow,
    config: &GatewayConfig,
    sessions: &mut GatewaySessions,
    stats: &mut GatewayStats,
) {
    let own = &sessions.windows[&id];
    // Those who stand in the realm itself are told no place.
    let is_inside = child_of(own.scope()) == own.author();
    let for_all = for_all(&sessions.windows, id);
    let words = match row {
        WindowRow::Level {
            mut level,
            part,
            parts,
        } => {
            let place = WindowRow::Level {
                level: window::WindowLevel {
                    at: level.at,
                    hop: level.hop.take(),
                    rows: Vec::new(),
                },
                part: 0,
                parts: 1,
            };
            let place = (!is_inside).then_some((id, place));
            let rows = (for_all, WindowRow::Level { level, part, parts });
            place.into_iter().chain([rows]).collect()
        }
        WindowRow::StaticRows { rows, authored_at } => {
            let begins = WindowRow::Membership {
                added: Vec::new(),
                removed: Vec::new(),
            };
            let stand = |rows| WindowRow::StaticRows { rows, authored_at };
            let named = (!rows.is_empty()).then(|| (for_all, stand(rows)));
            let ends = [for_all, id].map(|window| (window, stand(Vec::new())));
            let words = std::iter::once((for_all, begins)).chain(named);
            words.chain(ends).collect()
        }
        WindowRow::Membership { .. } => vec![(id, row)],
        WindowRow::Body { .. } => vec![(for_all, row)],
    };
    for (window, row) in words {
        on_window_row(from, window, row, config, sessions, stats);
    }
}

/// [`hears_whole`] for a level that came in one part.
pub(super) fn level_whole(
    from: NodeId,
    id: WindowId,
    level: window::WindowLevel,
    config: &GatewayConfig,
    sessions: &mut GatewaySessions,
    stats: &mut GatewayStats,
) {
    let row = WindowRow::Level {
        level,
        part: 0,
        parts: 1,
    };
    hears_whole(from, id, row, config, sessions, stats);
}

/// The computer `from` passes on at the lookers' window `id` what its child says of itself: that is for everybody.
#[allow(clippy::too_many_arguments)]
pub(super) fn relays_whole(
    from: NodeId,
    id: WindowId,
    child: RealmId,
    child_fence: Fence,
    statements: &[u8],
    interior: Vec<InteriorRelay>,
    config: &GatewayConfig,
    sessions: &mut GatewaySessions,
    stats: &mut GatewayStats,
) {
    let window = for_all(&sessions.windows, id);
    on_window_relayed(
        from,
        window,
        child,
        child_fence,
        statements,
        interior,
        config,
        sessions,
        stats,
    );
}

/// The window that a word of the window lane names; none for any other word.
fn window_of(word: &mut ShardToGateway) -> Option<&mut WindowId> {
    match word {
        ShardToGateway::WindowFrame { window, .. }
        | ShardToGateway::WindowFramePart { window, .. }
        | ShardToGateway::WindowBody { window, .. }
        | ShardToGateway::WindowMembership { window, .. }
        | ShardToGateway::WindowStaticRows { window, .. }
        | ShardToGateway::WindowRelayed { window, .. } => Some(window),
        _ => None,
    }
}

/// The halves of the whole `word`: what it says to everybody, and the lookers' one.
fn cut(word: ShardToGateway, is_inside: bool) -> (Vec<ShardToGateway>, Option<ShardToGateway>) {
    let (mut said, mut own) = (word.clone(), word);
    match (&mut said, &mut own) {
        (ShardToGateway::WindowFrame { hop, .. }, ShardToGateway::WindowFrame { rows, .. }) => {
            *hop = None;
            rows.clear();
            (vec![said], (!is_inside).then_some(own))
        }
        (
            ShardToGateway::WindowFramePart { hop, .. },
            ShardToGateway::WindowFramePart {
                rows, part, parts, ..
            },
        ) => {
            *hop = None;
            rows.clear();
            (*part, *parts) = (0, 1);
            (vec![said], (!is_inside).then_some(own))
        }
        (_, ShardToGateway::WindowStaticRows { rows, window, .. }) => {
            let is_nobody = rows.is_empty();
            rows.clear();
            let begins = ShardToGateway::WindowMembership {
                window: *window,
                added: Vec::new(),
                removed: Vec::new(),
            };
            let named = (!is_nobody).then_some(said);
            let words = std::iter::once(begins).chain(named).chain([own.clone()]);
            (words.collect(), Some(own))
        }
        (_, ShardToGateway::WindowMembership { .. }) => (Vec::new(), Some(own)),
        _ => (vec![said], None),
    }
}

impl Rig {
    /// The number of the window that stands open on `shard` for the lookers in `child`.
    pub(super) fn number_of(&self, shard: NodeId, child: RealmId) -> WindowId {
        let windows = &self.world.resource::<GatewaySessions>().windows;
        let is_there = |id: &WindowId| {
            let mut open = windows.all();
            open.any(|(held, window)| {
                let place = (window.shard(), child_of(window.scope()));
                (held == *id) & (place == (shard, Some(child)))
            })
        };
        let place = crate::tally::uncounted(|| self.lookers.iter().position(is_there));
        WindowId(place.expect("such a window stands open") as u64 + 1)
    }

    /// ★ WHAT A COMPUTER OF AN OLDER GATE SAYS, AS A SHARD SAYS IT: a word at a lookers' window comes as its two halves, each on its own window. Any other word stays
    /// as it is. A word at a window that the gateway never opened keeps a number that nobody has, and one at a window that is closed the number of that one.
    pub(super) fn in_halves(&self, word: Inbound) -> Vec<Inbound> {
        let Inbound::Wire { from, class, bytes } = &word else {
            return vec![word];
        };
        let is_a_client = [CLIENT, CLIENT2].contains(from) | (from.0 >= 100_000);
        let is_the_lane = matches!(class, MsgClass::Control | MsgClass::RealmSnapshot);
        let said = postcard::from_bytes::<ShardToGateway>(bytes).ok();
        let said = said.filter(|_| is_the_lane & !is_a_client);
        let Some(mut said) = said.filter(|said| window_of(&mut said.clone()).is_some()) else {
            return vec![word];
        };
        let windows = &self.world.resource::<GatewaySessions>().windows;
        let number = *window_of(&mut said).expect("just asked");
        let place = usize::try_from(number.0)
            .ok()
            .and_then(|n| n.checked_sub(1));
        let own = place.and_then(|place| self.lookers.get(place)).copied();
        let own = own.unwrap_or(WindowId(u64::MAX));
        let held = crate::tally::uncounted(|| windows.all().find(|(id, _)| *id == own));
        let Some((_, held)) = held else {
            *window_of(&mut said).expect("just asked") = own;
            return vec![wire(*from, *class, &said)];
        };
        let is_inside = child_of(held.scope()) == held.author();
        let on = [for_all(windows, own), own];
        let (rows, place) = cut(said, is_inside);
        // (The lookers' half first.)
        let rows = rows.into_iter().map(|half| (on[0], half));
        let halves = place.map(|half| (on[1], half)).into_iter().chain(rows);
        let halves = halves.map(|(window, mut half)| {
            *window_of(&mut half).expect("a half of such a word") = window;
            wire(*from, *class, &half)
        });
        halves.collect()
    }
}
