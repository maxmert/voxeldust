//! THE WINDOW LANE, shard side: what a realm STATES about itself to whoever is looking in.
//!
//! ★ A REALM SPEAKS ONCE TO EACH GATEWAY (F8-17b, rule (n); [`super::open_windows`]): where its children are, how it looks, the charters and
//! what each child says of itself go to the gateway's one window for everybody. What the lookers in one realm need beside it (where that realm is, whom
//! they have in range, the end of the opening) goes to their own window.
//!
//! Owns: the per-tick placement statements a realm authors for its direct children, its own look and its children's charters, the
//! roster of the children that stand still, the forward of what the children say of themselves, and the words of the lists.
//!
//! Does NOT own: which windows stand open ([`super::open_windows`]), and how anything outside this realm looks. A realm draws
//! ITSELF — the parent authors WHERE a child is and the child authors HOW IT LOOKS (SL3) — so every row shipped here is either
//! this realm's own statement or a placement this realm authored, and never a fact about a
//! grandchild (that arrives sealed, through `relay`, and is forwarded unopened).

use super::open_windows::{Named, OpenWindows, Place, StillWord, ToAll};
use super::{
    InBandVerdict, ParentRealmNode, Placements, RealmAuthority, RealmRegions, RelayHeld, RelaySent,
    RelayShip, StubConfig, StubStats, aoi_recheck_cadence, build_relay_interior,
    push_session_reply, relay_ttl_ticks, window_life_ticks,
};
use crate::io::{Durability, MsgClass};
use crate::runtime::{ClockSample, OutboundBox};
use bevy_ecs::prelude::{Res, ResMut, Resource};
use std::collections::{BTreeMap, BTreeSet};
use vd_core::frame::FramePlacement;
use vd_core::glam::DVec3;
use vd_core::placement::PlacementBook;
use vd_core::pose::{FrameRef, RealmId};
use vd_core::{Fence, NodeId, TickId, UniverseTick};
use vd_wire::channels::RealmSnap;
use vd_wire::framing::{NAMES_A_WORD, ROWS_A_WORD};
use vd_wire::intershard::InterShardFlow;
use vd_wire::session_flow::{BodyStmt, HopRow, ShardToGateway, WindowId, WindowScope};

/// THE MARKER ROSTER (Slice A — docs/design/window_lane.md §2.2/§2.8, the owner-ruled R4 datum):
/// per DIRECT child, the photometric datum `(class_code, luma_lsun)` drawn from the child's own
/// generation stream (`vd-physics` `system_photometrics_for_config` → `marker_datum`), planted by
/// the BOOT the way the region forest and the motion roster are — the boot/config path, never a
/// wire-struct change, and never a `vd-physics` edge from this crate (the datum arrives as two
/// plain scalars). A child with no entry (a hand-placed walk body; a Ship until P8) simply GLOWS
/// NOT — since look_horizon.md slice 1 (Q2 APPROVED) it still states a point-of-light marker
/// carrying its circumscribed extent alone (the presence floor: body → marker, never body →
/// nothing), built by [`current_bodies`] through the ONE `vd_core::look::marker_bag` codec.
/// Since Slice C1 planets carry the REFLECTED draw (§1.1 item 3b — per direct child).
/// DEFAULT EMPTY ⇒ byte-identical rigs.
#[derive(Resource, Debug, Default)]
pub struct ChildLuma(pub BTreeMap<RealmId, (u8, f64)>);

/// ★ THE CHARTERS THIS REALM STATES ABOUT ITS CHILDREN (the star system's physics, ruling B140): per DIRECT child that
/// has a body, its whole charter as `vd_core::look::charter_bag`'s bytes — computed by the boot with the one generator's
/// laws (the parent's work, never the child's) and planted here the way the marker roster is. Stated on the window body
/// lane ([`BodyStmt::Charter`], send-on-change, the children in a window's range) and in the relay, and told to each
/// child itself (`PlacementTold`). DEFAULT EMPTY ⇒ byte-identical rigs; a realm with no bodied child states none.
#[derive(Resource, Debug, Default)]
pub struct ChildCharters(pub BTreeMap<RealmId, Vec<u8>>);

/// THE WINDOW LANE's subscription open (Slice A — docs/design/window_lane.md §2.3): register the
/// window under `(opener, id)` — the opener is the transport sender, exactly the attestation
/// source every other gateway-lane arm trusts (`dot.gateway = from`). IDEMPOTENT per the wire
/// contract: a duplicate open of the SAME scope is the derived keep-alive; an open REUSING a live id
/// under a DIFFERENT scope replaces the window whole, because the id mint is monotone per subscriber
/// and a reuse is a new subscription, never a refresh ([`OpenWindows::open`]).
///
/// THE KEEP-ALIVE IS ALSO THE RE-ASSERT (window lane Slice D — §2.3's "re-asserted on a derived keepalive cadence"): the realm's
/// own look and the charters are said again on the beat the SUBSCRIBER chose, so the gateway's
/// roster-loss window (`WindowTuning::look_ttl_ticks`, three of ITS OWN beats + 1) is
/// sound with no cross-process cadence agreement: a statement that stops
/// arriving means the realm behind it stopped speaking, not that nothing changed. Without
/// this a static realm would state its look once, forever, and a torn-down realm's last
/// look would be indistinguishable from a live one's silence. ★ A picture at rest comes
/// once in each beat of the realm that SENDS it (F8-13), so for it the two beats must be
/// the same: a shard and a gateway derive them by one rule (half the tick rate, or the
/// armed recheck that both resolve from it), and nothing compares the two at run time.
///
/// ★ THE COUNTER COMPARISON (S11, owner-approved 2026-08-27; F8-17b, stage S4t). The subscriber states the number of the list that it holds of this window: who
/// stands still, or whom the lookers have in range. The shard says that list again only where it told no such one ([`vd_wire::held`]). `None` — a fresh or
/// restarted gateway — is served everything, which is what makes a re-open safe.
#[allow(clippy::too_many_arguments)]
pub(crate) fn on_window_open(
    windows: &mut OpenWindows,
    from: NodeId,
    window: WindowId,
    scope: WindowScope,
    static_held: Option<u64>,
    config: &StubConfig,
    now: TickId,
    stats: &mut StubStats,
) {
    let clock = (now, window_life_ticks(config));
    if windows.open((from, window), scope, static_held, clock) {
        stats.windows_opened += 1;
        trace_window_opened(from, window, scope);
    } else {
        stats.window_reasserted += 1;
    }
}

/// ★ SAY WHO IS WATCHING, AND WHAT THEY ASKED FOR (2026-09-01).
///
/// Nothing anywhere recorded a window's SCOPE. A counter says four windows are open; it cannot say
/// whether one of them names your ship, and that is the whole difference between "the parent was
/// never asked" and "the parent answered and the answer was dropped". A live diagnosis stalled on
/// exactly that gap, twice in one evening.
///
/// ON THE OPEN ONLY, never on the keep-alive: a window is opened once and re-asserted twice a second
/// for as long as somebody looks, so logging the re-assert would drown the file it is meant to
/// explain.
fn trace_window_opened(from: NodeId, window: WindowId, scope: WindowScope) {
    match scope {
        WindowScope::Occupants => tracing::info!(
            gateway = from.0,
            window = window.0,
            "a window opened on THIS realm for all the lookers of a gateway"
        ),
        WindowScope::Child(child) => tracing::info!(
            gateway = from.0,
            window = window.0,
            %child,
            "a window opened for the lookers who are in this realm: a child of mine, or I myself"
        ),
    }
}

/// THE WINDOW LANE's subscription close (Slice A): the polite fast path — the DERIVED TTL is the
/// crash backstop. Closing an unknown window is a COUNTED no-op per the wire contract (a close
/// racing the TTL, or a malformed id — never a panic, never guessed at).
pub(crate) fn on_window_close(
    windows: &mut OpenWindows,
    from: NodeId,
    window: WindowId,
    stats: &mut StubStats,
) {
    stats.window_close_unknown += u64::from(!windows.close((from, window)));
}

/// Close every window whose keep-alive lapsed (the crash backstop — a dead gateway can never leak
/// a fan; chaos-pinned). Runs BEFORE the realm judges who has whom in range, and so before anything ships
/// ([`super::register::a_realm_speaks`]): an expired window looks no more, and leaks zero emissions past its TTL. Counted per window.
/// A realm with no authority is silent, and its windows stay as they are.
pub(crate) fn close_silent_windows(
    config: Res<StubConfig>,
    clock: Res<ClockSample>,
    authority: Res<RealmAuthority>,
    mut windows: ResMut<OpenWindows>,
    mut stats: ResMut<StubStats>,
) {
    if authority.0.is_none() {
        return;
    }
    stats.window_ttl_expired += windows.prune(clock.local_tick, window_life_ticks(&config));
    stats.windows_open = windows.len() as u64;
}

/// THE HOP ROW's placement: the child's placement in THIS realm's frame, read off the head book
/// this realm authored — the same row the roster already carries for that child, stated once more
/// beside the level so the gateway's chain fold needs no roster search (owner ruling 2026-09-02 R1).
///
/// ★ NO INVERSION ANY MORE. This used to re-express THIS realm's origin in the child's frame, at the
/// child's step, and that number does not exist at galaxy scale: a galaxy's origin counted in a star
/// system's millimetre cells overflows every lattice, so a galaxy shard refused its own hop on every
/// tick and the observer chain stopped one level short of the sky. The parent's own number about
/// its child is always representable, because a parent contains its child.
pub(crate) fn hop_placement(child: FrameRef, book: &PlacementBook) -> Option<FramePlacement> {
    book.of(child)
}

/// ★ WHERE THE CHILDREN ARE, ONCE TO EACH GATEWAY, AND WHERE EACH LOOKER'S OWN REALM IS (F8-17b, rule (n)). The window for everybody hears the rows of the
/// children that move and that the gateway hears of, `levels` ([`OpenWindows::levels`], stage S5); the window for the lookers in one child hears where that
/// child is, the hop on which their picture climbs. For the players who stand
/// in this realm itself there is no hop: nobody tells them where it is.
///
/// ★ UNDER THE DATAGRAM BUDGET, IN PARTS (2026-09-02). The rows ride the unreliable lane, and a datagram over the path's budget is dropped by the
/// transport — counted where no gate reads. MEASURED on the home system: nine mover rows plus the hop came to 1,420 bytes against 1,200, so EVERY frame of
/// the hull's window was dropped and the observer chain never had a stamp for the star system. A tick with no rows still sends one part: the stamp itself
/// is what the composer aligns chains on.
///
/// ★ EACH PART NAMES ITS PLACE (minor 35, owner-approved 2026-09-27 under SL6): its number and the tick's part count, so the gateway builds a tick's
/// picture only when every part of the stamp is there. Before, it built the picture from the first part that landed, and the planets in a late part left
/// the picture for one tick (the home system's three largest seeds, the second of two parts — `examples/window_parts`).
///
/// **Example.** A thousand pilots of one gateway fly in System 7. Its computer says where the thousand ships are once in a tick, in some 170 parts, and
/// to each pilot's window where the pilot's own ship is. Before, each of the thousand windows heard of all thousand ships.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_window_frames(
    config: &StubConfig,
    clock: &ClockSample,
    realm_fence: Fence,
    regions: &RealmRegions,
    head: &PlacementBook,
    levels: &[(Place, Vec<RealmSnap>)],
    windows: &OpenWindows,
    stats: &mut StubStats,
    outbox: &mut OutboundBox,
) {
    let mut say = |(gateway, window): Place,
                   (part, parts): (u32, u32),
                   hop: Option<Box<HopRow>>,
                   rows: Vec<RealmSnap>| {
        let frame = ShardToGateway::WindowFramePart {
            realm_fence,
            window,
            at: clock.universe_tick,
            part,
            parts,
            hop,
            rows,
        };
        let bytes = crate::io::bytes(
            postcard::to_allocvec(&frame).expect("closed wire enums serialize infallibly"),
        );
        let lane = (MsgClass::RealmSnapshot, Durability::Ephemeral);
        outbox.0.push((gateway, lane.0, bytes, lane.1));
        stats.window_frames_sent += 1;
    };
    for (place, rows) in levels {
        let mut chunks =
            vd_wire::channels::partition_window_rows(rows, config.snapshot_datagram_budget);
        if chunks.is_empty() {
            chunks.push(Vec::new());
        }
        let parts =
            u32::try_from(chunks.len()).expect("a tick's parts fit a u32: each part holds a row");
        for (part, rows) in (0u32..).zip(chunks) {
            say(*place, (part, parts), None, rows);
        }
    }
    let mut strangers = 0;
    let mut missing = 0;
    let is_beat = clock.beats(aoi_recheck_cadence(config));
    for (place, child) in windows.lookers() {
        if child == config.realm {
            continue;
        }
        // The hop row exists only for a DIRECT child this shard actually authors: a
        // subscriber naming a stranger gets nothing, counted, never a guess.
        // A LOOKUP, never a scan (SL9, MEASURED 2026-09-04): this `find` over the galaxy's
        // 233 220 children ran once per window per tick — 90 % of a 26 ms tick for one pilot.
        let Some(region) = regions.direct_child(config.realm, child) else {
            // (A gateway keeps the window on the realm that a hull left for some ticks, until the hull's new realm
            // shows it: F8-16a, rule 15. So it is said once in a beat.)
            strangers += 1;
            if is_beat {
                tracing::warn!(
                    %child,
                    realm = %config.realm,
                    "Child-scope window names a realm this shard does not parent — no frame"
                );
            }
            continue;
        };
        // ★ A SHIP IS NO LONGER REFUSED A WINDOW (2026-09-01). This lane excluded a ship and
        // counted it, because a ship had no lineage to serve a window by. It has one now, so a
        // subscriber may watch a ship exactly as it watches a planet — which is what has to be
        // true before a pilot can see their own hull.
        // The book was authored over this same child roster one expression above, so a
        // rostered child always has a row: the `None` arm IS the unrostered case, refused
        // and counted just above.
        match hop_placement(region.frame, head) {
            Some(placement) => {
                let hop = Box::new(HopRow { child, placement });
                say(place, (0, 1), Some(hop), Vec::new());
            }
            None => {
                // A rostered child with no row in the book this same tick authored: a
                // defect in the authoring, never a quiet tick. Counted and said, once
                // per keep-alive beat.
                missing += 1;
                if is_beat {
                    tracing::warn!(
                        %child,
                        realm = %config.realm,
                        frame = ?region.frame,
                        book_rows = head.rows().count(),
                        "the hop child has NO row in this tick's book — the frame is withheld"
                    );
                }
            }
        }
    }
    stats.window_child_unrostered += strangers;
    stats.window_hop_missing += missing;
    let rows = levels.iter().map(|(_, rows)| rows.len() as u64);
    stats.window_frame_rows_sent += rows.sum::<u64>();
}

// THE SHARD STATES NO SKY (S11, owner ruling 2026-08-27 — "we're passing the Galaxy just once over
// reliable lane"). `StarCatalogue` and `SkyRequests` lived here. A shard folded its sky from the
// realms IT booted, so the sky a player received depended on which shard they were subscribed to.
// The GATEWAY holds the galaxy now: see `gateway::window_lane::emit_sky`.

/// ★ WHAT A REALM SAYS TO EVERYBODY OF ONE GATEWAY BESIDE THE LEVELS, AND THE ENDS OF THE OPENINGS (Slice A + C1; owner decision 3, 2026-09-02 — R10;
/// F8-17b, rule (n)). It runs AFTER the range fold of the tick, so a window that was opened in this tick is served whom its lookers have in range in this
/// tick. On the window for everybody, in this order:
///
/// 1. the realm's OWN LOOK and the CHARTERS of the children that the gateway hears of ([`Says::bodies`]), each where it is another one than before;
/// 2. WHAT THE CHILDREN SAY OF THEMSELVES, unopened ([`emit_window_relays`]): each word once, and the word of a child that the gateway hears of now;
/// 3. WHO STANDS STILL of the children that the gateway hears of ([`emit_who_stands_still`]): whole at the open, and then what changes.
///
/// Then each window of lookers that was told its whole list in this tick hears the end of it, on its own number.
///
/// ★ WHOM A GATEWAY HEARS OF ([`Named`]): a child in range runs and draws itself, so the gateway needs its place. A child out of range sleeps and needs
/// no row; if it is a star, the star field already shows it. MEASURED before this existed: the galaxy shipped 233,220 rows and 233,220 markers on every
/// keep-alive, 22 MB, forever, and the hop the sky needed was shed with the rest. Where this realm has no live band nothing is out of range, so everybody
/// counts, which keeps the walk-scale fixtures as they were.
///
/// ★ THE END OF AN OPENING (F8-15e part (h), a review's finding) is behind everything that belongs to the first list, so a gateway that heard it has heard
/// the whole opening, also where nobody stands still. ★ A realm that goes on after a pause waits for its paused children before it says what the children
/// say of themselves ([`emit_realm_frames`]), so all that comes behind it waits too (F8-15e part (i), a second review's finding).
///
/// **Example.** A pilot's hull flies out of System 7, and the gateway opens a window at the galaxy round the hull. The galaxy takes the hull over some
/// ticks later. Before, it said "nobody stands still in the hull's range" at once, and the star systems one word later. Now it says who is in range, then
/// the star systems, then the end, and the pilot's picture waits for that.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_window_rosters(
    config: Res<StubConfig>,
    clock: Res<ClockSample>,
    authority: Res<RealmAuthority>,
    mut regions: ResMut<RealmRegions>,
    placements: Res<Placements>,
    mut stats: ResMut<StubStats>,
    mut outbox: ResMut<OutboundBox>,
    lane: RosterLane,
) {
    let (mut windows, child_luma, driven, charters, pause, mut relay_held) = lane;
    let Some(realm_fence) = authority.0 else {
        return;
    };
    if windows.is_empty() {
        // (A window that opens later is new, and hears the word of each child that it is told of, and the whole list of who stands still. So no names are kept
        // for it: ships can fly through this realm for months with nobody looking.)
        regions.take_placed();
        windows.spoke();
        return;
    }
    let head = placements
        .0
        .head(config.realm)
        .expect("the writer authors every held anchor before the feed runs");
    let is_judged = regions.aoi_live();
    let mut says = Says {
        realm_fence,
        now: clock.universe_tick,
        is_judged,
        stats: &mut stats,
        outbox: &mut outbox,
    };
    let own_look = own_look(&config, &regions, &child_luma.0).map(|look| (config.realm, look));
    for (place, held, named) in windows.speaks_on() {
        says.bodies(place, held, own_look.iter().cloned());
        says.bodies(place, held, charters_for(&charters, named, is_judged));
    }
    if pause.picture.lanes_wait(clock.local_tick, &driven) {
        return;
    }
    emit_window_relays(&mut says, &mut relay_held, &mut windows);
    let written = regions.take_placed();
    let own = (config.realm, clock.local_tick);
    emit_who_stands_still(&mut says, &mut windows, (&regions, head), written, own);
    for place in windows.lists_end(is_judged) {
        says.rows(place, Vec::new());
        says.stats.window_openings_ended += 1;
    }
    windows.spoke();
    let put_right = windows.put_right();
    says.stats.window_lists_again = put_right.lists_again;
    says.stats.window_changes_untold = put_right.untold;
}

/// ★ WHO STANDS STILL, TO EACH GATEWAY THAT HEARS OF IT (owner-approved 2026-08-27; F8-17b, rule (n) and stage S4t): each row once, and a name where a child stands still
/// no more. The realm asks a child how it stands where that can have changed since it spoke last ([`OpenWindows::news_of_places`], [`ToAll::asks_for`]), each one by one
/// lookup in the book of this tick, and beside that the next children in turn ([`OpenWindows::whose_turn`]). So a quiet tick costs the same with ten parked ships and
/// with ten thousand. `written` names the children whose place was written anew.
///
/// **Example.** A city stands on the home planet, and a pilot comes into range of it. The gateway hears the city's row in that tick, and never again while the city
/// stands there. When no pilot of that gateway has the city in range any more, the gateway hears its name, and lets go of the row.
fn emit_who_stands_still(
    says: &mut Says<'_>,
    windows: &mut OpenWindows,
    (regions, head): (&RealmRegions, &PlacementBook),
    written: BTreeSet<RealmId>,
    (own, now): (RealmId, TickId),
) {
    let movers = windows.movers();
    let news = windows.news_of_places(regions.forest(), written);
    let everybody = everybody_counts(regions, own);
    let turn = windows.whose_turn();
    let stand = |children: BTreeSet<RealmId>, named: &Named| {
        let row = |child: RealmId| {
            let stands = Some(child).filter(|child| named.names(*child));
            stands.and_then(|child| row_that_stands(regions, head, &movers, own, child))
        };
        let rows = children.into_iter().map(|child| (child, row(child)));
        rows.collect::<Vec<(RealmId, Option<RealmSnap>)>>()
    };
    let mut untold = 0;
    for (place, held, named) in windows.speaks_on() {
        let named = everybody.as_ref().unwrap_or(named);
        let asked = held.asks_for(named, news.as_ref());
        let word = held.stand(stand(asked, named), now);
        word.into_iter()
            .for_each(|word| says.who_stands_still(place, word));
        let again = turn.iter().filter(|(of, _)| *of == place);
        for (_, children) in again {
            let word = held.stand(stand(children.clone(), named), now);
            untold += u64::from(word.is_some());
            word.into_iter()
                .for_each(|word| says.who_stands_still(place, word));
        }
    }
    windows.was_untold(untold);
}

/// The children that move now, by their names ([`RealmRegions::moving_now`]). Each other child stands still.
fn who_moves(
    regions: &RealmRegions,
    own: RealmId,
    driven: &crate::stub::authored::MovingChildren,
) -> BTreeSet<RealmId> {
    let moving = regions.moving_now(own, driven);
    moving.map(|child| child.realm).collect()
}

/// Whom a gateway hears of where this realm judges no range: everybody. None where it does.
fn everybody_counts(regions: &RealmRegions, own: RealmId) -> Option<Named> {
    let children = regions.direct_children(own).map(|region| region.realm);
    (!regions.aoi_live()).then(|| Named::everybody(children))
}

/// The row of `child` in the book of the tick where it stands still; none where it moves, and where it is no child here.
fn row_that_stands(
    regions: &RealmRegions,
    head: &PlacementBook,
    movers: &BTreeSet<RealmId>,
    own: RealmId,
    child: RealmId,
) -> Option<RealmSnap> {
    let child = Some(child).filter(|child| !movers.contains(child))?;
    regions.snap_for(own, head, child)
}

/// ★ The check that the harness makes behind each step of each shard (stage S4t; [`OpenWindows::told_otherwise`]): each gateway was told of each still child where it stands,
/// by the realm's own book of the tick. Whether that is so.
#[must_use]
pub fn is_still_as_told(
    windows: &OpenWindows,
    regions: &RealmRegions,
    placements: &Placements,
    driven: &crate::stub::authored::MovingChildren,
    own: RealmId,
) -> bool {
    if windows.is_empty() {
        return true;
    }
    let movers = who_moves(regions, own, driven);
    let everybody = everybody_counts(regions, own);
    let row = |child: RealmId| {
        let head = placements.0.head(own)?;
        row_that_stands(regions, head, &movers, own, child)
    };
    let asked_next = (regions.forest(), regions.placed(), &movers);
    let wrong = windows.told_otherwise(everybody.as_ref(), asked_next, &row);
    wrong.is_none()
}

/// The charters that this realm states to one gateway (ruling B140; SL9): the ones of the children that it hears of, each of them one lookup, never the
/// whole roster.
fn charters_for(
    charters: &ChildCharters,
    named: &Named,
    is_judged: bool,
) -> Vec<(RealmId, BodyStmt)> {
    let stated =
        |(child, bag): (&RealmId, &Vec<u8>)| (*child, BodyStmt::Charter { bag: bag.clone() });
    if is_judged {
        let held = named.all();
        let held = held.filter_map(|child| charters.0.get_key_value(&child));
        held.map(stated).collect()
    } else {
        charters.0.iter().map(stated).collect()
    }
}

/// ★ THE Q2 RELAY FORWARD (Slice C1 — the parent half; owner-approved 2026-08-16, cited on [`RelayHeld`]; F8-17b, rule (n)): each word that a child said of
/// itself since the last tick goes on once to each gateway that hears of the child, and so does the word that is held of a child which a gateway hears of
/// from now on. A new window hears the word of each child that its gateway hears of. The bytes go out EXACTLY as received (forward-or-drop): same seal,
/// same child fence; this shard adds only its own envelope fence. Reliable — the session-reply lane, mirroring `WindowBody`'s reasoning (a lost relay is an
/// invisible realm at exactly the no-flicker moment G-HANDOVER measures).
///
/// **Example.** A hundred pilots of one gateway have a city in range. The city says twice a second who is in it, and the gateway hears each of these words
/// once. Before, it heard each of them a hundred times.
pub(crate) fn emit_window_relays(
    says: &mut Says<'_>,
    held: &mut RelayHeld,
    windows: &mut OpenWindows,
) {
    let news = held.take_news();
    for (place, window, named) in windows.speaks_on() {
        says.what_children_say(place, window, named, (held, &news));
    }
}

/// What the realm says to one gateway in one tick beside the levels, on the lane that loses nothing.
pub(crate) struct Says<'a> {
    pub(crate) realm_fence: Fence,
    pub(crate) now: UniverseTick,
    /// Whether this realm judges who is in range. Where it does not, everybody counts.
    pub(crate) is_judged: bool,
    pub(crate) stats: &'a mut StubStats,
    pub(crate) outbox: &'a mut OutboundBox,
}

impl Says<'_> {
    /// Say each of these statements that is another one than the last one about its realm: the realm's own look, or a child's charter.
    fn bodies(
        &mut self,
        (gateway, window): Place,
        held: &mut ToAll,
        bodies: impl IntoIterator<Item = (RealmId, BodyStmt)>,
    ) {
        for (subject, stmt) in bodies {
            // One bag either way: a realm's own look, a parent-authored marker, or a parent-authored charter (B140).
            // The marker arm is no longer built here (`current_bodies` states no marker since the marker's deletion,
            // 2026-09-04); the pattern keeps the lane honest if the wire ever carries one again.
            let (BodyStmt::SelfLook { bag }
            | BodyStmt::Marker { luma: bag }
            | BodyStmt::Charter { bag }) = &stmt;
            let digest = crate::stub::relay::statement_digest(bag);
            if held.bodies.insert(subject, digest) == Some(digest) {
                continue; // unchanged — send-on-change holds its tongue
            }
            let word = ShardToGateway::WindowBody {
                realm_fence: self.realm_fence,
                window,
                subject,
                stmt,
                authored_at: self.now,
            };
            push_session_reply(self.outbox, gateway, &word);
            self.stats.window_bodies_sent += 1;
        }
    }

    /// The words of the children on one window ([`emit_window_relays`]): `news` are the ones that said something since the last tick.
    fn what_children_say(
        &mut self,
        (gateway, window): Place,
        held: &mut ToAll,
        named: &Named,
        (words, news): (&RelayHeld, &BTreeSet<RealmId>),
    ) {
        let fresh: BTreeSet<RealmId> = if std::mem::take(&mut held.is_new) {
            words.children().collect()
        } else {
            news | named.came()
        };
        let is_heard_of = |child: &RealmId| !self.is_judged | named.names(*child);
        for child in fresh.into_iter().filter(is_heard_of) {
            let Some(word) = words.word_of(child) else {
                continue; // it sleeps, or it did not speak yet
            };
            let word = ShardToGateway::WindowRelayed {
                realm_fence: self.realm_fence,
                window,
                child,
                child_fence: word.fence,
                statements: word.own.clone(),
                // The interior half, forwarded SEALED and verbatim (look horizon slice 3
                // — G-VERBATIM pins the byte-identity). The gateway is the first opener.
                interior: word.interior.clone(),
            };
            push_session_reply(self.outbox, gateway, &word);
            self.stats.window_relays_forwarded += 1;
        }
    }

    /// Say who stands still since now or elsewhere, and who does no more, in words of which each one fits a stream's frame.
    ///
    /// - A whole list begins with a word of names that names nobody, and ends with rows of nobody.
    /// - Of a change the names come first, and the rows behind them say their tick, also where there are none.
    fn who_stands_still(&mut self, place: Place, word: StillWord) {
        if word.is_whole {
            self.names(place, Vec::new());
        }
        for part in word.goes.chunks(NAMES_A_WORD) {
            self.names(place, part.to_vec());
        }
        for part in word.rows.chunks(ROWS_A_WORD) {
            self.rows(place, part.to_vec());
        }
        if word.is_whole | word.rows.is_empty() {
            self.rows(place, Vec::new());
        }
        self.stats.window_static_rows_sent += 1;
    }

    /// The children `removed` stand still no more for this gateway, from the tick of the rows on that come next.
    fn names(&mut self, (gateway, window): Place, removed: Vec<RealmId>) {
        let word = ShardToGateway::WindowMembership {
            window,
            added: Vec::new(),
            removed,
        };
        push_session_reply(self.outbox, gateway, &word);
    }

    fn rows(&mut self, (gateway, window): Place, rows: Vec<RealmSnap>) {
        let word = ShardToGateway::WindowStaticRows {
            realm_fence: self.realm_fence,
            window,
            authored_at: self.now,
            rows,
        };
        push_session_reply(self.outbox, gateway, &word);
    }
}

/// Stamp `rows` with the tick `at`. The rows of one level all carry the tick of its book, so a comparison of two levels
/// stamps both with one tick.
fn stamp_rows(rows: &mut [RealmSnap], at: UniverseTick) {
    for row in rows {
        row.pose.universe_tick = at;
    }
}

/// The realm's CURRENT self-authored body set — its OWN look (from its boot extent via
/// [`RealmRegions::own_shape`], never any parent's row about it — SL3) plus one point-of-light
/// marker per DIRECT child, GLOWING OR NOT (look_horizon.md slice 1, Q2 APPROVED — the presence
/// floor): a glowing child's bag carries its photometric datum plus its circumscribed extent, a
/// non-glowing child's the extent ALONE — one radius, nothing else (the one-radius law: a bound
/// is a promise about space; a look is a statement about appearance; the child's own picture
/// supersedes the whole bag the instant it runs). The extent is the SAME
/// `circumscribed_extent()` the parent's SL7 proxy fold already reads. Shared by
/// [`emit_window_bodies`] and the Q2 relay ship, so the direct lane and the relayed lane can
/// never state different bodies.
///
/// ★ AND ONE CHARTER PER BODIED DIRECT CHILD (ruling B140): the charter the parent computed for it
/// ([`ChildCharters`]) — what the child IS and how it moves, which the child itself no longer states.
pub(crate) fn current_bodies(
    config: &StubConfig,
    regions: &RealmRegions,
    child_luma: &BTreeMap<RealmId, (u8, f64)>,
    charters: &BTreeMap<RealmId, Vec<u8>>,
) -> Vec<(RealmId, BodyStmt)> {
    let own = own_look(config, regions, child_luma).map(|look| (config.realm, look));
    let mut bodies: Vec<(RealmId, BodyStmt)> = own.into_iter().collect();
    // ★ A PARENT POSITIONS ITS CHILDREN AND NEVER DRAWS THEM (owner ruling 2026-09-02 R2, step 5,
    // deleted 2026-09-04 after step 4 — the reach — landed): the one point-of-light marker per
    // direct child this loop used to state is gone. A child in reach runs and draws itself; a child
    // out of reach is drawn by nobody. The galaxy's star field is the one exception and it is the
    // galaxy's OWN look, shipped once by the gateway. Example: System 7 states its own shell here
    // and nothing about its planets' looks; a planet the pilot can see is awake and states its own.
    bodies.extend(
        charters
            .iter()
            .map(|(child, bag)| (*child, BodyStmt::Charter { bag: bag.clone() })),
    );
    bodies
}

/// How this realm looks, by its own word; None for a realm that has no look.
///
/// THE BOUND/LOOK SPLIT (real-scale design §3.0): what a realm STATES about its appearance
/// is its LOOK — the bound is a containment promise and is never drawn. A look-less realm
/// (the ambient Universe/Galaxy) states nothing: undrawable structurally, not by a cull.
fn own_look(
    config: &StubConfig,
    regions: &RealmRegions,
    child_luma: &BTreeMap<RealmId, (u8, f64)>,
) -> Option<BodyStmt> {
    let look = regions.own_look(config.realm)?;
    // THE STAR-LOOK EXTENSION SEAM (ruling C): the running realm's own bag carries
    // its photometric datum beside the outline when it has one — the star (and its
    // system) keeps its colour through the wake handover. Future star parameters
    // are future tags on this same bag (skip-unknown makes them free).
    // ★ THE SURFACE TAG (slice 5, R-8): a seed-shaped realm states its frame and the
    // declared generator tag beside its outline; a hull states none.
    // ★ NO CHARTER TAG (ruling B140): the body's physical facts are its PARENT's
    // statement now; the realm states its own solved SEA beside the surface instead
    // (`TAG_SEA`), and the gateway composes the two.
    let luma = child_luma.get(&config.realm).copied();
    let bag = match config.surface {
        // ★ THE ARTIFACT TAG (the far-view ship): the digest of the artifact this
        // realm serves, so every gateway that draws it asks for the shape.
        Some(surface) => vd_core::look::surface_look_bag_told(
            &look,
            luma,
            &surface,
            config.artifact,
            config.sea_mm,
        ),
        None => vd_core::look::self_look_bag(&look, luma),
    };
    Some(BodyStmt::SelfLook { bag })
}

/// THE WINDOW LANE's per-tick emitter (`docs/design/window_lane.md` §2.9): a realm STATES what it
/// lawfully owns, once per tick, to whoever holds a window on it. No realm authority ⇒ silent.
///
/// It states two things and nothing else: where its DIRECT CHILDREN are, in its own frame
/// ([`emit_window_frames`]); and, one hop up, its own statements SEALED for its parent to forward verbatim
/// ([`InterShardFlow::WindowRelay`] — the Q2 ruling). Whom its lookers have in range goes before it, by the AoI pass of the same tick
/// ([`emit_window_membership`]); what it looks like and what its children say of themselves go behind it ([`emit_window_rosters`]).
///
/// WHAT IT NO LONGER DOES (window lane Slice C2, minor 19 — the deletion): it does not cascade
/// anyone's rows DOWN into a child's process, it does not ship its rows UP for a parent to restate
/// and re-fan, it does not fan a child's held interior, and it does not emit the old opaque
/// per-tick realm datagram (`ShardToGateway::RealmFrame`) — the `Occupants` window frame subsumes
/// that emit (§2.9 step 3), and the composed feed has been the client's one scene author since the
/// minor-18 flag day. Nothing of the picture passes between realms any more.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_realm_frames(
    config: Res<StubConfig>,
    clock: Res<ClockSample>,
    authority: Res<RealmAuthority>,
    regions: Res<RealmRegions>,
    placements: Res<Placements>,
    // THE STAR CATALOGUE this shard states (S11) — planted by the boot, shipped here, never derived.
    // The resolved parent the Q2 relay ships to (`None` at a root shard / before the first parent
    // Head reply ⇒ nothing goes up this tick).
    parent_node: Res<ParentRealmNode>,
    mut stats: ResMut<StubStats>,
    mut outbox: ResMut<OutboundBox>,
    // THE WINDOW LANE (Slice A + C1) — the registry this emitter serves, the boot-planted marker
    // roster, and the Q2 relay's two stores (the child-side ship memo + the parent-side holder),
    // bundled as ONE tuple `SystemParam` (bevy's 16-param ceiling — the established mechanical
    // arity fix). Destructured below.
    window_lane: WindowLaneStores,
    // ★ F8-13 (ruling PH83; the step 1 plan's §3.114 part (b)): the picture's wait after a resume.
    pause: Res<crate::stub::pause::RealmPause>,
) {
    let (mut windows, child_luma, mut relay_ship, mut relay_held, verdict, driven, charters) =
        window_lane;
    let Some(realm_fence) = authority.0 else {
        return;
    };
    // ★ F8-13 (§3.114 part (b); D-PHYS-1 (vvvvvv)): after a resume no window frame and no relay leaves until each
    // paused child's own head answered, at most one cadence: a paused child may stand in another realm by now. The
    // static rosters wait with them ([`emit_window_rosters`]), and so does the end of each window's opening.
    // Example: the orchestrator brought a ship back to System 7 while the galaxy was cut off; at the heal the galaxy
    // sends no window frame until the ship's head says so, and then none of them holds the ship.
    if pause.picture.lanes_wait(clock.local_tick, &driven) {
        stats.windows_held_at_resume += 1;
        return;
    }

    // The authored child rows — one per DIRECT child, static and moving alike (owner Q3; the movers-
    // only filter was the last rival motion test). EMPTY only for a childless leaf. Each row is the
    // child's placement in THIS shard's own frame, shipped as authored — the shard composes nothing
    // and never learns where it sits.
    // The HEAD book — authored this same tick by the one writer (`author_placements` runs first on
    // the schedule and this system shares its `has_synced` gate), so the invariant is stated, never
    // hoped. Every statement below reads THESE rows.
    let head = placements
        .0
        .head(config.realm)
        .expect("the writer authors every held anchor before the feed runs");
    if !windows.is_empty() {
        // ★ THE MOVERS, BY LOOKUP (owner ruling 2026-09-02 R8 item 1; SL9): the orbiting and the driven are a named set, and the row of each one that a
        // gateway hears of is one lookup. The roster is never walked here.
        let movers = who_moves(&regions, config.realm, &driven);
        let everybody = everybody_counts(&regions, config.realm);
        let is_here = |child: RealmId| regions.direct_child(config.realm, child).is_some();
        let now = (clock.local_tick, super::window_life_ticks(&config));
        let levels = windows.levels(movers, everybody.as_ref(), now, &is_here);
        let levels = levels.into_iter();
        let rows = |names: BTreeSet<RealmId>| regions.snaps_for(config.realm, head, names);
        let levels: Vec<(Place, Vec<RealmSnap>)> =
            levels.map(|(place, names)| (place, rows(names))).collect();
        emit_window_frames(
            &config,
            &clock,
            realm_fence,
            &regions,
            head,
            &levels,
            &windows,
            &mut stats,
            &mut outbox,
        );
        // The bodies and the static rosters ship from `emit_window_rosters`, right behind this. All of it runs AFTER the
        // range fold of this same tick, so a window opened this tick is served the children in
        // its range on this tick (owner decision 3, 2026-09-02 — R10).
    }
    // ★ NO SKY IS STATED HERE ANY MORE (S11, owner ruling 2026-08-27 — "we're passing the Galaxy just
    // once over reliable lane"). A shard folded its sky from the realms IT booted, so the sky a player
    // received depended on which shard they were subscribed to: a home star system states ONE star, its
    // own, and a player never draws their own star because they are standing inside it. MEASURED on a
    // dual cluster — the galaxy shard held 3, the client held 1, and drew 0.
    //
    // "ONCE" means one sky, the same for everybody. The GATEWAY holds it now: it is the one party that
    // sees every session and the whole forest. See `gateway::window_lane::emit_sky`.
    stats.window_rows_settling = windows.settling();
    // The words of the children that went silent (also with no window at all: a reaped child's stale seal cannot linger past the derived
    // TTL). What is held goes on behind this ([`emit_window_rosters`]).
    relay_held.prune(clock.local_tick, relay_ttl_ticks(&config));
    // THE Q2 RELAY SHIP (Slice C1 — the child half; the tombstoned shape lane's successor,
    // owner-approved 2026-08-16: docs/design/owner_decisions_2026-08-15.md addendum +
    // docs/design/window_lane.md §5 RULINGS). This realm's VERBATIM self-authored statements —
    // its authored interior level (also the roster its markers are vouched against), its own
    // look, its markers — SEALED (`seal_relay_statements`) and shipped ONE hop up for the parent
    // to hold unopened and forward. Send-on-change on the (parent, LEVEL ROWS + bodies) — the
    // level is part of the statement batch, so a realm with ORBITING children ships every tick
    // (the rate of the up-observation lane this relay replaced; a static interior stays quiet) —
    // re-asserted on the AoI cadence, at each beat of the shard's own time (a restarted parent holds relays
    // only in RAM); the parent
    // resolving IS the relay-subscription moment (the memo never matches a fresh parent). A
    // childless LEAF still owes its look to outside observers, so this runs unconditionally.
    let cadence = aoi_recheck_cadence(&config);
    let relay_due = clock.beats(cadence);
    if let Some(parent) = parent_node.0 {
        // ★ THE RELAY CARRIES THE CHILDREN IN RANGE (owner decision 3, 2026-09-02 — R10): the fold
        // verdict of this realm (the union over every looker), plus every child that can move, exactly as a window
        // does — a galaxy relaying 233,220 sleeping systems to the universe is the same flood by
        // another road. With no live band nothing is out of range, as today.
        // ★ A PARKED SHIP TOO (F8-17b, rule (o)): it stands still, and nobody inside has it in range when its last player steps out of the
        // carrier. Example: a shuttle is parked in the hangar of a freighter. Its pilot walks out of the freighter's door, and sees the shuttle in the hangar
        // behind them.
        let relay_admitted: Option<BTreeSet<RealmId>> = regions.aoi_live().then(|| {
            let mut set = verdict.0.clone();
            set.extend(regions.moving_children_of(config.realm, &driven));
            set
        });
        let mut realms: Vec<RealmSnap> = match &relay_admitted {
            Some(set) => regions.snaps_for(config.realm, head, set.iter().copied()),
            None => regions.authored_realm_snaps(config.realm, head),
        };
        let mut bodies = current_bodies(&config, &regions, &child_luma.0, &charters.0);
        // ★ A BODY RIDES ONLY BESIDE ITS ROW (2026-09-04, the sixth flight): the gateway vouches a
        // relayed body against THIS relay's own level, so a child the rows do not carry yet — a
        // hull adopted this tick, whose placement the book states next tick — must not be named by
        // a body either, or the gateway drops it as mis-authored and counts a fault. The two sets
        // are drawn from the same regions, one tick apart; this makes them one statement.
        let rostered: BTreeSet<RealmId> = realms.iter().map(|r| r.realm).collect();
        bodies.retain(|(subject, _)| (*subject == config.realm) | rostered.contains(subject));
        if !bodies.is_empty() {
            // THE SEALED INTERIOR FORWARD (look horizon slice 3, owner-approved 2026-08-17 —
            // look_horizon.md RULINGS + §2 ASK A): each held child batch's OWN half, verbatim,
            // membership-gated by this realm's own in-band verdict (§3.4.5). The held INTERIOR
            // halves never join — `build_relay_interior` reads only `own`, and the carried type
            // has no field a third level could ride in. The interior joins the ship
            // fingerprint, so a grandchild's picture change re-ships even when this realm's
            // own statements are unchanged (§5.4's staleness law, up-leg half).
            let interior = build_relay_interior(&relay_held, &verdict.0);
            // ★ COMPARED WITHOUT THE TICK OF ITS ROWS (F8-13 part (f)): the change test reads what the rows state, as
            // `look_horizon.md` §3.7 has it, and the re-assert follows the universe clock too. Example: every ship on
            // the planet is parked, so the planet tells its star system about them twice a second, not at each tick.
            stamp_rows(&mut realms, UniverseTick(0));
            let values = postcard::to_allocvec(&(&realms, &bodies, &interior))
                .expect("closed wire enums serialize infallibly");
            stamp_rows(&mut realms, head.at());
            // ★ ONLY A PICTURE AT REST IS QUIET (F8-13, ADDED after the review of its code; §3.114 item 9 (c)): the
            // gateway moves a relayed row on by its velocity from the tick of its relay, so a row that states a velocity
            // needs the relay of each tick. Example: a paused ship stands still with the velocity that it had, 200 m/s.
            // With a picture each half second it was drawn up to 100 m ahead of its place and back.
            let at_rest = realms.iter().all(|row| row.pose.vel == DVec3::ZERO);
            // ★ AND A TURN THAT ENDED IS SAID TWICE (F8-16a; [`RelaySent::turned`]).
            let quiet = relay_ship.0.as_ref().is_some_and(|last| {
                at_rest
                    & !last.turned
                    & (last.parent == parent)
                    & (last.values == values)
                    & !last.is_over(clock.universe_tick, cadence)
            });
            if relay_due | !quiet {
                let mut statements = vec![vd_wire::session_flow::RelayedStatement::Level {
                    at: clock.universe_tick,
                    rows: realms.clone(),
                }];
                statements.extend(bodies.into_iter().map(|(subject, stmt)| {
                    vd_wire::session_flow::RelayedStatement::Body {
                        subject,
                        stmt,
                        authored_at: clock.universe_tick,
                    }
                }));
                outbox.push_flow(
                    parent,
                    MsgClass::Saga,
                    &InterShardFlow::WindowRelay(vd_wire::intershard::WindowRelay {
                        child: config.own_coord.clone(),
                        realm_fence,
                        own: vd_wire::session_flow::seal_relay_statements(&statements),
                        interior,
                    }),
                );
                stats.window_relays_sent += 1;
                let to = (parent, clock.universe_tick);
                relay_ship.0 = Some(RelaySent::behind(
                    relay_ship.0.as_ref(),
                    to,
                    &realms,
                    values,
                ));
            }
        }
    }
}

/// THE WINDOW LANE's emitter stores bundled into ONE tuple `SystemParam` (bevy's 16-param
/// ceiling; a mechanical arity fix, destructured right back inside [`emit_realm_frames`]): the
/// registry, the boot-planted marker roster, the Q2 relay's two stores (the child-side ship
/// memo + the parent-side holder), and (look horizon slice 3) the read-only shared in-band
/// verdict the interior forward gates on (§3.4.5 — written by the AoI fold, read here).
/// The roster emitter's stores, bundled as ONE tuple `SystemParam` (bevy's 16-param ceiling).
type RosterLane<'w> = (
    ResMut<'w, OpenWindows>,
    Res<'w, ChildLuma>,
    Res<'w, crate::stub::authored::MovingChildren>,
    Res<'w, ChildCharters>,
    // F8-15e part (i): the picture's wait after a resume.
    Res<'w, crate::stub::pause::RealmPause>,
    // F8-17b (rule (n)): what the children say of themselves.
    ResMut<'w, RelayHeld>,
);

type WindowLaneStores<'w> = (
    ResMut<'w, OpenWindows>,
    Res<'w, ChildLuma>,
    ResMut<'w, RelayShip>,
    ResMut<'w, RelayHeld>,
    Res<'w, InBandVerdict>,
    // D-MOVE-2 — the driven children this realm holds. The lane split below must ask it, or a ship
    // under thrust is filed as STANDING STILL. See the split for what that costs.
    Res<'w, crate::stub::authored::MovingChildren>,
    // B140 — the charters this realm states about its bodied children (the relay carries them).
    Res<'w, ChildCharters>,
);

/// ★ WHOM THE LOOKERS HAVE IN RANGE, to each of their windows (F8-17b, rules (l) and (n), stage S4t; [`OpenWindows::follow`]): the whole list at the open, and then
/// what changes in it. Reliable, on the session-reply lane; a list that stays says nothing. The list gates the
/// BODIES and the interiors downstream, never the rows of who moves.
pub(crate) fn emit_window_membership(
    (own, now): (RealmId, TickId),
    windows: &mut OpenWindows,
    ranges: &super::ranges::Ranges,
    outbox: &mut OutboundBox,
    stats: &mut StubStats,
) {
    for word in windows.follow(ranges, own, now) {
        let (gateway, window) = word.place;
        let word = ShardToGateway::WindowMembership {
            window,
            added: word.added,
            removed: word.removed,
        };
        push_session_reply(outbox, gateway, &word);
        stats.window_memberships_sent += 1;
    }
}
