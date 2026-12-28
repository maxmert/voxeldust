//! ★ F8-13, ONE PASS AT THE RENEWAL BEAT (ruling PH83; the step 1 plan's §3.114 part (c), gate 7 and a reading of
//! gate 12; D-PHYS-1 (uuuuuuu)). Before F8-13 each renewal beat passed over the shard's book of copies three times: for
//! the renewals, for F7-6's silent copies and for F8-7's picture copies. Now one pass reads each copy once. The three
//! older passes stay here as the specification ([`three_passes`]): over 200 drawn books the one pass gives the same
//! lists, entry for entry and in the same order, with the same next ask kept in each copy.
//!
//! **Example.** The planet's shard holds 60 copies: players that walk, players whose gateway died, and copies of
//! players that walked on into System 7. At a beat the one pass renews the same leases as before, asks for the head of
//! the same sessions, and asks once for each player whose picture copy is due.

use super::*;
use crate::drawn::{draw, once_in};
use crate::stub::beat::{BeatAsks, BeatView, read_copy};
use crate::stub::silent_copy::is_silent;
use crate::stub::stale_picture::{is_due, is_picture_copy};
use crate::stub::waiting::{TombState, Tombstones};
use crate::stub::{CopyBook, HandoffHold, HoldRole, stick_life_ticks};

/// The renewal beat of the drawn cases (ticks).
const BEAT: u64 = 10;

/// Their max self-fence grace (ticks): a picture copy asks once in each period of it.
const MAX_GRACE: u64 = 100;

/// How many books G-ONE-BEAT-PASS draws, how many copies each one holds, and how many players they are copies of (fewer
/// than the copies, so some players have two copies in one book).
const BOOKS: u64 = 200;
const COPIES: u64 = 60;
const THINGS: u64 = 40;

fn beat_config() -> StubConfig {
    StubConfig {
        lease_renew_interval_ticks: BEAT,
        max_self_fence_grace_ticks: MAX_GRACE,
        ..config()
    }
}

/// The `n`-th player.
fn thing(n: u64) -> EntityId {
    EntityId::pack(EntityKind::Player, 10, n + 1, 0)
}

/// A drawn copy at the local tick `now`: its state, its grant, its gateway, its stick, its next ask and its fences.
fn drawn_copy(state: &mut u64, now: u64) -> Dot {
    let entity = thing(draw(state) % THINGS);
    let fence = Fence(1 + draw(state) % 4);
    // One ghost in two is a whole count of graces and less than one beat old, so its ask is due at this beat.
    let started = [
        draw(state) % (now + 1),
        now.saturating_sub(MAX_GRACE * (1 + draw(state) % 3) + draw(state) % BEAT),
    ];
    let since_tick = TickId(started[usize::from(once_in(state, 2))]);
    let authority = match draw(state) % 6 {
        0 | 1 => Authority::Owned { fence },
        2 | 3 => Authority::Ghost {
            source_fence: fence,
            since_tick,
        },
        4 => Authority::Paused { fence },
        _ => Authority::Frozen {
            transfer: TransferId(9),
            fence,
        },
    };
    Dot {
        granted: !once_in(state, 6),
        departing: once_in(state, 8),
        adopting: once_in(state, 8),
        gateway: [GATEWAY, ORCH][usize::from(once_in(state, 6))],
        stick_at: TickId(now.saturating_sub(draw(state) % 8)),
        stick_said: vd_core::UniverseTick(0),
        session_ask_at: TickId(now.saturating_sub(4) + draw(state) % 8),
        entity_fence: Fence(1 + draw(state) % 4),
        ..slice6_dot(entity, config().frame, authority)
    }
}

/// One drawn case: a beat, a book, and the stores that the three rules read.
struct Case {
    now: TickId,
    book: Vec<(SessionId, Dot)>,
    in_flight: RequestInFlight,
    holds: HandoffHolds,
    tombs: Tombstones,
}

fn drawn_case(state: &mut u64) -> Case {
    let now = BEAT * (1 + draw(state) % 40);
    let book: Vec<(SessionId, Dot)> = (1..=COPIES)
        .map(|n| (SessionId(u128::from(n)), drawn_copy(state, now)))
        .collect();
    let mut drawn = Case {
        now: TickId(now),
        book,
        in_flight: RequestInFlight::default(),
        holds: HandoffHolds::default(),
        tombs: Tombstones::default(),
    };
    for n in 0..THINGS {
        if once_in(state, 5) {
            drawn.in_flight.0.insert(thing(n), TransferId(8));
        }
        if once_in(state, 5) {
            drawn.holds.0.insert(
                (thing(n), HoldRole::Source),
                HandoffHold {
                    takeover_fence: Fence(2),
                    opened_at: TickId(1),
                    taken_at: None,
                    deleted_at: None,
                },
            );
        }
    }
    for (session, dot) in &drawn.book {
        if once_in(state, 6) {
            drawn.tombs.start(*session, TombState::of(dot), 0);
        }
    }
    drawn
}

/// What one beat gave: the renewals, the asks (the sessions' heads, then the things' heads) and how many of each.
#[derive(Debug, PartialEq)]
struct Beat {
    renewals: Vec<(DirectoryKey, Fence)>,
    asks: Vec<DirectoryOp>,
    asked: (u64, u64),
}

/// The next ask that each copy of `book` keeps.
fn next_asks(book: &CopyBook) -> Vec<TickId> {
    book.values().map(|d| d.session_ask_at).collect()
}

/// ★ THE SPECIFICATION: the three passes of before F8-13 (`641be61b`), in their order.
fn three_passes(book: &mut CopyBook, view: &BeatView<'_>) -> Beat {
    let renewals: Vec<(DirectoryKey, Fence)> = book
        .values()
        .filter(|d| d.granted & !d.departing & d.renews_its_lease())
        .map(|d| (DirectoryKey::Entity(d.entity), d.entity_fence))
        .collect();
    let (life, now) = (stick_life_ticks(view.config), view.now);
    let mut asks: Vec<DirectoryOp> = book
        .iter_mut()
        .filter(|(_, dot)| {
            is_silent(dot, view.in_flight, now, life, view.config.orchestrator)
                & (now >= dot.session_ask_at)
        })
        .map(|(session, dot)| {
            dot.session_ask_at = TickId(now.0.saturating_add(1));
            DirectoryOp::HeadRead {
                key: DirectoryKey::Session(*session),
            }
        })
        .collect();
    let silent = asks.len() as u64;
    let due = |dot: &Dot| match dot.authority {
        Authority::Ghost { since_tick, .. } => is_due(since_tick, now, MAX_GRACE, BEAT),
        _ => false,
    };
    let things: BTreeSet<EntityId> = book
        .iter()
        .filter(|(session, dot)| is_picture_copy(dot, **session, view.holds, view.tombs) & due(dot))
        .map(|(_, dot)| dot.entity)
        .collect();
    let pictures = things.len() as u64;
    asks.extend(things.into_iter().map(|entity| DirectoryOp::HeadRead {
        key: DirectoryKey::Entity(entity),
    }));
    Beat {
        renewals,
        asks,
        asked: (silent, pictures),
    }
}

/// The game's one pass.
fn one_pass(book: &mut CopyBook, view: &BeatView<'_>) -> Beat {
    let mut asks = BeatAsks::default();
    let mut stats = StubStats::default();
    let renewals: Vec<(DirectoryKey, Fence)> = book
        .iter_mut()
        .filter_map(|(session, dot)| read_copy(*session, dot, view, &mut asks))
        .collect();
    let asks: Vec<DirectoryOp> = asks.into_ops(&mut stats).collect();
    Beat {
        renewals,
        asks,
        asked: (stats.session_heads_asked, stats.picture_heads_asked),
    }
}

/// ★ G-ONE-BEAT-PASS (§3.114 gate 7; written before its run): over 200 drawn books of 60 copies in each state, the one
/// pass gives the three lists of the three older passes, entry for entry and in the same order, with the same next ask
/// kept in each copy and the same counts. The draws reach each list: at least 1 000 renewals, 300 asks of silent copies
/// and 100 asks of picture copies over the 200 books. Predicted on the scaffold: PASSES (the older passes run).
#[test]
fn g_one_beat_pass_gives_the_lists_of_the_three_older_passes() {
    let cfg = beat_config();
    let mut state = 0x0008_0013_0007_u64;
    let (mut renewals, mut silent, mut pictures) = (0_u64, 0_u64, 0_u64);
    for case in 0..BOOKS {
        let drawn = drawn_case(&mut state);
        let view = BeatView {
            in_flight: &drawn.in_flight,
            holds: &drawn.holds,
            tombs: &drawn.tombs,
            config: &cfg,
            now: drawn.now,
        };
        let mut before: CopyBook = drawn.book.iter().copied().collect();
        let mut after: CopyBook = drawn.book.iter().copied().collect();
        let (wanted, got) = (
            three_passes(&mut before, &view),
            one_pass(&mut after, &view),
        );
        assert_eq!(
            (&got, next_asks(&after)),
            (&wanted, next_asks(&before)),
            "book {case} at the beat {:?}: (the lists, the next ask of each copy)",
            drawn.now
        );
        renewals += got.renewals.len() as u64;
        silent += got.asked.0;
        pictures += got.asked.1;
    }
    println!("G-ONE-BEAT-PASS: {renewals} renewals, {silent} silent asks, {pictures} picture asks");
    assert!(
        renewals >= 1_000,
        "the draws reach the renewals: {renewals}"
    );
    assert!(silent >= 300, "the draws reach the silent copies: {silent}");
    assert!(
        pictures >= 100,
        "the draws reach the picture copies: {pictures}"
    );
}

/// The wall time of `run`, in milliseconds.
// The reading times its own run: the wall clock is the reading, never the law's input.
#[allow(clippy::disallowed_methods)]
fn wall_ms(run: impl FnOnce()) -> f64 {
    let start = std::time::Instant::now();
    run();
    start.elapsed().as_secs_f64() * 1.0e3
}

/// ★ G-BEAT-COST (§3.114 gate 12; NOT A GATE; a release build on this Mac; its prediction written before its run): one
/// renewal beat's lists over 10 000 copies that hold their leases with a live input, the median of 101 beats: the three
/// passes of before F8-13, and the one pass. PREDICTED: 0.06 to 0.15 ms before, 0.03 to 0.1 ms after.
///
/// **Example.** 10 000 players stand on the home planet, and the beat comes each half second.
/// `cargo test --release -p vd-sim --lib reading_the_cost_of_one_beat -- --ignored --nocapture`
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
fn reading_the_cost_of_one_beat() {
    const PLAYERS: u64 = 10_000;
    const NOW: TickId = TickId(1_000);
    let cfg = beat_config();
    let (in_flight, holds, tombs) = (
        RequestInFlight::default(),
        HandoffHolds::default(),
        Tombstones::default(),
    );
    let view = BeatView {
        in_flight: &in_flight,
        holds: &holds,
        tombs: &tombs,
        config: &cfg,
        now: NOW,
    };
    let mut book: CopyBook = (0..PLAYERS)
        .map(|n| {
            let owned = Authority::Owned { fence: Fence(1) };
            let dot = Dot {
                stick_at: NOW,
                stick_said: vd_core::UniverseTick(0),
                ..slice6_dot(thing(n), config().frame, owned)
            };
            (SessionId(u128::from(n) + 1), dot)
        })
        .collect();
    for (name, beat) in [
        (
            "three passes",
            three_passes as fn(&mut CopyBook, &BeatView<'_>) -> Beat,
        ),
        ("one pass", one_pass),
    ] {
        let mut runs: Vec<f64> = (0..101)
            .map(|_| {
                let mut renewals = 0;
                let took = wall_ms(|| renewals = beat(&mut book, &view).renewals.len());
                assert_eq!(
                    renewals as u64, PLAYERS,
                    "{name}: each copy renews its lease"
                );
                took
            })
            .collect();
        runs.sort_by(f64::total_cmp);
        println!(
            "[G-BEAT-COST] {name}: {:.4} ms a beat beside 10 000 copies",
            runs[runs.len() / 2]
        );
    }
}
