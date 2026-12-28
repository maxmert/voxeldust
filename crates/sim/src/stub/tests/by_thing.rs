//! ★ F7-9b, THE BOOK'S INDEX BY THE THING (ruling PH76; the step 1 plan's §3.106; D-PHYS-1 (qqqq)): the book of copies
//! keeps an index from each thing to its copies at each change of its keys, and a step reads the copies of its own thing
//! alone. Each prediction was written before its run (§3.106 item 4).
//!
//! **Example.** 10 000 players stand on the home planet, and one of them walks out into System 7. The demote of that
//! player reads the index and finds its one copy. It reads no copy of the other 9 999 players.

use super::*;
use crate::stub::CopyBook;
use vd_core::rng::SplitMix64;

/// The thing of number `n`: a player's id.
fn thing(n: u64) -> EntityId {
    EntityId::pack(EntityKind::Player, 1, n, 0)
}

/// A copy of `entity`: the shared fixture's copy, owned at fence 1.
fn copy_of(entity: EntityId) -> Dot {
    slice6_dot(entity, config().frame, Authority::Owned { fence: Fence(1) })
}

/// The copies of `entity` as a pass over the whole book lists them (the old search): each copy whose thing is `entity`,
/// in the order of the sessions.
fn by_pass(book: &CopyBook, entity: EntityId) -> Vec<SessionId> {
    book.iter()
        .filter(|(_, dot)| dot.entity == entity)
        .map(|(session, _)| *session)
        .collect()
}

/// The copies of `entity` as the book's search lists them.
fn by_index(book: &CopyBook, entity: EntityId) -> Vec<SessionId> {
    book.copies_of(entity).map(|(session, _)| session).collect()
}

/// After `change`: for each of `things` the search lists the copies that the old pass lists, in their order, and the
/// check of the index holds.
fn assert_indexed(book: &CopyBook, things: &[EntityId], change: &str) {
    for entity in things {
        assert_eq!(
            by_index(book, *entity),
            by_pass(book, *entity),
            "the copies of {entity:?} after {change}"
        );
    }
    assert!(
        book.copies_are_indexed_by_thing(),
        "the index by the thing is not exact after {change}"
    );
}

/// ★ GATE 1, G-THING-INDEX a (§3.106 item 4): each kind of change of the book's keys keeps the index (an insert of a new
/// copy, an insert under a session that holds a copy of another thing, an insert under a session that holds a copy of
/// the same thing, a remove, a remove of a session with no copy, a clear, and a book built from a list). PREDICTED on
/// the scaffold: the lists PASS, and the check FAILS at the first copy.
#[test]
fn g_thing_index_a_each_kind_of_change_keeps_the_index() {
    let (a, b, c, none) = (thing(1), thing(2), thing(3), thing(99));
    let things = [a, b, c, none];
    let mut book = CopyBook::default();
    assert_indexed(&book, &things, "no change");
    // An insert of a new copy: a login, an input slot, a re-home's landing.
    assert_eq!(book.insert(SessionId(5), copy_of(a)), None);
    assert_indexed(&book, &things, "an insert of a new copy");
    // A second copy of the same thing at a smaller session, and a copy of another thing.
    assert_eq!(book.insert(SessionId(2), copy_of(a)), None);
    assert_eq!(book.insert(SessionId(9), copy_of(b)), None);
    assert_indexed(&book, &things, "two more inserts");
    assert_eq!(by_index(&book, a), vec![SessionId(2), SessionId(5)]);
    // The join's form: an insert under a session that holds a copy of another thing.
    assert_eq!(
        book.insert(SessionId(9), copy_of(c)).map(|dot| dot.entity),
        Some(b)
    );
    assert_indexed(
        &book,
        &things,
        "an insert under a session that held a copy of another thing",
    );
    assert_eq!(by_index(&book, b), Vec::<SessionId>::new());
    assert_eq!(by_index(&book, c), vec![SessionId(9)]);
    // An insert under a session that holds a copy of the same thing.
    assert_eq!(
        book.insert(SessionId(5), copy_of(a)).map(|dot| dot.entity),
        Some(a)
    );
    assert_indexed(
        &book,
        &things,
        "an insert under a session that held a copy of the same thing",
    );
    // A remove, and a remove of a session that holds no copy.
    assert_eq!(book.remove(&SessionId(2)).map(|dot| dot.entity), Some(a));
    assert_eq!(book.remove(&SessionId(2)), None);
    assert_indexed(&book, &things, "a remove");
    assert_eq!(by_index(&book, a), vec![SessionId(5)]);
    // A clear.
    book.clear();
    assert_eq!(book.len(), 0);
    assert_indexed(&book, &things, "a clear");
    // A book built from a list: a fixture's form.
    let built: CopyBook = [
        (SessionId(7), copy_of(b)),
        (SessionId(3), copy_of(b)),
        (SessionId(4), copy_of(c)),
    ]
    .into_iter()
    .collect();
    assert_indexed(&built, &things, "a book built from a list");
    assert_eq!(by_index(&built, b), vec![SessionId(3), SessionId(7)]);
}

/// ★ GATE 2, G-THING-INDEX b (§3.106 item 4): 2 000 changes drawn from a fixed seed: inserts under new and used
/// sessions, with things drawn from 16 (so a thing has 0 to about 10 copies), removes, and a clear at change 1 000.
/// After each change, for each of the 16 things, the search gives the old pass's list, and the check holds. PREDICTED on
/// the scaffold: the lists PASS, and the check FAILS.
#[test]
fn g_thing_index_b_random_changes_keep_the_index() {
    let things: Vec<EntityId> = (1..=16).map(thing).collect();
    let mut rng = SplitMix64::new(0x5eed_f79b);
    let mut book = CopyBook::default();
    for change in 0..2_000u32 {
        let session = SessionId(u128::from(rng.range_u64(1, 64)));
        let entity = things[usize::try_from(rng.range_u64(0, 16)).expect("an index under 16")];
        let what = match (change == 1_000, rng.range_u64(0, 3)) {
            (true, _) => {
                book.clear();
                "a clear"
            }
            (false, 0) => {
                book.remove(&session);
                "a remove"
            }
            (false, _) => {
                book.insert(session, copy_of(entity));
                "an insert"
            }
        };
        assert_indexed(&book, &things, &format!("change {change}, {what}"));
    }
}

/// ★ THE RECORD OF A HAND-OVER LEAVES WITH ITS COPY (F8-16a; the step 1 plan's §3.124 item 4; written after a control
/// showed that no gate held it): the book keeps the record of the crossing that landed on a copy until the promote takes
/// it. Where the copy goes before that, or another copy takes its session, or the book is emptied, the record goes too.
///
/// **Example.** A player's record lands on System 7's shard, and the player logs out before the promote comes. Nothing of
/// the hand-over stays there.
#[test]
fn g_gap_record_the_record_of_a_hand_over_leaves_with_its_copy() {
    let (here, other) = (SessionId(5), SessionId(6));
    let came = Handed {
        pose: copy_of(thing(1)).pose,
        spin: DVec3::ZERO,
        to: config().realm,
    };
    let ends: [fn(&mut CopyBook, SessionId); 4] = [
        |book, session| assert!(book.remove(&session).is_some()),
        |book, session| assert!(book.insert(session, copy_of(thing(1))).is_some()),
        |book, _| book.clear(),
        |book, session| assert!(book.take_record(&session).is_some()),
    ];
    for end in ends {
        let mut book = CopyBook::default();
        for session in [here, other] {
            let _ = book.insert(session, copy_of(thing(1)));
            book.keep_record(session, came);
        }
        end(&mut book, here);
        assert_indexed(&book, &[thing(1)], "the end of a copy");
        assert_eq!(book.take_record(&here), None);
    }
    let mut book = CopyBook::default();
    let _ = book.insert(here, copy_of(thing(1)));
    book.keep_record(here, came);
    assert_eq!(book.take_record(&here), Some(came));
}

/// A book of `copies` copies, each of its own thing, under the sessions 1 to `copies`.
fn book_of(copies: u64) -> CopyBook {
    (1..=copies)
        .map(|n| (SessionId(u128::from(n)), copy_of(thing(n))))
        .collect()
}

/// The middle of five readings.
fn middle(mut runs: [f64; 5]) -> f64 {
    runs.sort_by(f64::total_cmp);
    runs[2]
}

/// One run of the search's reading: the mean wall time (µs) of one search by the thing beside `copies` copies, over
/// 10 000 searches for things spread through the book.
// A hand-run measurement of WALL time, which is the thing it measures; the sim's own clock is what this lint protects,
// and no sim logic reads the wall here.
#[allow(clippy::disallowed_methods)]
fn search_us(book: &CopyBook, copies: u64) -> f64 {
    const SEARCHES: u32 = 10_000;
    let start = std::time::Instant::now();
    for k in 0..u64::from(SEARCHES) {
        let entity = thing((k * 7_919) % copies + 1);
        std::hint::black_box(book.copies_of(std::hint::black_box(entity)).next());
    }
    start.elapsed().as_secs_f64() * 1.0e6 / f64::from(SEARCHES)
}

/// ★ GATE 5, G-THING-COST (§3.106 item 4; a reading with a rule; a release build, written before its run): one search by
/// the thing as a step makes it (`copies_of` and its first copy) beside 100, 1 000 and 10 000 copies, each copy of its
/// own thing; five runs of 10 000 searches each, the middle one the reading. RULE: beside 10 000 copies at most 0.5 µs,
/// and at most twice the reading beside 100. PREDICTED: on the scaffold 2 to 30 µs beside 10 000 (it grows with the
/// book), so it FAILS; after the build 0.02 to 0.3 µs at each size, so it PASSES.
/// `cargo test --release -p vd-sim --lib g_thing_cost -- --ignored --nocapture`
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
fn g_thing_cost_a_search_by_the_thing_does_not_grow_with_the_book() {
    let mut readings = Vec::new();
    for copies in [100u64, 1_000, 10_000] {
        let book = book_of(copies);
        let reading = middle(std::array::from_fn(|_| search_us(&book, copies)));
        println!("G-THING-COST: one search beside {copies} copies: {reading:.3} µs");
        readings.push(reading);
    }
    assert!(
        readings[2] <= 0.5,
        "a search beside 10 000 copies takes {:.3} µs, over 0.5 µs",
        readings[2]
    );
    assert!(
        readings[2] <= 2.0 * readings[0],
        "a search beside 10 000 copies takes {:.3} µs, over twice the {:.3} µs beside 100",
        readings[2],
        readings[0]
    );
}

/// One run of the change's reading: the mean wall time (µs) of one insert of a new copy and its remove beside 10 000
/// copies, over 10 000 pairs.
// A hand-run measurement of WALL time (see `search_us`).
#[allow(clippy::disallowed_methods)]
fn change_us() -> f64 {
    const PAIRS: u32 = 10_000;
    let mut book = book_of(10_000);
    let start = std::time::Instant::now();
    for k in 0..u64::from(PAIRS) {
        let session = SessionId(u128::from(20_000 + k));
        std::hint::black_box(book.insert(session, copy_of(thing(20_000 + k))));
        std::hint::black_box(book.remove(&session));
    }
    start.elapsed().as_secs_f64() * 1.0e6 / f64::from(PAIRS)
}

/// ★ GATE 7, G-BOOK-CHANGE-COST (§3.106 item 4; a reading; a release build, written before its run): an insert of a new
/// copy and its remove beside 10 000 copies; five runs of 10 000 pairs, the middle one the reading. PREDICTED: on the
/// scaffold (no index) 0.05 to 0.5 µs a pair; after the build at most three times the scaffold's reading.
/// `cargo test --release -p vd-sim --lib g_book_change_cost -- --ignored --nocapture`
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
fn g_book_change_cost_the_index_costs_one_more_change_of_a_tree() {
    let reading = middle(std::array::from_fn(|_| change_us()));
    println!(
        "G-BOOK-CHANGE-COST: one insert and its remove beside 10 000 copies: {reading:.3} µs a pair"
    );
}
