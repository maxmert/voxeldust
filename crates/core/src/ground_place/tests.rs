//! The book of the open places and its readers (F8-15d).

use super::*;

/// The tile `n` of a line of tiles.
fn tile(n: u32) -> GroundTile {
    (1, 0, n, 0)
}

/// A place of the tiles `from..to`, read at the mean level `need`.
fn place(id: u128, need: u8, (from, to): (u32, u32)) -> Arc<Place> {
    Arc::new(Place {
        id: PlaceId(id),
        need,
        tiles: (from..to).map(tile).collect(),
    })
}

/// Every place hears the landing.
fn all(_: PlaceId) -> bool {
    true
}

/// Every name that a reader hands on now, as the tiles' numbers.
fn read(follow: &mut Follow, places: &Places) -> Vec<u32> {
    let mut out = Vec::new();
    follow.read(places, usize::MAX, &mut |tile, _| {
        out.push(tile.2);
        Look::Pass
    });
    out
}

/// A reader hands on each name once, the first first; then a landing makes one name due again, behind the reader at
/// once and before it when the reader comes to it; a name that no place holds is no news.
#[test]
fn a_reader_looks_at_a_name_once_and_once_for_each_landing() {
    let mut places = Places::default();
    assert!(places.is_empty());
    places.open(place(7, 2, (0, 5)), TickId(1));
    let mut follow = Follow::new(PlaceId(7));
    assert_eq!(follow.id(), PlaceId(7));
    assert!(follow.due(&places));
    // Two names, then the reader's room ends: it comes back to the third.
    let mut looked = Vec::new();
    let steps = follow.read(&places, usize::MAX, &mut |tile, need| {
        looked.push((tile.2, need));
        if looked.len() == 3 {
            Look::Stop
        } else {
            Look::Pass
        }
    });
    assert_eq!((steps, looked), (3, vec![(0, 2), (1, 2), (2, 2)]));
    // One name behind the reader lands (twice), and one before it.
    assert!(places.land(tile(1), &all));
    assert!(places.land(tile(1), &all));
    assert!(places.land(tile(4), &all));
    assert!(!places.land(tile(9), &all));
    assert_eq!(read(&mut follow, &places), [1, 2, 3, 4]);
    assert!(!follow.due(&places));
    assert_eq!(read(&mut follow, &places), []);
    // A stop at a name that landed again keeps it due.
    assert!(places.land(tile(0), &all));
    assert_eq!(follow.read(&places, 9, &mut |_, _| Look::Stop), 1);
    assert_eq!(read(&mut follow, &places), [0]);
    // A step at a time.
    let mut slow = Follow::new(PlaceId(7));
    assert_eq!(slow.read(&places, 2, &mut |_, _| Look::Pass), 2);
    assert_eq!(read(&mut slow, &places), [2, 3, 4]);
    assert_eq!(slow.read(&places, 0, &mut |_, _| Look::Pass), 0);
}

/// The places share their tiles: a landing is news in each place that names the tile; a place that nobody used for the
/// keep closes, and only the tiles that no other open place names are let go; a reader of a closed place has nothing
/// due.
#[test]
fn a_tile_is_let_go_with_the_last_place_that_names_it() {
    let mut places = Places::default();
    places.open(place(1, 0, (0, 4)), TickId(10));
    places.open(place(2, 3, (2, 6)), TickId(10));
    assert_eq!((places.len(), places.is_empty()), (2, false));
    assert_eq!(
        places.iter().map(|p| p.id).collect::<Vec<_>>(),
        [PlaceId(1), PlaceId(2)]
    );
    assert_eq!(places.get(PlaceId(2)).map(|p| p.need), Some(3));
    assert_eq!(places.get(PlaceId(3)), None);
    assert_eq!(
        places.naming(tile(3)).collect::<Vec<_>>(),
        [(PlaceId(1), 3), (PlaceId(2), 1)]
    );
    let mut readers = [Follow::new(PlaceId(1)), Follow::new(PlaceId(2))];
    assert_eq!(read(&mut readers[0], &places), [0, 1, 2, 3]);
    assert_eq!(read(&mut readers[1], &places), [2, 3, 4, 5]);
    assert!(places.land(tile(3), &all));
    assert_eq!(
        readers.each_mut().map(|r| read(r, &places)),
        [vec![3], vec![3]]
    );
    // Used to the end of the keep: open. One tick more: closed, with the tiles that it named alone.
    assert!(places.touch(PlaceId(2), TickId(25)));
    assert!(!places.touch(PlaceId(9), TickId(25)));
    assert_eq!(places.sweep(TickId(30), 20, (1, &mut 9)), []);
    assert_eq!(
        places.sweep(TickId(31), 20, (1, &mut 9)),
        [tile(0), tile(1)]
    );
    assert_eq!(places.len(), 1);
    assert!(places.land(tile(3), &all));
    assert!(!places.land(tile(1), &all));
    assert!(!readers[0].due(&places));
    assert!(readers[1].due(&places));
    // The last one: every tile that is left. (A clock that runs behind the last use closes nothing.)
    assert_eq!(places.sweep(TickId(3), 20, (1, &mut 9)), []);
    assert_eq!(
        places.sweep(TickId(99), 20, (1, &mut 9)),
        [2, 3, 4, 5].map(tile)
    );
    assert!(places.is_empty() & places.ranks.is_empty());
    assert_eq!(places.close(PlaceId(2)), []);
}

/// A landing that a place does not hear of is no news to its readers, though it names the tile.
#[test]
fn a_landing_is_news_where_the_place_hears_of_it() {
    let mut places = Places::default();
    places.open(place(1, 0, (0, 4)), TickId(1));
    places.open(place(2, 0, (2, 6)), TickId(1));
    let mut readers = [Follow::new(PlaceId(1)), Follow::new(PlaceId(2))];
    let _ = readers.each_mut().map(|r| read(r, &places));
    assert!(places.land(tile(3), &|id| id == PlaceId(2)));
    assert!(!places.land(tile(1), &|id| id == PlaceId(2)));
    assert_eq!(
        readers.each_mut().map(|r| read(r, &places)),
        [vec![], vec![3]]
    );
}

/// A place opened again keeps what it is while it is open; a place that closed and opened again is new, and a reader of
/// the first one reads it from its first name.
#[test]
fn a_place_opened_twice_is_one_place_until_it_closes() {
    let mut places = Places::default();
    places.open(place(1, 0, (0, 3)), TickId(1));
    let mut follow = Follow::new(PlaceId(1));
    assert_eq!(read(&mut follow, &places), [0, 1, 2]);
    assert!(places.land(tile(2), &all));
    places.open(place(1, 0, (0, 3)), TickId(50));
    assert_eq!(read(&mut follow, &places), [2]);
    assert_eq!(places.sweep(TickId(51), 20, (1, &mut 9)), []);
    // A reader of a place that is not open starts at its first name when it opens.
    let mut early = Follow::new(PlaceId(2));
    assert_eq!(read(&mut early, &places), []);
    places.open(place(2, 0, (5, 7)), TickId(51));
    assert_eq!(read(&mut early, &places), [5, 6]);
    // The first place closes with its three tiles and opens again with two; its reader heard more news before than the
    // new opening ever told.
    assert_eq!(places.close(PlaceId(1)), [0, 1, 2].map(tile));
    assert_eq!(read(&mut follow, &places), []);
    places.open(place(1, 0, (0, 2)), TickId(60));
    assert_eq!(read(&mut follow, &places), [0, 1]);
}

/// ★ THE NEWS IS BOUNDED: a tile that lands again and again fills the news of its place; the news starts over, a reader
/// that kept up reads on, and one that slept through reads the whole place again — so nothing that landed is ever
/// missed.
#[test]
fn the_news_starts_over_and_a_reader_that_slept_reads_the_place_again() {
    let mut places = Places::default();
    places.open(place(1, 0, (0, 2)), TickId(1));
    let (mut awake, mut asleep) = (Follow::new(PlaceId(1)), Follow::new(PlaceId(1)));
    assert_eq!(read(&mut awake, &places), [0, 1]);
    assert_eq!(read(&mut asleep, &places), [0, 1]);
    let full = NEWS_PER_TILE * 2 + NEWS_ROOM;
    for _ in 0..=full {
        places.land(tile(1), &all);
        assert_eq!(read(&mut awake, &places), [1]);
        assert!(places.open[&PlaceId(1)].news.len() <= full);
    }
    assert_eq!(read(&mut asleep, &places), [0, 1]);
    assert_eq!(read(&mut asleep, &places), []);
}

/// ★ NOTHING IS MISSED, WHATEVER THE ORDER: two readers that stop at random and tiles that land at random, against a
/// clock: when a reader has nothing due, it looked at each name after the name's last landing.
#[test]
fn a_reader_with_nothing_due_saw_every_name_after_its_last_landing() {
    let mut places = Places::default();
    const TILES: u32 = 40;
    places.open(place(1, 0, (0, TILES)), TickId(1));
    let mut readers = [Follow::new(PlaceId(1)), Follow::new(PlaceId(1))];
    let mut landed = [0usize; TILES as usize];
    let mut looked = [[0usize; TILES as usize]; 2];
    let mut draw = 1u64;
    let mut quiet = 0;
    for clock in 1..20_000usize {
        // (A multiplicative draw: the same run every time.)
        draw = draw
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let word = (draw >> 33) as usize;
        if word.is_multiple_of(3) {
            let rank = word / 3 % TILES as usize;
            landed[rank] = clock;
            places.land(tile(rank as u32), &all);
            continue;
        }
        let who = word % 2;
        let mut room = word / 7 % 9;
        readers[who].read(&places, usize::MAX, &mut |tile, _| {
            if room == 0 {
                return Look::Stop;
            }
            room -= 1;
            looked[who][tile.2 as usize] = clock;
            Look::Pass
        });
        if !readers[who].due(&places) {
            quiet += 1;
            for rank in 0..TILES as usize {
                assert!(
                    looked[who][rank] > landed[rank],
                    "clock {clock}, reader {who}, rank {rank}"
                );
            }
        }
    }
    assert!(quiet > 100, "{quiet}");
}

/// ★ A NAME THAT STAYS DUE is looked at again at the reader's next turn, in its order with the ones that landed; and the reader goes on behind it (F8-17a; the step 1 plan's §3.127, rule (v)).
#[test]
fn a_name_that_stays_due_comes_again_in_its_order() {
    let mut places = Places::default();
    places.open(place(1, 0, (0, 6)), TickId(1));
    let mut mark = Follow::new(PlaceId(1));
    // Every name in `stays` stays due; the mark looks at so many names in a turn.
    let look = |mark: &mut Follow, places: &Places, stays: &[u32], steps: usize| {
        let mut out = Vec::new();
        let looked = mark.read(places, steps, &mut |tile, _| {
            out.push(tile.2);
            if stays.contains(&tile.2) {
                Look::Stays
            } else {
                Look::Pass
            }
        });
        assert_eq!(looked, out.len());
        out
    };
    assert_eq!(look(&mut mark, &places, &[1, 2, 3], 4), [0, 1, 2, 3]);
    assert!(places.land(tile(0), &all));
    assert!(places.land(tile(2), &all));
    assert_eq!(look(&mut mark, &places, &[3, 4], 9), [0, 1, 2, 3, 4, 5]);
    assert_eq!(look(&mut mark, &places, &[3, 4], 1), [3]);
    assert_eq!(look(&mut mark, &places, &[], 9), [3, 4]);
    assert!(!mark.due(&places));
}

/// ★ A MARK GOES WITH ITS READER: it stands at least where the reader stands, it forgets what the reader handed on, and the first name that is due for it is the one at which the reader stopped. Whatever lands, stays due
/// or closes, at random, and whichever of the two reads more often.
///
/// PREDICTED before its run: PASSES. FAILS where the mark can stand behind the reader, where it keeps what the reader handed on, and where it forgets what only it heard of. (NOT PREDICTED: its first run was RED. The mark
/// kept what the reader had handed on behind a name that landed: one look more for each of them.)
#[test]
fn a_mark_that_goes_with_its_reader_comes_to_all_that_the_reader_comes_to() {
    const TILES: u32 = 30;
    let mut rng = crate::rng::SplitMix64::new(0x3A2C);
    let mut places = Places::default();
    let (mut reader, mut mark) = (Follow::new(PlaceId(1)), Follow::new(PlaceId(1)));
    let (mut stopped, mut waited) = (0, 0);
    for _ in 0..200 {
        // (The place opens anew, and both of them read it from its first name.)
        places.open(place(1, 0, (0, TILES)), TickId(1));
        // What the reader did not hand on yet.
        let mut owed: BTreeSet<u32> = (0..TILES).collect();
        for _ in 0..60 {
            for _ in 0..rng.range_u64(0, 3) {
                let rank = rng.range_u64(0, u64::from(TILES)) as u32;
                assert!(places.land(tile(rank), &all));
                owed.insert(rank);
            }
            if rng.chance(0.6) {
                let mut room = rng.range_u64(0, 6);
                reader.read(&places, usize::MAX, &mut |tile, _| {
                    if room == 0 {
                        return Look::Stop;
                    }
                    room -= 1;
                    owed.remove(&tile.2);
                    Look::Pass
                });
            }
            if rng.chance(0.6) {
                mark.goes_with(&mut reader, &places);
                assert!(mark.next >= reader.next);
                let mut seen = Vec::new();
                let steps = rng.range_u64(1, 9) as usize;
                mark.clone().read(&places, usize::MAX, &mut |tile, _| {
                    seen.push(tile.2);
                    Look::Pass
                });
                let due: Vec<u32> = owed.iter().copied().collect();
                assert_eq!(seen, due, "all that the reader comes to, in its order");
                stopped += usize::from(!due.is_empty());
                // (Whatever it looks at stays due until the reader handed it on.)
                waited += mark.read(&places, steps, &mut |_, _| Look::Stays);
            }
        }
        places.close(PlaceId(1));
    }
    assert!((stopped > 1_000) & (waited > 1_000), "{stopped}, {waited}");
}

/// ★ THE OLD PLACES CLOSE SOME AT A TIME: each place is looked at once in so many calls, a call closes no more once its
/// names are used up, and what it left is closed at a later one. A place that is used meanwhile stays.
///
/// **Example.** Seven players leave their seven far valleys at one time. Each tick two of the valleys are looked at;
/// the second call has names for one of them alone, so the other one closes when the look comes round again.
#[test]
fn the_old_places_close_by_shares_as_far_as_the_names_last() {
    let mut places = Places::default();
    for id in 0..7 {
        let from = 10 * id as u32;
        places.open(place(id, 0, (from, from + 3)), TickId(1));
    }
    let open = |places: &Places| places.iter().map(|p| p.id.0).collect::<Vec<_>>();
    // Nobody is old yet, and the look goes round.
    for _ in 0..4 {
        assert_eq!(places.sweep(TickId(21), 20, (4, &mut 9)), []);
    }
    assert!(places.touch(PlaceId(5), TickId(20)));
    let mut names = 9;
    let gone = places.sweep(TickId(22), 20, (4, &mut names));
    assert_eq!(gone, [10, 11, 12, 20, 21, 22].map(tile));
    assert_eq!((names, open(&places)), (3, vec![0, 3, 4, 5, 6]));
    let mut names = 1;
    assert_eq!(
        places.sweep(TickId(23), 20, (4, &mut names)),
        [30, 31, 32].map(tile)
    );
    assert_eq!((names, open(&places)), (0, vec![0, 4, 5, 6]));
    // (Four are open, so a share is one: the look goes on after the fifth, and round.)
    let left = [24, 25, 26, 27, 40].map(|at| {
        places.sweep(TickId(at), 20, (4, &mut 9));
        open(&places)
    });
    let shown = [&left[0][..], &left[1], &left[2], &left[3], &left[4]];
    assert_eq!(shown, [&[0, 4, 5, 6][..], &[0, 4, 5], &[4, 5], &[5], &[5]]);
    assert_eq!(places.ranks.len(), 3);
}
