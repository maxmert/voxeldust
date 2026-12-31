//! ★ THE TURNS OF THE STANDS (F8-17a, ruling PH83; the step 1 plan's §3.127, rule (v); written before their run). An independent reader found the fault that they are for: where the
//! reads are the limit, the first pilots of a gateway got all of their ground, and the last ones nothing.

use super::disk::Disk;
use super::*;
use crate::runtime::BULK_AHEAD_BYTES;

/// What a heavy tile takes from the store, about.
const HEAVY: usize = HEAVY_PARTS as usize * LARGE;

/// `stands` views far apart from each other, each one over `tiles` heavy tiles of its own that it reads at the mean level `need`. At 2, as from high up, each tile is read whole,
/// and four small parts of it go.
fn far_apart(stands: u32, tiles: u32, need: u8) -> Shared {
    let shared = Shared::holding(0..stands * tiles);
    {
        let mut world = shared.world();
        world.heavy.extend(0..stands * tiles);
        (world.long, world.long_need) = (tiles, need);
    }
    shared
}

/// These views behind some gateways, so many behind each one.
fn behind(gateways: &[u32], tiles: u32) -> Vec<(NodeId, Vec<u32>)> {
    let mut first = 0;
    let views = gateways.iter().map(|count| {
        let mine = first..first + count;
        first += count;
        mine.map(|k| LONG_FROM + k * tiles).collect()
    });
    pace::GATEWAYS.into_iter().zip(views).collect()
}

/// Counts for each view the tiles of which the last part came in a tick: its level is `need`.
fn counts(got: &mut [usize], out: &Sent, tiles: u32, need: u8) {
    let last = if need == 0 { HEAVY_PARTS - 1 } else { 0 };
    for (_, (_, x, part, level)) in told_to_each(out) {
        got[(x / tiles) as usize] += usize::from((level == need) & (part == last));
    }
}

/// ★ G-STANDS-TURN 1: WHERE THE READS ARE THE LIMIT EACH PILOT GETS AS MUCH AS THE OTHERS, on two shard kinds (HR4). Some pilots fly high, each one over two hundred tiles of its own:
/// four, eight or sixteen behind one gateway; and fifteen behind one and one behind another. A turn of a stand reads two of these tiles. So at each moment nobody has over two tiles more than
/// somebody else; and the realm reads as much as it may.
///
/// **Example.** Sixteen pilots come into view of the home planet's northern range at one moment. The hills come to all of them side by side, and in four seconds each of them has the whole range.
///
/// PREDICTED before its run: PASSES. The text before was RED: with sixteen pilots the first ones had all of theirs while the last ones had nothing (the reader's run). And FAILS where a turn has
/// no bound for what it reads: one pilot takes a whole tick's reads, thirty-nine tiles.
#[test]
fn g_stands_turn_each_pilot_gets_as_much_where_the_reads_are_the_limit() {
    const TILES: u32 = 200;
    for kind in [system_kind(), planet_kind()] {
        for gateways in [vec![4], vec![8], vec![16], vec![15, 1]] {
            let stands: u32 = gateways.iter().sum();
            let shared = far_apart(stands, TILES, 2);
            let mut rig = shared.rig(kind);
            let mut got = vec![0; stands as usize];
            let over = behind(&gateways, TILES);
            run_by(&mut rig, (1, 30), &over, &mut |t, out| {
                counts(&mut got, &out, TILES, 2);
                let (least, most) = (got.iter().min(), got.iter().max());
                let apart = most.expect("a view") - least.expect("a view");
                assert!(apart <= 2, "[G-STANDS-TURN 1] {gateways:?}, {t}: {got:?}");
                let read = shared.take_log().reads.len();
                let is_all = got.iter().sum::<usize>() == (stands * TILES) as usize;
                let is_much = (read + 1) * HEAVY > GROUND_READ_PER_TICK;
                assert!(is_all | is_much, "[G-STANDS-TURN 1] {t}: {read} tiles read");
            });
        }
    }
}

/// ★ G-STANDS-TURN 2: WHAT IS ASKED FOR AHEAD IS TAKEN, HOWEVER MANY WAIT. A thousand views land at one moment, each one over three heavy tiles of its own that no disk read yet. At no
/// tick more was asked for and not taken yet than the provider holds; and all of them get their ground, as fast as the realm reads or the disk answers.
///
/// **Example.** A thousand players log in right behind the start of the home planet's computer. The disk reads their ground in the order in which they get it, and nothing twice.
///
/// PREDICTED before its run: PASSES. FAILS where each stand asks for what it stops at (the text before: 650 MB at one moment, and 256 MiB is all that counts as read), and where the marks
/// ahead ask for two turns of each one (the second one comes a round later).
#[test]
fn g_stands_turn_what_is_asked_for_ahead_is_taken() {
    const STANDS: u32 = 1_000;
    const TILES: u32 = 3;
    const ROOM: usize = 128 << 20;
    for (late, most) in [(vec![2, 1, 3], 90), (vec![5, 8], 150)] {
        let shared = far_apart(STANDS, TILES, 2);
        {
            let mut world = shared.world();
            (world.disk, world.room) = (Some(Disk::answering_after(late.clone())), ROOM);
        }
        let mut rig = shared.rig(system_kind());
        let (mut got, mut taken) = (vec![0; STANDS as usize], BTreeSet::new());
        let mut done = Vec::new();
        run_by(
            &mut rig,
            (1, most),
            &behind(&[250; 4], TILES),
            &mut |t, out| {
                counts(&mut got, &out, TILES, 2);
                let reads = shared.take_log().reads.into_iter();
                taken.extend(reads.map(|(record, ..)| record));
                let world = shared.world();
                let disk = world.disk.as_ref().expect("a disk");
                let waits = disk.read_whole().filter(|record| !taken.contains(record));
                let waits = waits.count() * HEAVY;
                assert!(
                    waits <= ROOM + HEAVY,
                    "[G-STANDS-TURN 2] {late:?}, {t}: {waits}"
                );
                done.extend(
                    got.iter()
                        .all(|tiles| *tiles == TILES as usize)
                        .then_some(t),
                );
            },
        );
        assert!(
            !done.is_empty(),
            "[G-STANDS-TURN 2] {late:?}: all of them after {most} ticks"
        );
    }
}

/// ★ G-STANDS-TURN 3: A GATEWAY AT THE END OF A SLOW LINE HOLDS UP NOBODY ELSE. Two hundred pilots wait behind a gateway whose lane takes one part a tick, and two pilots of another gateway stand
/// behind them in the line, over ground that no disk read yet. The two have their ground as soon as if they were alone.
///
/// PREDICTED before its run: PASSES. FAILS where the marks ahead of the two hundred may ask for all that the provider holds.
#[test]
fn g_stands_turn_a_slow_line_holds_up_nobody_else() {
    const TILES: u32 = 3;
    let when = |slow: u32| {
        let shared = far_apart(slow + 2, TILES, 0);
        shared.world().disk = Some(Disk::answering_after(vec![1]));
        let mut rig = shared.rig(system_kind());
        let over = behind(&[slow, 2], TILES);
        let mut got = vec![0; slow as usize + 2];
        let done = (1..60).find(|t| {
            rig.set_local_tick(*t);
            let lanes = &mut rig.world.resource_mut::<OutboundBox>().2;
            lanes.insert(GATEWAY, BULK_AHEAD_BYTES - 1);
            let speaks = over.iter().filter(|_| t % 10 == 1);
            let words = speaks.flat_map(|(gateway, over)| says(*gateway, (*t, 1), over));
            let out = rig.tick(words.collect());
            counts(&mut got, &out, TILES, 0);
            got[slow as usize..] == [TILES as usize; 2]
        });
        done.expect("the two have their ground")
    };
    let (alone, beside) = (when(0), when(200));
    assert!(
        beside <= alone + 1,
        "[G-STANDS-TURN 3] {alone} and {beside} ticks"
    );
}

/// ★ G-MARK-ONCE: THE MARK AHEAD OF A STAND LOOKS AT EACH NAME ONCE, HOWEVER LONG THE STAND WAITS. A pilot has the ground of a long list: a thousand small tiles. The next view has two new heavy tiles
/// before them, and the disk takes six ticks to read them. In all the ticks in which the pilot waits the mark looks at each name of the list once, and at the two that did not go yet once a tick.
///
/// **Example.** Forty pilots fly at 1 km/s over the home planet. At each tick some of them wait for a tile, and behind it their lists name the hundreds of tiles that they hold. To look at those again and
/// again took two thirds of the planet's whole tick (RUN: 5.7 ms, and 1.9 without most of it).
///
/// PREDICTED before its run: PASSES. FAILS where the mark begins at the stand's stop at each tick (256 names a tick).
#[test]
fn g_mark_once_the_mark_looks_at_each_name_once() {
    const TILES: u32 = 1_000;
    let shared = Shared::holding(0..TILES + 2);
    {
        let mut world = shared.world();
        world.long = TILES;
        world.heavy.extend([0, 1]);
        world.disk = Some(Disk::answering_after(vec![1]));
    }
    let mut rig = shared.rig(system_kind());
    run(&mut rig, (1, 20), &[LONG_FROM + 2], &mut |_, _| {});
    // (Its next view: the disk is slower from now on.)
    shared
        .world()
        .disk
        .as_mut()
        .expect("a disk")
        .answers_after(vec![6]);
    MARKED.take();
    let mut got = BTreeSet::new();
    let mut ticks = 0;
    run(&mut rig, (21, 20), &[LONG_FROM], &mut |_, out| {
        got.extend(told(&out, GATEWAY));
        let whole = got.len() == 2 * (5 + HEAVY_PARTS as usize);
        ticks += usize::from(!whole);
    });
    assert!((6..15).contains(&ticks), "the two come after {ticks} ticks");
    let marked = MARKED.take();
    let most = TILES as usize + 2 * (ticks + 1) + 2;
    assert!(
        marked <= most,
        "[G-MARK-ONCE] {marked} names in {ticks} ticks"
    );
}

/// ★ G-MARK-TWO-NEEDS: A TILE OF WHICH THE COARSE LEVELS ARE ON THEIR WAY FOR ONE VIEW COMES WHOLE FOR ANOTHER ONE. The realm has the coarse levels of each tile apart from the whole tile. A gateway's
/// line takes one small part a tick, and the coarse levels of tile 8 are on their way for the view over tile 5. In that moment a second view comes, which reads the tiles 8, 9 and 10 whole. Then the line is free.
/// The second view has its three tiles when the disk has read them: two ticks after it came.
///
/// **Example.** A pilot high over the home belt gets the far hills. A friend of theirs lands on one of these hills in the moment in which it is on its way, and gets the ground under their feet.
///
/// PREDICTED before its run: RED on the text before: the mark ahead takes a tile that is on its way for one that went, so nobody ever asks for its fine levels, and the second view waits for as
/// long as it stands there (seen in the reading of a login of 80 and 120 pilots). GREEN where a name leaves the mark's list only when it went, or where the realm has none of it; and where the fine levels are
/// asked for only when the coarse ones went, the three tiles come a tick later: RED.
#[test]
fn g_mark_two_needs_a_tile_that_is_on_its_way_coarse_comes_whole_for_another_view() {
    let shared = Shared::holding(0..30);
    {
        let mut world = shared.world();
        world.disk = Some(Disk::answering_after(vec![2]));
        (world.copies, world.long) = (true, 3);
    }
    let mut rig = shared.rig(system_kind());
    let mut got = BTreeSet::new();
    let mut tick = |t: u64, over: &[u32], room: usize| {
        rig.set_local_tick(t);
        let lanes = &mut rig.world.resource_mut::<OutboundBox>().2;
        lanes.insert(GATEWAY, BULK_AHEAD_BYTES - room);
        got.extend(told(&rig.tick(says(GATEWAY, (t, 1), over)), GATEWAY));
        got.clone()
    };
    let one_part = crate::runtime::BULK_FRAME_FLOOR_BYTES;
    let begins = (1..100).find(|t| tick(*t, &[5], one_part).contains(&ground(8, 0, 5)));
    let comes = begins.expect("the coarse levels of tile 8 begin") + 1;
    let both = [5, LONG_FROM + 8];
    let now = tick(comes, &both, one_part);
    assert!(!now.contains(&ground(8, 0, 2)), "they are on their way");
    let mine = [8, 9, 10].map(|x| levels(x, 5, 0)).concat();
    let has_all = |got: &BTreeSet<Told>| mine.iter().all(|part| got.contains(part));
    let done = (comes + 1..comes + 20).find(|t| has_all(&tick(*t, &both, BULK_AHEAD_BYTES)));
    assert_eq!(done, Some(comes + 2), "[G-MARK-TWO-NEEDS]");
}

/// ★ G-MARK-ANEW: WHAT THE GATEWAY CAN HAVE LET GO COMES AGAIN, THOUGH THE MARK AHEAD PASSED IT. A pilot flies from tile 5 to tile 8. The far ground of the two views is nearly the same, and the
/// gateway has the first one's. The disk needs forty-three ticks for the ground under the pilot, and the gateway keeps a ground for thirty-three. So when the reader of the second view comes to the far
/// ground, the gateway can have let five of its tiles go. They come one tick later, when the disk has read them.
///
/// **Example.** A pilot flies on over the home belt while the planet's disk is busy for some seconds. The hills behind them come again, and no hole stays in the picture.
///
/// PREDICTED before its run: RED on the text before (never: the mark passed the five tiles while the gateway surely had them, and nobody asks for them again). GREEN where the mark begins a list anew when its
/// reader begins it.
#[test]
fn g_mark_anew_what_the_gateway_can_have_let_go_comes_again() {
    const KEPT: u64 = 33;
    const LATE: u64 = KEPT + 10;
    const MOVES: u64 = 21;
    let shared = Shared::holding(0..30);
    shared.world().disk = Some(Disk::answering_after(vec![1]));
    let disk = |change: &dyn Fn(&mut Disk)| {
        change(shared.world().disk.as_mut().expect("a disk"));
    };
    let mut rig = shared.rig(system_kind());
    let mut tick = |t: u64, over: u32| {
        rig.set_local_tick(t);
        let (at, kept, copy) = (TickId(t), KEPT, 1);
        let stated = CopyStatement { at, kept, copy };
        told(&rig.tick(says_as(GATEWAY, stated, &[over])), GATEWAY)
    };
    let far = [4, 5, 6, 10, 11].map(|x| levels(x, 5, 2)).concat();
    let has_far = |got: &BTreeSet<Told>| far.iter().all(|part| got.contains(part));
    let first: BTreeSet<Told> = (1..MOVES).flat_map(|t| tick(t, 5)).collect();
    assert!(has_far(&first), "the first view has them");
    disk(&|disk| {
        disk.forgets();
        disk.answers_after(vec![LATE]);
    });
    let mut got: BTreeSet<Told> = (MOVES..MOVES + LATE).flat_map(|t| tick(t, 8)).collect();
    assert!(got.is_empty(), "the disk is busy");
    disk(&|disk| disk.answers_after(vec![1]));
    let done = (MOVES + LATE..MOVES + LATE + 30).find(|t| {
        got.extend(tick(*t, 8));
        has_far(&got)
    });
    assert_eq!(done, Some(MOVES + LATE + 1), "[G-MARK-ANEW]");
}

/// `views` views behind one gateway, each one over `tiles` heavy tiles of its own. Of each view's tiles the realm lacks the first `lacking` ones and makes them later. Another one than the tick reads its
/// store where `late` says so, and answers after so many ticks.
fn made_late(views: u32, (tiles, lacking): (u32, u32), late: Option<u64>) -> Shared {
    let shared = far_apart(views, tiles, 0);
    {
        let mut world = shared.world();
        let lack = (0..views).flat_map(|k| k * tiles..k * tiles + lacking);
        lack.for_each(|x| {
            world.has.remove(&(tile(x), Kind::Ground));
        });
        world.disk = late.map(|late| Disk::answering_after(vec![late]));
        world.window = 8;
    }
    shared
}

/// The tick in which the last part of the last tile of these views came, where `hands` tells how many tiles the realm makes in each tick.
fn all_there(
    (shared, kind): (&Shared, NodeKind),
    (views, tiles): (u32, u32),
    hands: &dyn Fn(u64) -> usize,
    most: u64,
) -> Option<u64> {
    let mut rig = shared.rig(kind);
    let over: Vec<u32> = (0..views).map(|k| LONG_FROM + k * tiles).collect();
    let (mut got, mut done) = (vec![0; views as usize], None);
    shared.world().hands = hands(1);
    run(&mut rig, (1, most), &over, &mut |t, out| {
        counts(&mut got, &out, tiles, 0);
        let is_all = got.iter().all(|got| *got == tiles as usize);
        done = done.or_else(|| is_all.then_some(t));
        shared.world().hands = hands(t + 1);
    });
    done
}

/// ★ G-MARK-FIRST 1: WHAT A STAND STOPS AT IS ASKED FOR BEFORE WHAT WAITS BEHIND IT. A pilot's view reads twelve heavy tiles, of which the first two are made now: they land in whatever two ticks. The pilot's
/// pace takes the first one in three ticks, so the second one has to be read from the disk, while the tiles behind it are read already and wait. All twelve come, two ticks later at most than from a store that the
/// tick reads itself; the first pairs of ticks on two shard kinds (HR4).
///
/// **Example.** A pilot comes over a valley of the home belt that nobody visited. The two nearest tiles are made in the same second, and the hills behind them stand on the disk long since. The valley comes, and then the hills.
///
/// PREDICTED before its run: RED on the text before (an outside reader's run; for every pair at most one tick apart, and I had written "for every pair"): the mark ahead asks again for the tiles that wait before it looks at the one that landed in front of them, these use up
/// what the stand may ask for, and so nobody ever asks for the tile at which the stand stops. The pilot's ground stands still for good. GREEN where the mark looks at all that is due in the reader's own order.
/// (★ RESTATED after the cure's first run: I had written one tick. What was made is at hand in the tick of its making alone, and so nobody asks the disk for it in that tick. Where the pilot's pace comes to it one tick
/// later, it is asked for then: eleven of the pairs took two ticks.)
#[test]
fn g_mark_first_what_a_stand_stops_at_is_asked_for_first() {
    const TILES: u32 = 12;
    let mut bad = Vec::new();
    for first in 3..14 {
        for apart in 0..4 {
            let lands = [first, first + apart];
            let hands = |t: u64| lands.iter().filter(|at| **at == t).count();
            let when = |late: Option<u64>, kind: NodeKind| {
                let shared = made_late(1, (TILES, 2), late);
                all_there((&shared, kind), (1, TILES), &hands, 60)
            };
            let plain = when(None, system_kind()).expect("the tick reads the store");
            let late = when(Some(1), system_kind());
            if !late.is_some_and(|at| at <= plain + 2) {
                bad.push((lands, plain, late));
            }
            if first < 5 {
                assert_eq!(when(Some(1), planet_kind()), late, "G-IDENTICAL {lands:?}");
            }
        }
    }
    assert!(bad.is_empty(), "[G-MARK-FIRST 1] {bad:?}");
}

/// ★ G-MARK-FIRST 2: AND SO IT IS IN A CROWD. Forty views and a hundred behind one gateway, each one over six heavy tiles of its own, of which the first one is made now: the realm makes one a tick. All of them get
/// their ground, as fast as the gateway's lane takes it.
///
/// PREDICTED before its run: RED on the text before (all hundred views lack some tiles for good, the reader's run), GREEN with the cure.
#[test]
fn g_mark_first_and_so_it_is_in_a_crowd() {
    const TILES: u32 = 6;
    for views in [40, 100] {
        let shared = made_late(views, (TILES, 1), Some(1));
        let whole = ((views * TILES) as usize * HEAVY).div_ceil(BULK_AHEAD_BYTES) as u64;
        let most = whole.max(u64::from(views)) + 40;
        let done = all_there((&shared, system_kind()), (views, TILES), &|_| 1, most);
        assert!(
            done.is_some(),
            "[G-MARK-FIRST 2] {views} views in {most} ticks"
        );
    }
}

/// ★ G-WAIT-SHOWN: WHERE A PLAYER'S GROUND STANDS STILL THE OPERATOR SEES IT (F8-17a, rule (v); an outside reader found that no number said so). Four views, each one over three heavy tiles of its own. The realm's disk gives them,
/// and the longest wait is a tick or two. Then a fifth view comes, and the disk gives nothing any more: the number grows by one in each tick, also when a sixth view comes behind it (★ ADDED behind a control that had no red gate: it
/// showed the last one's wait). When the disk works again it falls, and it is nought when all have their ground. ★ And who gets one part a tick at the end of a slow line does not wait: the number stays at one (ADDED behind another one).
///
/// **Example.** The home planet's disk hangs. The planet's computer says once a second that a pilot has waited for 1 180 ticks.
///
/// PREDICTED before its run: PASSES. (★ FAILED AS WRITTEN: I had counted fifty-one ticks for an answer after fifty, and the disk stayed slow for the next tiles.)
#[test]
fn g_wait_shown_an_operator_sees_that_a_pilots_ground_stands_still() {
    const TILES: u32 = 3;
    let shared = far_apart(7, TILES, 0);
    let disk = |late: u64| {
        let answers = Disk::answering_after(vec![late]);
        shared
            .world()
            .disk
            .get_or_insert(answers)
            .answers_after(vec![late]);
    };
    disk(1);
    let mut rig = shared.rig(system_kind());
    let mut waits = |clock: (u64, u64), views: u32, room: usize| -> Vec<u64> {
        let over: Vec<u32> = (0..views).map(|k| LONG_FROM + k * TILES).collect();
        let mut waits = Vec::new();
        for t in clock.0..clock.0 + clock.1 {
            rig.set_local_tick(t);
            let lanes = &mut rig.world.resource_mut::<OutboundBox>().2;
            lanes.insert(GATEWAY, BULK_AHEAD_BYTES - room);
            rig.tick(if t % 10 == 1 {
                says(GATEWAY, (t, 1), &over)
            } else {
                Vec::new()
            });
            waits.push(rig.world.resource::<StubStats>().fine_longest_wait);
        }
        waits
    };
    let first = waits((1, 20), 4, BULK_AHEAD_BYTES);
    assert!(
        first.iter().all(|ticks| *ticks <= 2),
        "[G-WAIT-SHOWN] {first:?}"
    );
    assert_eq!(first.last(), Some(&0), "all of them have their ground");
    disk(50);
    let mut stands_still = waits((21, 20), 5, BULK_AHEAD_BYTES);
    stands_still.extend(waits((41, 20), 6, BULK_AHEAD_BYTES));
    assert_eq!(
        stands_still,
        (1..=40).collect::<Vec<u64>>(),
        "[G-WAIT-SHOWN]"
    );
    disk(1);
    let comes = waits((61, 60), 6, BULK_AHEAD_BYTES);
    assert_eq!(comes.iter().max(), Some(&50), "[G-WAIT-SHOWN] {comes:?}");
    assert_eq!(comes.last(), Some(&0), "[G-WAIT-SHOWN] {comes:?}");
    let slowly = waits((121, 30), 7, 1);
    assert_eq!(slowly[5..], [1; 25], "[G-WAIT-SHOWN] {slowly:?}");
}

/// ★ G-MARK-ALONG: THE MARK AHEAD NEVER STANDS BEHIND ITS READER. A pilot flies on over a list of three thousand tiles. The next view names them again, and two new ones behind them. The reader passes the ones that the
/// gateway holds at a glance and stops at the first new one in the same tick, and so that one is asked for in the same tick: both come one tick later, when the disk has read them.
///
/// **Example.** A walker on the home belt takes a step. The next view names two thousand tiles that the gateway holds, and the hill that comes into sight behind them all.
///
/// PREDICTED before its run: PASSES. FAILS where the mark goes over the whole list by itself, 256 names a tick: the two come twelve ticks later.
#[test]
fn g_mark_along_the_mark_never_stands_behind_its_reader() {
    const TILES: u32 = 3_000;
    let shared = Shared::holding(0..TILES + 2);
    {
        let mut world = shared.world();
        world.long = TILES;
        world.disk = Some(Disk::answering_after(vec![1]));
    }
    let mut rig = shared.rig(system_kind());
    let mut got = BTreeSet::new();
    run(&mut rig, (1, 40), &[LONG_FROM], &mut |_, out| {
        got.extend(told(&out, GATEWAY));
    });
    assert_eq!(
        got.len(),
        6 * TILES as usize,
        "the first view has its ground"
    );
    let new = [TILES, TILES + 1].map(|x| levels(x, 5, 0)).concat();
    let mut done = None;
    run(&mut rig, (41, 20), &[LONG_FROM + 2], &mut |t, out| {
        got.extend(told(&out, GATEWAY));
        let has_all = new.iter().all(|part| got.contains(part));
        done = done.or_else(|| has_all.then_some(t));
    });
    assert_eq!(done, Some(42), "[G-MARK-ALONG]");
}

/// ★ G-STANDS-TURN 4: THE MARKS AHEAD HAVE STEPS OF THEIR OWN. Sixteen views come at one moment, each one over a list of four thousand tiles of its own that no disk read yet. The readers' steps
/// of that tick end after some of the lists. What goes out next is asked for in the same tick all the same.
///
/// PREDICTED before its run: PASSES. FAILS where the marks have what the readers leave.
#[test]
fn g_stands_turn_the_marks_ahead_have_steps_of_their_own() {
    const VIEWS: u32 = 16;
    const TILES: u32 = 4_000;
    let shared = Shared::holding(0..VIEWS * TILES);
    {
        let mut world = shared.world();
        world.long = TILES;
        world.disk = Some(Disk::answering_after(vec![1]));
    }
    let mut rig = shared.rig(system_kind());
    let over: Vec<u32> = (0..VIEWS).map(|k| LONG_FROM + k * TILES).collect();
    rig.tick(says(GATEWAY, (1, 1), &over));
    let log = shared.take_log();
    let lists = log.lists.len();
    assert!(
        lists < VIEWS as usize,
        "the readers' steps end: {lists} lists"
    );
    assert!(
        log.named_ahead > 0,
        "[G-STANDS-TURN 4] nothing is asked for"
    );
}
