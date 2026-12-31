//! ★ THE STORY OF THE MARKS AHEAD (F8-17a, ruling PH83; the step 1 plan's §3.127, rule (v); written before its run, behind an outside reader's point: a pilot's ground stood still for good, and the story of the
//! gateways' caches did not show it, because its lists have three near tiles).
//!
//! Up to twelve pilots behind three gateways fly over lists of six to thirty tiles; their lists have tiles in common. Some of the tiles are heavy, and many are made while the pilots wait: they land one by one or
//! several at a time, in front of the reader and behind it. Another one than the tick reads the realm's store, and its answers are up to six ticks late. Now and then all that was read is forgotten before anybody
//! took it. Lanes are slow at times.
//!
//! In the end each pilot has the whole list, soon after the last tile was made.

use super::disk::Disk;
use super::*;
use crate::runtime::BULK_AHEAD_BYTES;
use vd_core::rng::SplitMix64;

/// How many ticks the troubles last, and how many the quiet end does.
const TROUBLES: u64 = 120;
const QUIET: u64 = 240;

/// One pilot: the gateway, and the first tile of the list.
struct Pilot {
    gateway: usize,
    at: u32,
}

/// The tiles that lack at a story's end, each with its pilot; and all that the shard sent.
type End = (Vec<(usize, u32)>, Vec<(NodeId, Told)>);

/// ★ ONE STORY on a shard of the kind `kind`.
fn story(kind: NodeKind, seed: u64) -> End {
    let mut rng = SplitMix64::new(seed ^ 0x3A2C);
    let list = rng.range_u64(6, 31) as u32;
    let line = list * 6;
    let shared = Shared::holding(0..0);
    let mut lands: BTreeMap<u64, Vec<RecordName>> = BTreeMap::new();
    let (is_heavy, stands) = (
        [0.2, 0.5, 0.8][rng.range_u64(0, 3) as usize],
        [0.3, 0.7][rng.range_u64(0, 2) as usize],
    );
    {
        let mut world = shared.world();
        for x in 0..line {
            world.heavy.extend(rng.chance(is_heavy).then_some(x));
            let record = (tile(x), Kind::Ground);
            if rng.chance(stands) {
                world.has.insert(record, 0);
            } else {
                // (Most of them land beside others.)
                let at = rng.range_u64(1, TROUBLES / 3) * [1, 3][rng.range_u64(0, 2) as usize];
                lands.entry(at).or_default().push(record);
            }
        }
        (world.long, world.long_need) = (list, [0, 0, 2][rng.range_u64(0, 3) as usize]);
        world.copies = rng.chance(0.5);
        world.disk = Some(Disk::answering_after(
            (0..97).map(|_| rng.range_u64(1, 7)).collect(),
        ));
    }
    let mut rig = shared.rig(kind);
    let count = rng.range_u64(1, 13) as usize;
    let mut pilots: Vec<Pilot> = (0..count)
        .map(|_| Pilot {
            gateway: rng.range_u64(0, 3) as usize,
            at: rng.range_u64(0, u64::from(line - list)) as u32,
        })
        .collect();
    let mut log = Vec::new();
    let mut held: [BTreeSet<Told>; 3] = std::array::from_fn(|_| BTreeSet::new());
    for t in 1..=TROUBLES + QUIET {
        let is_trouble = t <= TROUBLES;
        rig.set_local_tick(t);
        {
            let mut world = shared.world();
            for record in lands.remove(&t).into_iter().flatten() {
                let made = world.makes(record, 0);
                world.lands.push(made);
            }
            let forgets = is_trouble & rng.chance(0.05);
            world
                .disk
                .iter_mut()
                .filter(|_| forgets)
                .for_each(Disk::forgets);
        }
        let mut words = Vec::new();
        if t % 10 == 1 {
            for pilot in &mut pilots {
                let on = u32::from(is_trouble & rng.chance(0.2)) * rng.range_u64(1, 6) as u32;
                pilot.at = (pilot.at + on).min(line - list);
            }
            for (k, gateway) in pace::GATEWAYS.into_iter().take(3).enumerate() {
                let over: Vec<u32> = pilots
                    .iter()
                    .filter(|p| p.gateway == k)
                    .map(|p| LONG_FROM + p.at)
                    .collect();
                words.extend(says(gateway, (t, 1), &over));
            }
        }
        for gateway in pace::GATEWAYS.into_iter().take(3) {
            let slow = usize::from(is_trouble & rng.chance(0.2)) * (BULK_AHEAD_BYTES - 5_000);
            let _ = rig
                .world
                .resource_mut::<OutboundBox>()
                .2
                .insert(gateway, slow);
        }
        let sent = rig.tick(words);
        for (k, gateway) in pace::GATEWAYS.into_iter().take(3).enumerate() {
            let parts = told(&sent, gateway);
            log.extend(parts.iter().map(|part| (gateway, *part)));
            held[k].extend(parts);
        }
    }
    let need = shared.world().long_need;
    let lacks = pilots.iter().enumerate().flat_map(|(n, pilot)| {
        let held = &held[pilot.gateway];
        let list = pilot.at..pilot.at + list;
        let world = shared.world();
        let whole = |x: &u32| {
            let parts = world
                .parts((tile(*x), Kind::Ground), NONE_HELD, need)
                .into_iter();
            parts
                .map(|(part, level, _)| ground(*x, part, level))
                .all(|part| held.contains(&part))
        };
        let lacks: Vec<u32> = list.filter(|x| !whole(x)).collect();
        lacks.into_iter().map(move |x| (n, x))
    });
    (lacks.collect(), log)
}

/// The stories of these seeds, each one whole at its end; the first of every eight on two shard kinds (HR4).
fn stories(seeds: std::ops::Range<u64>) {
    let mut bad = Vec::new();
    for seed in seeds {
        let (lacks, log) = story(system_kind(), seed);
        if !lacks.is_empty() {
            bad.push((seed, lacks.len(), lacks[0]));
        }
        if seed.is_multiple_of(8) {
            assert_eq!(
                story(planet_kind(), seed),
                (lacks, log),
                "G-IDENTICAL {seed}"
            );
        }
    }
    assert!(
        bad.is_empty(),
        "[G-MARK-STORY] {} stories, each with its seed, how many tiles lack, and the first pilot with a tile: {bad:?}",
        bad.len()
    );
}

/// ★ G-MARK-STORY: NO PILOT'S GROUND STANDS STILL, whatever lands where, and whatever the memory loses.
///
/// PREDICTED before its run: RED on the text before for most of its seeds (the mark asks for what waits before it looks at what landed in front of it). GREEN where the mark looks at all that is due in the reader's own order.
#[test]
fn g_mark_story_no_pilots_ground_stands_still() {
    stories(0..60);
}

/// The same with two thousand stories.
#[test]
#[ignore = "a wide run: run it in a release build after a change of the ground's sender"]
fn g_mark_story_two_thousand_stories() {
    stories(0..2_000);
}
