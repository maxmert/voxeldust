//! ★ THE READING OF THE SHIP'S TICK WITH PILOTS (F8-15d, ruling PH83; the step 1 plan's §3.122; its prediction written
//! before its run): what one tick of a planet's shard costs the delivery of its ground, for players who stand and for
//! pilots who fly, each one over ground of its own; and how many pilots one shard feeds in time.
//!
//! The world is a plain with the places of a planet of the home planet's size, by the numbers of the gateway's own
//! reading: for each kind of place the edge of its cell and how many tiles its list holds. Every record is in the
//! store. The sizes are those of the two real tiles of G-SOLVE-SAME, shared over their levels; no tile has plants.

use super::*;
use crate::stub::fine_ship::emit_fine;
use std::sync::atomic::{AtomicUsize, Ordering};

/// A kind of place: its level, its need, its cell's edge in metres, and how many tiles its list holds.
const KINDS: [(u8, u8, i64, usize); 9] = [
    (1, 0, 2_048, 39),
    (1, 1, 4_096, 130),
    (1, 2, 16_384, 851),
    (1, 3, 16_384, 1_000),
    (1, 4, 16_384, 1_404),
    (1, 5, 32_768, 2_413),
    (2, 0, 256, 39),
    (2, 1, 512, 130),
    (2, 2, 1_024, 475),
];
/// A message of the ground, and the bytes of one tile's finest mean level: each coarser one has a quarter of them.
const PART: usize = 32 * 1024;
const FINEST: [usize; 2] = [435 * 1024, 265 * 1024];
/// What a read takes from the store: a tile whole, and a 128 m tile's far copies.
const WHOLE: [usize; 2] = [580 * 1024, 354 * 1024];
const COPIES: usize = 58 * 1024;
/// Where the plain's middle tile stands, so that no number is below nought.
const MIDDLE: i64 = 1 << 20;
/// A view's direction says a place of the plain, and no number of it may come near two: a first number from two up is
/// the gateway's own statement ([`ArtifactView::nobody`]).
const PER_M: f64 = 1.0e-12;

/// The edge of a tile of the level.
const fn edge_m(level: u8) -> i64 {
    [65_536, 8_192][level as usize - 1]
}

/// The plain, and how often the ship looked into its store and read a record there.
#[derive(Debug, Default)]
struct Plain {
    looks: AtomicUsize,
    read: AtomicUsize,
}

/// The parts that are left of a tile's levels, the next one last: each level is a record of its own, in parts of at
/// most [`PART`] bytes.
#[derive(Debug)]
struct Parts(Vec<Bytes>);

impl Cargo for Parts {
    fn next(&mut self, _: Option<&dyn crate::io::Store>) -> Result<Option<Bytes>, Unread> {
        Ok(self.0.pop())
    }
}

impl FineTiles for Arc<Plain> {
    fn places(&self, view: &ArtifactView) -> ViewPlaces {
        let kinds = KINDS.iter().enumerate();
        let ground = kinds.map(|(kind, (_, need, cell_m, _))| {
            let cell = |x: f64| ((x / PER_M) as i64).div_euclid(*cell_m) + (1 << 30);
            let id = (kind as u128) << 64
                | (cell(view.dir[0]) as u128) << 32
                | cell(view.dir[1]) as u128;
            (PlaceId(id), *need)
        });
        ViewPlaces {
            ground: ground.collect(),
            plants: Vec::new(),
        }
    }
    fn place(&self, id: PlaceId) -> Place {
        let (level, need, cell_m, names) = KINDS[(id.0 >> 64) as usize];
        let middle = |cell: u128| ((cell as u32 as i64) - (1 << 30)) * cell_m + cell_m / 2;
        let (x, y) = (middle(id.0 >> 32), middle(id.0));
        let edge = edge_m(level);
        let reach_m = (names as f64 / std::f64::consts::PI).sqrt() * edge as f64;
        let (tx, ty) = (x.div_euclid(edge), y.div_euclid(edge));
        let span = reach_m as i64 / edge + 1;
        let mut tiles = Vec::new();
        for (i, j) in (-span..=span).flat_map(|i| (-span..=span).map(move |j| (tx + i, ty + j))) {
            let (dx, dy) = (i * edge + edge / 2 - x, j * edge + edge / 2 - y);
            let away2 = (dx * dx + dy * dy) as f64;
            if away2 <= reach_m * reach_m {
                tiles.push((
                    away2 as u64,
                    (level, 0, (i + MIDDLE) as u32, (j + MIDDLE) as u32),
                ));
            }
        }
        tiles.sort_unstable();
        let tiles = tiles.into_iter().map(|(_, tile)| tile).collect();
        Place { id, need, tiles }
    }
    fn window(&self) -> usize {
        4
    }
    fn tick(
        &self,
        _: Option<&mut dyn crate::io::Store>,
        _: &GroundWork<'_>,
    ) -> Vec<(RecordName, Stored)> {
        Vec::new()
    }
    fn stored(&self, _: Option<&dyn crate::io::Store>, _: RecordName) -> Stored {
        self.looks.fetch_add(1, Ordering::Relaxed);
        Stored {
            finest: 0,
            never: false,
        }
    }
    fn read(
        &self,
        _: Option<&dyn crate::io::Store>,
        ((level, ..), _): RecordName,
        held: u8,
        to: u8,
    ) -> Option<(Box<dyn Cargo>, usize)> {
        let at = level as usize - 1;
        let mut parts = Vec::new();
        for mean in to..held.min([6, 3][at]) {
            let mut left = FINEST[at] >> (2 * mean);
            while left > 0 {
                parts.push(crate::io::bytes(vec![1; left.min(PART)]));
                left = left.saturating_sub(PART);
            }
        }
        let bytes = if (level == 1) & (to >= 2) {
            COPIES
        } else {
            WHOLE[at]
        };
        self.read.fetch_add(bytes, Ordering::Relaxed);
        Some((Box::new(Parts(parts)), bytes))
    }
    fn forget(&self, _: &[GroundTile]) {}
    fn far_lakes(&self) -> Option<Arc<[Bytes]>> {
        None
    }
}

/// `cargo test --release -p vd-sim --lib reading_one_tick_of_the_ship -- --ignored --nocapture`
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
#[allow(clippy::disallowed_methods)]
fn reading_one_tick_of_the_ship_with_players_and_pilots() {
    const BEAT: u64 = 10;
    for (stand, fly, dash) in [
        (1_000, 0, 0),
        (0, 10, 0),
        (0, 20, 0),
        (0, 40, 0),
        (0, 80, 0),
        (0, 200, 0),
        (0, 0, 5),
    ] {
        let plain = Arc::new(Plain::default());
        let mut rig = Rig::with_config(solved());
        rig.grant_realm();
        *rig.world.resource_mut::<FineSource>() = FineSource(Some(Box::new(Arc::clone(&plain))));
        let mut ship = Schedule::default();
        ship.add_systems(emit_fine);
        // Each player's place on the plain and its speed: the standing ones 60 m apart, each pilot on a line of its
        // own.
        let who = |k: u64| match k.checked_sub(stand) {
            None => ((k % 32) as f64 * 60.0, (k / 32) as f64 * 60.0, 0.0),
            Some(k) if k < fly => (0.0, (k + 1) as f64 * 8.0e6, 1.0e3),
            Some(k) => (0.0, (k + 1) as f64 * 8.0e6, 8.0e3),
        };
        let players = stand + fly + dash;
        let view = |k: u64, tick: u64, ahead: f64| {
            let (x, y, speed) = who(k);
            let x = x + speed * tick as f64 / 20.0 + ahead;
            ArtifactView {
                dir: [x * PER_M, y * PER_M, 1.0],
                radial_m: 1.0,
            }
        };
        println!("THE SHIP'S TICK, {stand} stand, {fly} at 1 km/s, {dash} at 8 km/s:");
        for beat in 0..if stand > 0 { 60 } else { 400 } {
            let (mut took, mut sent, mut done, mut asked) = (Vec::new(), 0, 0, 0);
            let before = (
                plain.looks.load(Ordering::Relaxed),
                plain.read.load(Ordering::Relaxed),
            );
            for tick in beat * BEAT..(beat + 1) * BEAT {
                rig.set_local_tick(1_000 + tick);
                let stated = ArtifactView::nobody(copy_at((1_000 + tick, 1)));
                let mut wants = rig.world.resource_mut::<ArtifactWants>();
                let gateway = wants.2.entry(GATEWAY).or_default();
                gateway.state(stated);
                for k in (0..players).filter(|k| (k + tick).is_multiple_of(BEAT)) {
                    // (What the player asked for a beat ago is here?)
                    if tick >= BEAT {
                        asked += 1;
                        done +=
                            usize::from(gateway.is_done(&plain.places(&view(k, tick - BEAT, 0.0))));
                    }
                    gateway.state(view(k, tick, 0.0));
                    if who(k).2 > 5.0e3 {
                        gateway.state(view(k, tick, 16.0e3));
                        gateway.state(view(k, tick, 32.0e3));
                    }
                }
                gateway.state(stated);
                let began = std::time::Instant::now();
                ship.run(&mut rig.world);
                took.push(began.elapsed().as_secs_f64() * 1.0e3);
                let mut outbox = rig.world.resource_mut::<OutboundBox>();
                sent += outbox.0.iter().map(|frame| frame.2.len()).sum::<usize>();
                outbox.0.clear();
                outbox.2.clear();
            }
            let most = took.iter().copied().fold(0.0, f64::max);
            let mean = took.iter().sum::<f64>() / took.len() as f64;
            let looks = plain.looks.load(Ordering::Relaxed) - before.0;
            let read = plain.read.load(Ordering::Relaxed) - before.1;
            let open = rig.world.resource::<OpenGround>().open_places();
            if [0, 1, 5, 19, 39, 59, 99, 199, 299, 399].contains(&beat) {
                println!(
                    "  beat {beat}: a tick {mean:.3} ms, the longest {most:.3} ms; {} KiB sent, {} KiB read, {} looks into the store a tick; {done} of {asked} have the ground of a beat ago; {open} places",
                    sent / 10_240,
                    read / 10_240,
                    looks / 10,
                );
            }
        }
    }
}
