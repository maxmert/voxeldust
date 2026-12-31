//! ★ THE CELLS UNDER THE REALM'S BODIES ARE READ ONCE, AND NO READ GIVES ANOTHER NUMBER (F8-17a, rule (f); ruling PH83; the step 1
//! plan's §3.127; each gate and its prediction were written before its run).

use super::bodies::needs;
use super::gates::*;
use super::*;
use crate::body_ground::{BodyGround, Ground as Decoded, Levels, Records, Source, word_of};
use crate::ground::{ShardGround, key_of as patch_key, patch_id};
use vd_core::glam::DVec3;
use vd_core::rng::SplitMix64;
use vd_seed::bend::{cell_centre, cell_stencil, face_coords, face_of, unbend};
use vd_seed::ladder::index_of;
use vd_sim::stub::stand::{Ground, Patch};
use vd_terrain::fine::read::{FineBook, FineZ, channels_of};
use vd_terrain::fine::river_list::{LENGTH_UNIT_M, class_of};

/// The row of a tile in which such a creek opens into a wide river.
const MOUTH: i64 = 140;

/// ★ A GROUND THAT NO TWO PLACES SHARE: each point of a level at a height of its own, by the tile's content, which is the record's one
/// byte; and with an odd content a river of 40 m along the tile's second row and its second column, so it cuts the next tile's ground
/// too. ★ With three contents of four also a creek three of the level's cells from the tile's end, which opens into a river that is twenty cells wide in the
/// row [`MOUTH`]: one of its banks lies in the next tile.
fn rough(levels: &Levels, (level, tile): LKey, record: &[u8]) -> Option<Decoded> {
    let content = i64::from(record[0]);
    let (geom, points) = &levels[usize::from(level == FineLevel::L2)];
    let side = geom.side();
    let height = |k: i64| {
        let (x, y) = (k % side, k / side);
        let bits = (x * 40_503 + y * 30_011 + content * 7_919) ^ (x * y);
        2_000 + (bits & 63) as i32
    };
    let heights: Vec<i32> = (0..side * side).map(height).collect();
    let point = |i: i64, j: i64| ListPoint {
        face: tile.face.index(),
        i: tile.tx * side as i32 + i as i32,
        j: tile.ty * side as i32 + j as i32,
        k: 0,
    };
    let link = |[from, to]: [(i64, i64); 2], width_m: f64| ListLink {
        from: point(from.0, from.1),
        to: point(to.0, to.1),
        width: class_of(width_m, LENGTH_UNIT_M),
        depth: class_of(3.0, LENGTH_UNIT_M),
        thalweg_cm: 49_000,
        stage: class_of(1.0, LENGTH_UNIT_M),
        speed: 100,
        d50: 400,
        state: 0,
    };
    let along = (0..side).filter(|_| content % 2 == 1).flat_map(|n| {
        let ends = [[(n, 1), (n + 1, 1)], [(1, n), (1, n + 1)]];
        ends.map(|ends| link(ends, 40.0))
    });
    let (creek, cell_m) = (side - 3, f64::from(1_u32 << level.rung()));
    let opens = (MOUTH - 40..=MOUTH).filter(|_| content % 4 > 0).map(|n| {
        let wide = if n < MOUTH { 0.4 } else { 20.0 };
        link([(creek, n), (creek, n + 1)], wide * cell_m)
    });
    let links: Vec<ListLink> = along.chain(opens).collect();
    let channels = channels_of(points.as_ref(), *geom, tile, &links);
    Some(Decoded {
        heights,
        links,
        channels,
        word: word_of(record),
        ..Decoded::default()
    })
}

/// The realm's store: the content of each tile that it has.
#[derive(Default)]
pub(super) struct Disk(pub(super) BTreeMap<LKey, u8>);

impl Records for Disk {
    fn stands(&mut self, key: LKey) -> Said<()> {
        Said::of(self.0.get(&key).map(|_| ()))
    }

    fn source(&mut self, key: LKey) -> Option<Source> {
        let content = self.0.get(&key)?;
        Some(Source::Here(vec![*content].into()))
    }
}

/// The same, where the disk does not answer about one tile now.
#[derive(Default)]
struct Busy(Disk, Option<LKey>);

impl Records for Busy {
    fn stands(&mut self, key: LKey) -> Said<()> {
        if self.1 == Some(key) {
            return Said::Asked;
        }
        self.0.stands(key)
    }

    fn source(&mut self, key: LKey) -> Option<Source> {
        self.0.source(key)
    }
}

/// The realm's work with nobody who looks, in a realm that steps.
pub(super) const NOBODY_LOOKS: GroundWork<'static> = GroundWork {
    ground: &[],
    plants: &[],
    finest: &|_| None,
    viewed: false,
    anchor: None,
    steps: true,
};

/// The bodies' ground of `world` with such tiles, decoded in the tick that reads them.
pub(super) fn rough_bodies(world: &World) -> Arc<BodyGround> {
    let lattice = world.body.macro_lattice().expect("a lattice");
    let (sea_m, rules) = (world.artifact.sea_m, provider(world, false).rules.clone());
    let bodies = BodyGround::decoding_by(rough, &world.body, &lattice, sea_m, rules, false);
    Arc::new(bodies.expect("the levels nest"))
}

pub(super) fn ground_of_world(world: &World, bodies: &Arc<BodyGround>) -> ShardGround {
    let (artifact, bodies) = (Arc::clone(&world.artifact), Arc::clone(bodies));
    ShardGround::new(world.body, artifact, Some(bodies))
}

/// The direction of the place `(x, y)` metres beside the direction `dir`, on a sphere of `radius_m`.
pub(super) fn beside(dir: DVec3, (x, y): (f64, f64), radius_m: f64) -> DVec3 {
    let (east, north) = dir.any_orthonormal_pair();
    (dir * radius_m + east * x + north * y).normalize()
}

/// The fifteen places under a body that reaches `half_m` along itself and a third of that across.
pub(super) fn floor(dir: DVec3, half_m: f64, radius_m: f64) -> Vec<DVec3> {
    let along = [-1.0, -0.5, 0.0, 0.5, 1.0].into_iter();
    let places = along.flat_map(|a| [-1.0, 0.0, 1.0].map(|b| (b / 3.0 * half_m, a * half_m)));
    let places = places.map(|at| beside(dir, at, radius_m));
    places.collect()
}

/// The patches that the reads of a footprint depend on, cell by cell: the form before rule (t), and the specification of `ShardGround::patches_under`.
fn patches_plainly(world: &World, bodies: &BodyGround, dirs: &[DVec3]) -> Vec<Patch> {
    let n0 = world.body.ladder().cells_per_edge(0);
    let held = bodies.now();
    let books = held.books();
    let edge = vd_terrain::chunk::CHUNK_EDGE as i32;
    let cells = dirs
        .iter()
        .flat_map(|dir| cell_stencil(dir.to_array(), n0).dirs);
    let tiles = cells.flat_map(|d| {
        let face = face_of(d);
        let (t, s) = face_coords(face, d);
        let (i, j) = (index_of(unbend(t), n0), index_of(unbend(s), n0));
        let is_finest = matches!(books[1].z(face, 0, 0, i, j), FineZ::Held(_));
        let read = &books[usize::from(is_finest)..];
        let of = |book: &Arc<FineBook>| -> Vec<LKey> {
            let tiles = book.tiles_of_chunk(face, 0, i.div_euclid(edge), j.div_euclid(edge));
            let tiles = tiles.into_iter().chain(book.rivers_under(face, (i, j), 1));
            tiles.map(|key| (book.level(), key)).collect()
        };
        read.iter().flat_map(of).collect::<Vec<_>>()
    });
    let tiles: BTreeSet<LKey> = tiles.collect();
    let patches = tiles.into_iter().map(|key| Patch {
        id: patch_id(key),
        word: bodies.word(key).unwrap_or(0),
    });
    patches.collect()
}

/// Whether no later tile moves the ground of any cell that the read along `dir` takes, worked out cell by cell and level by level; and whether a 16 m tile that can never be made lies under
/// one of these cells, so that the coarser ground answers it.
fn is_final_plainly(world: &World, bodies: &BodyGround, dir: DVec3) -> (bool, bool) {
    let n0 = world.body.ladder().cells_per_edge(0);
    let held = bodies.now();
    let each = cell_stencil(dir.to_array(), n0).dirs.map(|d| {
        let face = face_of(d);
        let (t, s) = face_coords(face, d);
        let cell = (index_of(unbend(t), n0), index_of(unbend(s), n0));
        let [coarse, finest] = [FineLevel::L1, FineLevel::L2].map(|level| {
            let book = held.book(level);
            let is_never = |tile: &TileKey| held.never().contains(&(level, *tile));
            let tiles = book.tiles_under(face, 0, cell, 1);
            let mut rivers = book.rivers_under(face, cell, 1).into_iter();
            let is_whole = tiles.iter().all(|tile| book.holds(*tile))
                && rivers.all(|tile| book.holds(tile) | is_never(&tile));
            (tiles.iter().any(is_never), is_whole)
        });
        (finest.1 | (finest.0 & (coarse.0 | coarse.1)), finest.0)
    });
    let is_final = each.iter().all(|(is_final, _)| *is_final);
    (is_final, each.iter().any(|(_, is_never)| *is_never))
}

/// ★ G-CELLS-SAME: A KEPT CELL IS THE GROUND'S, WHATEVER HAPPENED SINCE IT WAS READ. Bodies tread at nine places of a small moon: in a
/// tile, by a river, where four tiles of each level meet, at a face's edge, at a corner of the cube, (★ ADDED behind two controls that had no red
/// gate) 24 m before a tile's edge, where the cells begin to read the next tile, and (★ ADDED behind an independent reader's point) at a creek's mouth of each level, where a river's bank
/// lies in the next tile. Their tiles come, are made again
/// with another ground, are taken back, can never be made, and leave. After each event the ground at some places near is read: one read,
/// a walker's floor and a ship's. Each read is the one that a ground with no kept cell gives, to the bit: the height, whether a finer
/// ground is on its way, and whether it is final. With a table of three squares, where nearly every read needs a place, it is so too.
///
/// ★ AND G-CLEAR-SAME (rule (k)): WHERE THE GROUND SAYS THAT IT STANDS UNDER A HEIGHT, IT DOES. After each event it is asked of seven heights, from a
/// metre under the highest ground of a floor to a hundred metres over it, and at two and a half kilometres, which the coarse rows cannot reach: for
/// a walker, for a ship of thirty metres, and for one of four hundred (ADDED behind a control that had no red gate: under the smaller ones the
/// ground beside the first place is the ground of all). Where it says yes, each read of the floor stands under that height, and none waits for
/// a finer ground.
///
/// ★ AND G-FINAL-PATCHES (rule (t)): WHAT A FOOTPRINT'S FINAL GROUND IS MADE OF. After each event: the ground says that all of it is here exactly where each cell of the floor is
/// final; a cell is so where every tile of the finest level that it reads is here, or where one of them can never be made and the same holds of the coarser level; the
/// 128 m tiles are among the patches only where a 16 m one can never be made; and the patches that a ship at rest there knows are the ones of the form before, cell by cell.
///
/// ★ AND G-FINAL-STANDS (rule (w)): A GROUND THAT IS FINAL STANDS, whichever tile comes that was not here; and a ground that waits for nothing stands, whichever tile comes that was on
/// its way. (One that is made again, or leaves, moves it.)
///
/// **Example.** A walker stands two hundred metres from the edge of a tile of the 128 m ground, and nobody solved the 16 m ground yet. The
/// next tile is made again, and it bends the ground under the walker by some centimetres. The walker stands on the new ground at once.
///
/// PREDICTED before its run: PASSES; and with no word of a change it FAILS at the first tile that comes. G-CLEAR-SAME, before its run: PASSES, with
/// over a hundred yeses at a hundred metres and none at the lowest; at two and a half kilometres more (the rows answer too: only at the one of
/// the six places that is not beside a tile's edge). G-FINAL-PATCHES, before its run: PASSES. (★ IT FAILED, in step 338: a cell read a tile that can never be made, and beside it
/// one that was on its way. The coarser ground answered it for good, and the ground's older word was "not final" until the second one came. CORRECTED in the ground.)
#[test]
fn g_cells_same_a_kept_cell_is_the_grounds() {
    let world = small_world(&[]);
    let n0 = world.body.ladder().cells_per_edge(0);
    let (last, fine_m, base_m) = (n0 as i32 - 1, 8_192, 65_536);
    let spots = [
        (Face::PosX, (5 * fine_m + 4_000, 9 * fine_m + 4_096)),
        (Face::PosX, (5 * fine_m + 4_000, 9 * fine_m + 20)),
        (Face::PosX, (6 * fine_m, 10 * fine_m)),
        (Face::PosX, (2 * base_m, 2 * base_m)),
        (Face::NegY, (last, 3 * fine_m)),
        (Face::PosZ, (0, 0)),
        (Face::PosX, (5 * fine_m + 4_000, 10 * fine_m - 24)),
        (
            Face::PosX,
            (6 * fine_m - 48, 9 * fine_m + 16 * MOUTH as i32),
        ),
        (Face::PosX, (2 * base_m - 384, base_m + 128 * MOUTH as i32)),
    ];
    let floor_m = world.body.radius_m() + 505.0;
    let mut rng = SplitMix64::new(0x17a);
    let mut roll = |n: u64| rng.next_u64() % n;
    // The places round each spot: near ones, and some as far as a tile of the 128 m ground reaches.
    let places = spots.map(|(face, cell)| {
        let dir = DVec3::from(cell_centre(face, cell, n0));
        let mut near = |most: u64| (roll(2_000 * most) as f64 / 1_000.0) - most as f64;
        let reaches = [2, 2, 2, 12, 12, 60, 60, 400, 400, 400];
        let round = reaches.map(|most| (near(most), near(most)));
        (dir, round.map(|at| beside(dir, at, floor_m)))
    });
    let bodies = rough_bodies(&world);
    let grounds = [4_096, 3].map(|most| ground_of_world(&world, &bodies).keeping(most));
    let rules = provider(&world, false).rules.clone();
    let tiles = places.map(|(dir, _)| needs(&rules, &bodies, dir * floor_m));
    let mut disk = Busy::default();
    let (mut content, mut reads) = (0_u8, 0_u64);
    let (mut seen, mut under, mut whole) = ([0; 4], [0; 7], [0; 4]);
    let mut stood = [0; 2];
    for step in 0..500 {
        // (Each second step is at one of the creeks' mouths.)
        let spot = [roll(9), 7 + roll(2)][roll(2) as usize] as usize;
        let tile = tiles[spot][roll(tiles[spot].len() as u64) as usize];
        let before = bodies.now();
        let stands = |dir: DVec3| (grounds[0].read(dir, floor_m), grounds[0].final_at(dir));
        let watched = [spot, 7, 8].map(|spot| &places[spot].1[..5]);
        let was = watched.map(|dirs| dirs.iter().map(|dir| stands(*dir)).collect::<Vec<_>>());
        content = content.wrapping_add(1);
        disk.1 = disk.1.filter(|_| roll(6) > 0);
        match roll(24) {
            0 => (0..210).for_each(|_| {
                let _ = bodies.serve(&NOBODY_LOOKS, &mut disk);
            }),
            1..=6 => {
                let record: Arc<[u8]> = vec![content].into();
                disk.0.0.insert(tile, content);
                bodies.made(tile, word_of(&record), &record);
            }
            7 => {
                disk.0.0.remove(&tile);
                bodies.lost(tile);
            }
            8 | 15 | 16 => bodies.refused(tile, true),
            9 => bodies.keeps_these(BTreeSet::from([tile])),
            10 => bodies.keeps_these(BTreeSet::new()),
            11..=14 => disk.1 = Some(tile),
            _ => bodies.tread((places[spot].0 * floor_m).to_array(), 0.0),
        }
        if roll(3) > 0 {
            let _ = bodies.serve(&NOBODY_LOOKS, &mut disk);
        }
        bodies.checks();
        let now = bodies.now();
        let news = now.changed_since(before.count()).expect("so few");
        // (In this story a tile that can never be made is made now and then.)
        let is_new = |key: &LKey| !before.book(key.0).holds(key.1) & !before.never().contains(key);
        let is_new = news.iter().all(is_new);
        let is_awaited = is_new & news.iter().all(|key| before.coming().contains(key));
        let was = watched
            .iter()
            .zip(&was)
            .flat_map(|(dirs, was)| dirs.iter().zip(was));
        for (dir, ((radius, waits), is_final)) in was {
            let holds = [is_new & is_final, is_awaited & !waits];
            if !news.is_empty() & (holds[0] | holds[1]) {
                let stands = grounds[0].radius_m(*dir);
                assert_eq!(stands, *radius, "{step} at {dir}: {holds:?} {news:?}");
                stood[0] += u32::from(holds[0]);
                stood[1] += u32::from(holds[1]);
            }
        }
        for (n, ground) in grounds.iter().enumerate() {
            for dir in places[spot].1 {
                let low_m = [floor_m, f64::INFINITY][usize::from(roll(8) == 0)];
                let (radius, comes, is_final) = ground.plainly(dir, low_m);
                assert_eq!(ground.read(dir, low_m), (radius, comes), "{step} {dir}");
                assert_eq!(ground.radius_m(dir), radius, "{step} {dir}");
                assert_eq!(ground.final_at(dir), is_final, "{step} {dir}");
                let plainly = is_final_plainly(&world, &bodies, dir).0;
                assert_eq!(is_final, plainly, "{step} {dir}");
                seen[0] += u32::from(comes);
                seen[1] += u32::from(is_final);
                reads += 2;
            }
            // (The footprints of one step are read in one of the two tables.)
            let of_step = [0.4, 15.0, 200.0].into_iter().filter(|_| step % 2 == n);
            for half_m in of_step {
                let dirs = floor(places[spot].1[roll(4) as usize], half_m, floor_m);
                let each = dirs.iter().map(|dir| ground.plainly(*dir, floor_m));
                let each: Vec<_> = each.collect();
                let highest = each.iter().filter_map(|(radius, ..)| *radius);
                let highest = highest.fold(f64::NEG_INFINITY, f64::max);
                let comes = each.iter().any(|(_, comes, _)| *comes);
                let (needs, is_here) = ground.final_ground(&dirs);
                let is_final = each.iter().all(|(.., is_final)| *is_final);
                assert_eq!(is_here, is_final, "{step} {half_m}");
                let needs: Vec<LKey> = needs.into_iter().filter_map(patch_key).collect();
                let coarse = needs.iter().any(|key| key.0 == FineLevel::L1);
                let mut nevers = dirs
                    .iter()
                    .map(|dir| is_final_plainly(&world, &bodies, *dir).1);
                let is_never = nevers.any(|is_never| is_never);
                assert_eq!(coarse, is_never, "{step} {half_m}: {needs:?}");
                let plainly = patches_plainly(&world, &bodies, &dirs);
                assert_eq!(ground.patches_under(&dirs), plainly, "{step} {half_m}");
                reads += 15;
                whole[usize::from(is_here) + 2 * usize::from(is_never)] += 1;
                if half_m < 100.0 {
                    let one = ground.highest(&dirs, floor_m);
                    assert_eq!(one, (Some(highest), comes), "{step} {half_m}");
                    reads += 15;
                }
                let heights = [-1.0, 0.3, 2.0, 5.0, 20.0, 100.0, 2_500.0].into_iter();
                for (under, over_m) in under.iter_mut().zip(heights) {
                    let says = ground.is_under(&mut dirs.iter().copied(), highest + over_m);
                    assert!(
                        !says | ((over_m > 0.0) & !comes),
                        "{step} {half_m} {over_m}"
                    );
                    *under += u32::from(says);
                }
            }
        }
        let held = bodies.held().0;
        seen[2] += u32::from(held > 0);
        seen[3] += u32::from(held == 0);
    }
    let computed = grounds.each_ref().map(ShardGround::computed);
    println!(
        "{} changes; {reads} reads; {computed:?} cells computed; waits, final, held, none: {seen:?}; it is under: {under:?}",
        bodies.now().count()
    );
    assert!(
        under[5] > 100,
        "it says so of a height far over it: {under:?}"
    );
    assert!(
        under[6] > under[5] + 5,
        "and the coarse rows say it: {under:?}"
    );
    assert!(bodies.now().count() > 200, "the ground changed often");
    assert!(seen.iter().all(|times| *times > 20), "{seen:?}");
    println!(
        "footprints whose ground is not here, is here, and the same over a tile that can never be made: {whole:?}"
    );
    assert!(whole.iter().all(|times| *times > 5), "{whole:?}");
    println!(
        "grounds that stood while tiles came, as the final one and as one that waits for nothing: {stood:?}"
    );
    assert!(stood.iter().all(|times| *times > 20), "{stood:?}");
    // (Each table served half of the reads, of sixteen cells each. ★ CORRECTED behind the first run: a tile near changes in nearly
    // every step of this story, so a third of the cells is computed again. The first form asked for a quarter at most.)
    assert!(computed[0] * 2 < reads * 8, "most cells were known");
}

/// What there is of a tile in G-CELLS-EDGE.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum There {
    Here,
    /// The disk does not answer about it now.
    Comes,
    /// It must be made.
    Lacks,
    Never,
}

/// The realm's disk there: each tile near has a content of its own, a rough ground with no river.
struct Side(BTreeMap<LKey, There>);

impl Records for Side {
    fn stands(&mut self, key: LKey) -> Said<()> {
        match self.0.get(&key) {
            Some(There::Here) => Said::Here(()),
            Some(There::Comes) => Said::Asked,
            _ => Said::Gone,
        }
    }

    fn source(&mut self, (_, tile): LKey) -> Option<Source> {
        let content = 4 * (1 + (tile.tx + 7 * tile.ty) % 60);
        Some(Source::Here(vec![content as u8].into()))
    }
}

/// ★ G-CELLS-EDGE: WHERE THE CELLS BEGIN TO READ THE NEXT TILE A FLOOR KNOWS IT, TO THE METRE (F8-17a, rules (f) and (t); the step 1 plan's §3.127; written behind an outside reader's changes: the square of
/// cells that a floor asks about was one cell too small, on one side or on the other, and a square over a tile that can never be made was not asked cell by cell, and no gate saw it). Two tiles lie side by
/// side, along each of the two ways of the chart: two of the 16 m level over their 128 m tile, and two of the 128 m level where no finer one can be made. Each of the two is here, or on its way, or must be made, or
/// can never be made. At each metre round the places where the cells begin to read the other tile, before the common edge and behind it, and (★ ADDED behind two controls that had no red gate) two cells of the level from it, from
/// where on a cell waits for the other tile because a river of that one can reach it: one read says that it waits, and that all that its final ground is made of
/// is here, exactly where the walk over its sixteen cells says so; and the coarser tiles are named only where a finer one can never be made.
///
/// **Example.** A walker stands a metre before the line from which the ground reads the next tile, and that tile is on its way. The curve under their feet reads two cells ahead, so their step waits for it.
///
/// PREDICTED before its run: PASSES.
#[test]
fn g_cells_edge_a_floor_knows_the_next_tile_to_the_metre() {
    const ALL: [There; 4] = [There::Here, There::Comes, There::Lacks, There::Never];
    let world = small_world(&[]);
    let n0 = world.body.ladder().cells_per_edge(0);
    let floor_m = world.body.radius_m() + 505.0;
    let mut seen = [0; 4];
    for level in [FineLevel::L2, FineLevel::L1] {
        let (cell_m, tile_m) = (1 << level.rung(), 512 << level.rung());
        let bases = [&ALL[..], &ALL[..1]][usize::from(level == FineLevel::L1)];
        for (way, own, next, base) in (0..2).flat_map(|way| {
            ALL.into_iter().flat_map(move |own| {
                let nexts = ALL.into_iter();
                nexts.flat_map(move |next| bases.iter().map(move |base| (way, own, next, *base)))
            })
        }) {
            // (The common edge lies behind the third tile, so both lie over one tile of the 128 m level.)
            let edge = 3 * tile_m;
            let at = |along: i32| {
                let mut cell = [2 * tile_m + tile_m / 2 + 5; 2];
                cell[way] = along;
                cell
            };
            let tile_at = |level: FineLevel, along: i32| {
                let [x, y] = at(along).map(|cell| cell >> level.rung() >> 9);
                (level, tile(Face::PosX, x, y))
            };
            let mut there = BTreeMap::from([
                (tile_at(level, edge - 1), own),
                (tile_at(level, edge), next),
            ]);
            if level == FineLevel::L2 {
                there.insert(tile_at(FineLevel::L1, edge), base);
            } else {
                there.extend([-1, 0].map(|off| (tile_at(FineLevel::L2, edge + off), There::Never)));
            }
            let bodies = rough_bodies(&world);
            bodies.keeps_these(there.keys().copied().collect());
            let mut disk = Side(there);
            for _ in 0..3 {
                let _ = bodies.serve(&NOBODY_LOOKS, &mut disk);
            }
            let nevers = disk.0.iter().filter(|(_, is)| **is == There::Never);
            nevers.for_each(|(key, _)| bodies.refused(*key, true));
            let ground = ground_of_world(&world, &bodies);
            for off in [40, 32, 24, 8, 0].map(|sixteenths| sixteenths * cell_m / 16) {
                for along in [edge - off, edge + off]
                    .into_iter()
                    .flat_map(|along| along - 4..=along + 4)
                {
                    let [x, y] = at(along);
                    let dir = beside(
                        cell_centre(Face::PosX, (x, y), n0).into(),
                        (0.3, 0.2),
                        floor_m,
                    );
                    let (radius, comes, is_final) = ground.plainly(dir, floor_m);
                    let case =
                        format!("{level:?} {way} {own:?} {next:?} {base:?} {}", along - edge);
                    assert_eq!(ground.read(dir, floor_m), (radius, comes), "{case}");
                    let (is_final_too, is_never) = is_final_plainly(&world, &bodies, dir);
                    assert_eq!(is_final, is_final_too, "{case}");
                    let (needs, is_here) = ground.final_ground(&[dir]);
                    assert_eq!(is_here, is_final, "{case}");
                    let mut coarse = needs.into_iter().filter_map(patch_key);
                    let coarse = coarse.any(|key| key.0 == FineLevel::L1);
                    assert_eq!(coarse, is_never, "{case}");
                    let is = [comes, is_final, is_never, !comes & !is_final];
                    seen.iter_mut()
                        .zip(is)
                        .for_each(|(seen, is)| *seen += u32::from(is));
                }
            }
        }
    }
    println!(
        "places whose floor waits, is final, reads a tile that can never be made, and waits for one that must be made: {seen:?}"
    );
    assert!(seen.iter().all(|times| *times > 500), "{seen:?}");
}

/// ★ G-CELLS-ONCE: WHO STANDS STILL COMPUTES NO CELL, AND WHO WALKS COMPUTES THE NEW ONES ALONE. A walker's step reads its floor at six
/// places within some centimetres. The first step computes at most the thirty-six cells that lie round four middle ones; each
/// further step on the spot computes none; and a walk of a hundred metres in steps of three centimetres computes about seven cells a
/// metre. A tile that comes on the other side of the moon changes nothing of it, and one that comes under the feet makes the cells
/// near it new. And whether the ground there is final is asked once a cell (ADDED behind the list of the table's rules).
///
/// **Example.** A market place with two hundred people who stand and talk: the ground under them costs the planet's tick the curves
/// between known cells.
///
/// ★ ADDED (the reading of a planet's start showed it): while a tile on the other side of the moon is on its way, a walk computes no more cells than before. (On a planet with players some
/// tile is on its way in most ticks, and then each new cell was asked twice: for its height, and whether it waits.)
///
/// PREDICTED before its run: PASSES; with no table each step computes 6 × 15 × 16 = 1 440 cells. The added part: FAILS on the text before, with twice as many cells.
#[test]
fn g_cells_once_a_walkers_step_computes_the_new_cells_alone() {
    let world = small_world(&[]);
    let n0 = world.body.ladder().cells_per_edge(0);
    let floor_m = world.body.radius_m() + 505.0;
    let bodies = rough_bodies(&world);
    let ground = ground_of_world(&world, &bodies);
    let start = DVec3::from(cell_centre(Face::PosX, (45_000, 77_800), n0));
    let mut disk = Disk::default();
    let rules = provider(&world, false).rules.clone();
    let mut lands = |dir: DVec3| {
        let tiles = needs(&rules, &bodies, dir * floor_m);
        disk.0.extend(tiles.into_iter().map(|key| (key, 1)));
        bodies.tread((dir * floor_m).to_array(), 0.0);
        while !bodies.now().coming().is_empty() {
            let _ = bodies.serve(&NOBODY_LOOKS, &mut disk);
        }
    };
    let step = |at_m: f64| -> u64 {
        let before = ground.computed();
        for ahead_m in [0.0, 0.03, 0.03, 0.02, 0.01, 0.03] {
            let at = beside(start, (at_m + ahead_m, 0.0), floor_m);
            let (highest, comes) = ground.highest(&floor(at, 0.25, floor_m), floor_m);
            assert!(highest.is_some() & !comes);
        }
        ground.computed() - before
    };
    lands(start);
    let first = step(0.0);
    assert!((16..=36).contains(&first), "{first}");
    assert_eq!(step(0.0), 0, "on the spot");
    let finals = [(); 2].map(|()| {
        let before = ground.computed();
        assert!(ground.final_at(start), "the 16 m ground is held");
        ground.computed() - before
    });
    assert_eq!(finals, [16, 0], "whether the ground is final");
    let walk: u64 = (1..=3_333).map(|n| step(f64::from(n) * 0.03)).sum();
    assert!(
        (400..=800).contains(&walk),
        "{walk} cells over a hundred metres"
    );
    assert_eq!(step(100.0), 0, "and back on the spot");
    let far_away = needs(&rules, &bodies, -start * floor_m);
    bodies.keep(&far_away[..1], &[]);
    assert_eq!(bodies.now().coming().len(), 1);
    let walk: u64 = (3_334..=6_666).map(|n| step(f64::from(n) * 0.03)).sum();
    assert!(
        (400..=800).contains(&walk),
        "{walk} cells over a hundred metres while a tile far away is on its way"
    );
    bodies.keep(&[], &far_away[..1]);
    assert_eq!(step(100.0), 0, "and back on the spot");
    lands(-start);
    assert_eq!(step(100.0), 0, "a tile that comes far away changes nothing");
    let under = (
        FineLevel::L2,
        tile(Face::PosX, 45_000 / 8_192, 77_800 / 8_192),
    );
    let record: Arc<[u8]> = vec![2].into();
    bodies.made(under, word_of(&record), &record);
    while bodies.word(under) != Some(word_of(&record)) {
        let _ = bodies.serve(&NOBODY_LOOKS, &mut Disk::default());
    }
    assert!(
        step(100.0) >= 16,
        "the ground under the feet is another one"
    );
    assert_eq!(step(100.0), 0, "and then it is known");
}

/// ★ G-CELLS-REACH: A TILE THAT IS MADE AGAIN BENDS THE GROUND BEYOND ITS EDGE, AND THOSE CELLS ARE READ AGAIN (written behind a control that had
/// no red gate: the random story of G-CELLS-SAME reads such a place too seldom). The 16 m ground is not here, so each cell reads the 128 m
/// one: the curve between its samples, which takes two of them on each side. Somebody stands in the next tile, some metres from the edge. The
/// tile is made again, and the next read is the new ground, near the edge and far from it.
///
/// PREDICTED before its run: PASSES: up to 180 m from the edge the ground is another one, and 600 m from it not. Where a cell forgets the tiles
/// within 64 m alone, it FAILS 100 m from the edge.
#[test]
fn g_cells_reach_a_tile_bends_the_ground_beyond_its_edge() {
    let world = small_world(&[]);
    let n0 = world.body.ladder().cells_per_edge(0);
    let floor_m = world.body.radius_m() + 505.0;
    let bodies = rough_bodies(&world);
    let ground = ground_of_world(&world, &bodies);
    let [own, next] = [1, 2].map(|tx| super::gates::base(Face::PosX, tx, 2));
    bodies.keeps_these(BTreeSet::from([own, next]));
    let mut disk = Disk::default();
    let mut lands = |key: LKey, content: u8| {
        let record: Arc<[u8]> = vec![content].into();
        disk.0.insert(key, content);
        bodies.made(key, word_of(&record), &record);
        while bodies.word(key) != Some(word_of(&record)) {
            let _ = bodies.serve(&NOBODY_LOOKS, &mut disk);
        }
    };
    lands(own, 2);
    lands(next, 2);
    let edge = 2 * 65_536;
    let mut content = 2;
    let bends = [10, 60, 100, 180, 600].map(|off_m| {
        let cell = (edge - off_m, edge + 30_000);
        let dir = DVec3::from(cell_centre(Face::PosX, cell, n0));
        let before = ground.radius_m(dir);
        content += 2;
        lands(next, content);
        let after = ground.radius_m(dir);
        assert_eq!(
            after,
            ground.plainly(dir, floor_m).0,
            "{off_m} m from the edge"
        );
        after != before
    });
    assert_eq!(bends, [true, true, true, true, false]);
}

/// ★ A FLAT GROUND WITH A CREEK THAT OPENS INTO A WIDE RIVER (an independent reader's case). The record's bytes: the ground's height, tens of metres; how wide the river
/// is, tens of metres, and from 251 on five kilometres for each one over 250 (nought: no creek either); and how many cells from the tile's end the creek runs along it. It joins the river in the row 200.
fn creek_and_river(levels: &Levels, (level, tile): LKey, record: &[u8]) -> Option<Decoded> {
    let (geom, points) = &levels[usize::from(level == FineLevel::L2)];
    let side = geom.side();
    let river_m = match record[1] {
        tens @ 0..=250 => 10.0 * f64::from(tens),
        fives => 5_000.0 * f64::from(fives - 250),
    };
    let creek_m = if level == FineLevel::L2 { 8.0 } else { 40.0 };
    let point = |j: i64| ListPoint {
        face: tile.face.index(),
        i: tile.tx * side as i32 + side as i32 - i32::from(record[2]),
        j: tile.ty * side as i32 + j as i32,
        k: 0,
    };
    let links = (150..=200).map(|j| ListLink {
        from: point(j),
        to: point(j + 1),
        width: class_of(if j < 200 { creek_m } else { river_m }, LENGTH_UNIT_M),
        depth: class_of(3.0, LENGTH_UNIT_M),
        thalweg_cm: 0,
        stage: class_of(1.0, LENGTH_UNIT_M),
        speed: 100,
        d50: 400,
        state: 0,
    });
    let links: Vec<ListLink> = links.filter(|_| river_m > 0.0).collect();
    let channels = channels_of(points.as_ref(), *geom, tile, &links);
    let bank_m = channels.as_ref();
    let bank_m = bank_m.map_or(0, |channels| channels.far_bank_m(1 << level.rung()));
    Some(Decoded {
        heights: vec![40 * i32::from(record[0]); (side * side) as usize],
        links,
        channels,
        bank_m,
        word: word_of(record),
    })
}

/// The bodies' ground of `world` with such tiles.
pub(super) fn river_bodies(world: &World) -> Arc<BodyGround> {
    let lattice = world.body.macro_lattice().expect("a lattice");
    let (sea_m, rules) = (world.artifact.sea_m, provider(world, false).rules.clone());
    let bodies =
        BodyGround::decoding_by(creek_and_river, &world.body, &lattice, sea_m, rules, false);
    Arc::new(bodies.expect("the levels nest"))
}

/// `record` is the ground of the tile `key` from now on, and it is here.
pub(super) fn lands_a_river(bodies: &BodyGround, key: LKey, record: [u8; 3]) {
    let record: Arc<[u8]> = record.to_vec().into();
    bodies.made(key, word_of(&record), &record);
    while bodies.word(key) != Some(word_of(&record)) {
        let _ = bodies.serve(&NOBODY_LOOKS, &mut Disk::default());
    }
}

/// ★ G-CELLS-RIVER (F8-17a, rule (w); the step 1 plan's §3.127; an independent reader ran the text before red): A KEPT CELL IS THE GROUND'S BESIDE A WIDE RIVER TOO. A creek
/// opens into a river, whose water stands by its lower bank. Where the bank lies in the next tile, the bed of the creek hangs on that tile's ground, up to
/// some kilometres from the common edge. Somebody reads the floors west of the edge; then the next tile comes, two hundred metres lower; and each floor is read again:
/// it is the one that a ground with no kept cell gives. So it is at both levels and for rivers of twenty metres up to two kilometres.
///
/// PREDICTED before its run: PASSES; and with a reach of 512 m for every tile it FAILS from a river of about four hundred metres on. (★ RESTATED behind its first run, in
/// which every floor was right: the fixture asked for a hundred floors that bend over 512 m away, a guess; there are 62. Now the widest river of each level must bend
/// such floors, and the narrowest must not.)
#[test]
fn g_cells_river_a_kept_cell_beside_a_wide_river_is_the_grounds() {
    let world = small_world(&[]);
    let n0 = world.body.ladder().cells_per_edge(0);
    for (level, rivers) in [
        (FineLevel::L1, [4_u8, 20, 40, 77, 200]),
        (FineLevel::L2, [2, 40, 60, 100, 200]),
    ] {
        for river in rivers {
            let bodies = river_bodies(&world);
            let ground = ground_of_world(&world, &bodies);
            let [own, next] = [1, 2].map(|tx| (level, tile(Face::PosX, tx, 2)));
            bodies.keeps_these([own, next].into());
            lands_a_river(&bodies, own, [50, river, 3]);
            let (cell_m, tile_m) = (1 << level.rung(), 512 << level.rung());
            let places = (1..160).map(|n| {
                let cell = (2 * tile_m - 16 * n, 2 * tile_m + 200 * cell_m);
                DVec3::from(cell_centre(Face::PosX, cell, n0))
            });
            let places: Vec<DVec3> = places.collect();
            let reads =
                || -> Vec<Option<f64>> { places.iter().map(|dir| ground.radius_m(*dir)).collect() };
            let before = reads();
            lands_a_river(&bodies, next, [30, 0, 0]);
            let plainly = places
                .iter()
                .map(|dir| ground.plainly(*dir, f64::INFINITY).0);
            let after = reads();
            assert_eq!(after, plainly.collect::<Vec<_>>(), "{level:?} {river}");
            let mut far = before.iter().zip(&after).skip(32);
            let bends = far.any(|(before, after)| before != after);
            assert!(bends | (river < 200), "the fixture: {level:?} {river}");
            assert!(!bends | (river > 4), "the fixture: {level:?} {river}");
        }
    }
}

/// ★ G-CELLS-RIVER 3 (F8-17a, rule (w)): A BANK THAT LIES JUST BEFORE THE EDGE IS THE GROUND OF BOTH TILES (written behind an outside reader's change that no gate saw: a tile that changed was forgotten as far away as a
/// river reads a bank, and not as far as the bank's own ground reaches; and my first two forms of this gate did not see it either). A river of seven hundred and seventy metres, and a creek that opens into it one cell of the
/// 128 m level from the edge, two, and so on up to twelve. The far bank of some of these mouths lies within two hundred metres before the edge. The curve there takes the next tile's samples too. The next tile comes, two hundred
/// metres lower or higher, and the floors on the near side of the mouth are read again, up to three hundred metres farther from the edge than the river is wide: each is the one that a ground with no kept cell gives.
///
/// PREDICTED before its run: PASSES, with some tens of floors that move there. FAILS where the ground is forgotten as far as the river is wide alone.
#[test]
fn g_cells_river_a_bank_before_the_edge_is_the_ground_of_both_tiles() {
    let world = small_world(&[]);
    let n0 = world.body.ladder().cells_per_edge(0);
    let (tile_m, river_m) = (512 * 128, 770);
    // (The channel is as wide as the river at the end of its last piece alone, somewhere in the row 200.)
    let rows = (0..8).map(|k| 2 * tile_m + 200 * 128 + 16 * k);
    let places = rows.flat_map(|y| (0..19).map(move |k| (2 * tile_m - river_m - 16 * k, y)));
    let places: Vec<DVec3> = places
        .map(|cell| DVec3::from(cell_centre(Face::PosX, cell, n0)))
        .collect();
    let mut moved = 0;
    for (creek, content) in (1..=12).flat_map(|creek| [(creek, 30), (creek, 70)]) {
        let bodies = river_bodies(&world);
        let ground = ground_of_world(&world, &bodies);
        let [own, next] = [1, 2].map(|tx| (FineLevel::L1, tile(Face::PosX, tx, 2)));
        bodies.keeps_these([own, next].into());
        lands_a_river(&bodies, own, [50, 77, creek]);
        let reads =
            || -> Vec<Option<f64>> { places.iter().map(|dir| ground.radius_m(*dir)).collect() };
        let before = reads();
        lands_a_river(&bodies, next, [content, 0, 0]);
        let plainly = places
            .iter()
            .map(|dir| ground.plainly(*dir, f64::INFINITY).0);
        let plainly: Vec<Option<f64>> = plainly.collect();
        assert_eq!(reads(), plainly, "[G-CELLS-RIVER 3] {creek} {content}");
        moved += before.iter().zip(&plainly).filter(|(a, b)| a != b).count();
    }
    println!("floors farther from the tile than the river is wide that the tile moves: {moved}");
    assert!(moved > 10, "the fixture: {moved}");
}

/// ★ G-CELLS-RIVER 2 (F8-17a, rule (w)): WHOEVER TREADS WHERE A RIVER READS A FAR BANK HOLDS THE BANK'S GROUND TOO. A walker stands at a creek's mouth, nearly a kilometre
/// from the next tile. The river there is two and a half kilometres wide, so its lower bank can lie in that tile. The walker's first step names their own tile;
/// once it is here the next step names the farther one too. Beside a river of forty metres it does not. ★ And once the walker is gone the tile leaves, and nobody
/// remembers its far bank (ADDED behind a control that had no red gate: with it each cell round every later change would be read again, from kilometres away).
///
/// PREDICTED before its run: PASSES.
#[test]
fn g_cells_river_who_treads_at_a_wide_river_holds_its_bank() {
    let world = small_world(&[]);
    let n0 = world.body.ladder().cells_per_edge(0);
    let (own, next) = (fine(Face::PosX, 1, 2), fine(Face::PosX, 2, 2));
    let tile_m = 512 * 16;
    let mouth = (2 * tile_m - 60 * 16, 2 * tile_m + 200 * 16);
    let at = DVec3::from(cell_centre(Face::PosX, mouth, n0)) * (world.body.radius_m() + 505.0);
    for (river, is_far) in [(250, true), (4, false)] {
        let bodies = river_bodies(&world);
        bodies.tread(at.to_array(), 0.0);
        assert!(bodies.needs(own) & !bodies.needs(next), "the first step");
        lands_a_river(&bodies, own, [50, river, 60]);
        assert!(!bodies.needs(next), "nobody stepped since");
        bodies.tread(at.to_array(), 0.0);
        assert_eq!(bodies.needs(next), is_far, "[G-CELLS-RIVER] {river}");
        bodies.checks();
        assert_eq!(bodies.now().reach_m() > 1_000, is_far, "{river}");
        for _ in 0..80 {
            let _ = bodies.serve(&NOBODY_LOOKS, &mut Disk::default());
        }
        assert!(!bodies.needs(own), "the walker is gone");
        assert_eq!(bodies.now().reach_m(), 512, "{river}");
    }
}

/// ★ G-CELLS-KEPT: WHO STANDS STILL KEEPS THE CELLS, HOWEVER MUCH GROUND OTHERS READ (written behind the list of the table's rules, because
/// no gate held this one). A table has room for thirty-two squares. Somebody stands on a plain, and a pilot flies past, whose floor is new
/// ground in each tick. Once the table is full, nothing is computed for the one who stands, for two hundred ticks.
///
/// PREDICTED before its run: PASSES. Where the table lets its oldest square go, the cells of the one who stands are computed again in about
/// each eighth tick. (★ RESTATED behind its first run: the count began with the empty table. When a table is full for the first time each
/// square in it was read since, so the first ones go, and the cells of the one who stands were computed once more.)
#[test]
fn g_cells_kept_who_stands_still_keeps_the_cells() {
    let world = small_world(&[]);
    let n0 = world.body.ladder().cells_per_edge(0);
    let floor_m = world.body.radius_m() + 505.0;
    let ground = ground_of_world(&world, &rough_bodies(&world)).keeping(32);
    let start = DVec3::from(cell_centre(Face::PosX, (45_000, 77_800), n0));
    let reads = |at_m: f64| -> u64 {
        let before = ground.computed();
        let at = beside(start, (at_m, 0.0), floor_m);
        let (highest, _) = ground.highest(&floor(at, 0.25, floor_m), floor_m);
        assert!(highest.is_some());
        ground.computed() - before
    };
    assert!(reads(0.0) >= 16, "the first floor");
    let passes = |ticks: std::ops::Range<u32>| {
        let ticks = ticks.map(|tick| [reads(f64::from(tick) * 20.0), reads(0.0)]);
        ticks.fold([0; 2], |[a, b], [flies, stands]| [a + flies, b + stands])
    };
    let _ = passes(1..40);
    let [flies, stands] = passes(40..240);
    assert!(flies >= 200 * 16, "the pilot reads new ground: {flies}");
    assert_eq!(stands, 0, "and nobody reads the other's again");
}

/// ★ G-CELLS-MISSED: WHO HEARD NOTHING FOR LONGER THAN THE CHANGES ARE REMEMBERED READS ALL OF IT AGAIN (written behind the list of the table's
/// rules). The ground under somebody is made again, and then a tile on the other side of the moon is made again five hundred and twenty times, before
/// anybody reads a floor. The next floor is the new ground.
///
/// PREDICTED before its run: PASSES. Where a reader takes the changes that are remembered for all that there were, the old ground stays.
#[test]
fn g_cells_missed_who_heard_nothing_for_long_reads_all_again() {
    let world = small_world(&[]);
    let n0 = world.body.ladder().cells_per_edge(0);
    let floor_m = world.body.radius_m() + 505.0;
    let bodies = rough_bodies(&world);
    let ground = ground_of_world(&world, &bodies);
    let start = DVec3::from(cell_centre(Face::PosX, (45_000, 77_800), n0));
    let far = needs(&provider(&world, false).rules, &bodies, -start * floor_m)[0];
    let under = (
        FineLevel::L2,
        tile(Face::PosX, 45_000 / 8_192, 77_800 / 8_192),
    );
    let mut disk = Disk::default();
    let mut lands = |key: LKey, content: u8| {
        for dir in [start, -start] {
            bodies.tread((dir * floor_m).to_array(), 0.0);
        }
        let record: Arc<[u8]> = vec![content].into();
        disk.0.insert(key, content);
        bodies.made(key, word_of(&record), &record);
        while bodies.word(key) != Some(word_of(&record)) {
            let _ = bodies.serve(&NOBODY_LOOKS, &mut disk);
        }
    };
    let dirs = floor(start, 0.25, floor_m);
    lands(under, 2);
    let before = ground.highest(&dirs, floor_m).0;
    lands(under, 4);
    (0..520).for_each(|n| lands(far, 6 + 2 * (n % 2) as u8));
    let each = dirs
        .iter()
        .filter_map(|dir| ground.plainly(*dir, floor_m).0);
    let plainly = each.fold(f64::NEG_INFINITY, f64::max);
    let after = ground.highest(&dirs, floor_m).0;
    assert_eq!(after, Some(plainly));
    assert_ne!(after, before, "the fixture: the ground is another one");
}
