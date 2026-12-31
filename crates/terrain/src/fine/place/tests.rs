//! ★ THE PLACES' GATES (F8-15d): what each eye reads by its own call stands in the lists of its places (G-PLACE-HOLDS),
//! what the realm's shard names stands in what the gateway names (G-PLACE-NESTED), the ground that a client's pieces
//! read stands there too (G-PLACE-READS), a crowd shares its places (G-PLACE-SHARED), and what a shared list costs
//! (G-PLACE-PRICE and the reading G-PLACE-COST).

use super::*;
use crate::artifact::{
    fine_needs, fine_needs_of_head, handover_step_m, pyramid_levels, rung_ask_m, tile_reach_m,
    tile_ring_m, tile_rung, tiles_of_chunk, tiles_within, trees_within_of_head,
};
use crate::chunk::{CHUNK_EDGE, ChunkKey};
use crate::fine::read::FineBook;
use crate::home::{home_moon, home_planet};
use std::collections::{BTreeMap, BTreeSet};

/// The reference view's pixel (`vd_core::geometry::drawable_theta_min_rad`: 2·tan(22.5°) over 720 rows).
const PIXEL: f64 = 0.828_427_124_746_190_1 / 720.0;

/// A head's three words: the drawn ground from 6 km under the radius to 8 km over it, the sea at the radius.
const BAND: (i32, i32, i16) = (-6_000, 8_000, 0);

/// The heights over the radius that the gates stand their eyes at, metres.
const HEIGHTS: [f64; 8] = [0.0, 2.0, 300.0, 5_000.0, 40_000.0, 600_000.0, 4.0e6, 1.0e7];

/// A repeatable draw (the splitmix step), so each run of a gate stands its eyes at the same places.
struct Draw(u64);

impl Draw {
    /// A share in `[0, 1)`.
    fn share(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    /// A length in `[lo, hi)`.
    fn between(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.share()
    }

    /// A direction of a class: 0 anywhere on a face, 1 beside a face's edge, 2 beside a corner of the cube.
    fn direction(&mut self, class: usize) -> [f64; 3] {
        let face = Face::ALL[(self.share() * 6.0) as usize];
        let anywhere = [self.between(-1.0, 1.0), self.between(-1.0, 1.0)];
        let beside = [1.0 - 0.03 * self.share(), 0.02 * self.share() - 1.0];
        let [a, b] = [anywhere, [beside[0], anywhere[1]], [beside[0], beside[1]]][class];
        vd_seed::bend::direction(face, a, b)
    }

    /// A direction whose chord from `eye` is `chord`, to a side drawn at random.
    fn beside(&mut self, eye: [f64; 3], chord: f64) -> [f64; 3] {
        let any = [
            self.between(-1.0, 1.0),
            self.between(-1.0, 1.0),
            self.between(-1.0, 1.0),
        ];
        let along = any[0] * eye[0] + any[1] * eye[1] + any[2] * eye[2];
        let across = vd_seed::bend::normalize([0, 1, 2].map(|k| any[k] - along * eye[k]));
        // The chord `c` stands at the angle whose cosine is `1 − c²/2` and whose sine is `c·√(1 − c²/4)`.
        let (cos, sin) = (
            1.0 - 0.5 * chord * chord,
            chord * (1.0 - 0.25 * chord * chord).sqrt(),
        );
        vd_seed::bend::normalize([0, 1, 2].map(|k| eye[k] * cos + across[k] * sin))
    }
}

/// The two bodies the gates run on, each with its rules under one head.
fn bodies() -> [(&'static str, BodyDefinition, PlaceRules); 2] {
    [
        ("the home planet", home_planet()),
        ("the home moon", home_moon()),
    ]
    .map(|(name, body)| {
        let levels = pyramid_levels(&body.macro_lattice().expect("a lattice"));
        let rules = PlaceRules::of(&body, BAND, levels, PIXEL).expect("the body's places");
        (name, body, rules)
    })
}

/// Every tile that the places name, each at the finest mean level that a place of it reads.
fn held(rules: &PlaceRules, names: &[PlaceName]) -> BTreeMap<(u8, (u8, u32, u32)), u8> {
    let mut out = BTreeMap::new();
    for name in names {
        for tile in rules.tiles(*name) {
            let need = out.entry((name.level, tile)).or_insert(name.need);
            *need = (*need).min(name.need);
        }
    }
    out
}

/// ★ G-PLACE-HOLDS: every tile that an eye reads by its own exact call stands in one of its places, at the same mean
/// level or a finer one — the fine levels', the artifact's own and the standing trees' — on the home planet and the
/// home moon, from the ground to 10 000 km up, anywhere on a face, beside its edges and beside the corners of the cube.
#[test]
fn an_eyes_places_hold_every_tile_that_the_eye_reads() {
    for (body_name, body, rules) in bodies() {
        let lattice = body.macro_lattice().expect("a lattice");
        let levels = pyramid_levels(&lattice);
        let top = body.ladder().rungs - 1;
        let step = handover_step_m(&body, &lattice, levels, tile_rung(&lattice, levels, top));
        let ring_m = tile_ring_m(&lattice, levels, top, PIXEL, step);
        let mut draw = Draw(1);
        let (mut fine_tiles, mut base_tiles, mut trees_tiles) = (0usize, 0usize, 0usize);
        for (n, height) in HEIGHTS.into_iter().cycle().take(48).enumerate() {
            let dir = draw.direction(n % 3);
            let radial_m = body.radius_m() + height;
            let at = format!("{body_name}, eye {n}, {height} m up");
            let places = held(&rules, &rules.fine(dir, radial_m, None));
            for level in FineLevel::ALL {
                for (tile, need) in fine_needs_of_head(level, &body, BAND, dir, radial_m, PIXEL) {
                    let got = places.get(&(level.id(), tile));
                    assert!(
                        got.is_some_and(|k| *k <= need),
                        "{at}: {level:?} {tile:?} at {need}: {got:?}"
                    );
                    fine_tiles += 1;
                }
            }
            let base = rules
                .base(dir, radial_m, None)
                .expect("a place of the rows");
            let rows: BTreeSet<_> = rules.tiles(base).into_iter().collect();
            for tile in tiles_within(&lattice, dir, ring_m) {
                assert!(rows.contains(&tile), "{at}: the rows' {tile:?}");
                base_tiles += 1;
            }
            let trees = rules.trees(dir, radial_m);
            let trees: BTreeSet<_> = trees
                .map(|name| rules.tiles(name))
                .into_iter()
                .flatten()
                .collect();
            for tile in tiles_within_of(&lattice, dir, 1.5 * PLANTS_TREES_REACH_M, 1) {
                if trees_within_of_head(&body, BAND, tile, &[(dir, radial_m)]) {
                    assert!(trees.contains(&tile), "{at}: the trees' {tile:?}");
                    trees_tiles += 1;
                }
            }
        }
        assert!(
            fine_tiles.min(base_tiles).min(trees_tiles) > 100,
            "{fine_tiles} {base_tiles} {trees_tiles}"
        );
    }
}

/// ★ G-PLACE-NESTED: the realm's shard knows the ground under the eye, so its reach is shorter. For a ground anywhere
/// in the band the shard's places stand over the gateway's cells, never past the gateway's reach, each list lies inside
/// the gateway's, and they hold every tile that the shard's own exact call names.
#[test]
fn the_shards_places_lie_inside_the_gateways() {
    for (body_name, body, rules) in bodies() {
        let lattice = body.macro_lattice().expect("a lattice");
        let levels = pyramid_levels(&lattice);
        let top = body.ladder().rungs - 1;
        let step = handover_step_m(&body, &lattice, levels, tile_rung(&lattice, levels, top));
        let banded = body
            .with_fine_band_m(BAND.0, BAND.1, BAND.2)
            .expect("a band");
        let relief_m = banded.ground_range_m().1;
        let law_m = body.fine_law_m(BAND.2);
        let mut draw = Draw(2);
        let mut shorter = 0usize;
        for (n, height) in HEIGHTS.into_iter().cycle().take(48).enumerate() {
            let dir = draw.direction(n % 3);
            let field_m = body.radius_m() + draw.between(-6_000.0, 8_000.0);
            let radial_m = field_m + height;
            let own = (field_m - law_m, field_m + law_m);
            let at = format!("{body_name}, eye {n}, {height} m over its ground");
            let base = |own| rules.base(dir, radial_m, own).expect("a place of the rows");
            let mut theirs = rules.fine(dir, radial_m, None);
            theirs.push(base(None));
            let mut mine = rules.fine(dir, radial_m, Some(own));
            mine.push(base(Some(own)));
            for name in &mine {
                let wide = theirs
                    .iter()
                    .find(|w| (w.level, w.need) == (name.level, name.need));
                let wide = *wide.expect("the gateway's place");
                assert_eq!(
                    PlaceName {
                        reach: wide.reach,
                        ..*name
                    },
                    wide,
                    "{at}"
                );
                assert!(name.reach <= wide.reach, "{at}: {name:?} past {wide:?}");
                shorter += usize::from(name.reach < wide.reach);
                let all: BTreeSet<_> = rules.tiles(wide).into_iter().collect();
                assert!(
                    rules.tiles(*name).iter().all(|tile| all.contains(tile)),
                    "{at}: {name:?}"
                );
            }
            let places = held(&rules, &mine);
            for level in FineLevel::ALL {
                let needs = fine_needs(
                    level, &banded, &lattice, dir, radial_m, own, relief_m, PIXEL,
                );
                // (A mean level that the head's highest ground refuses is no place at the gateway, so none at the
                // shard.)
                let head = rules.fine(dir, radial_m, None);
                let finest = head
                    .iter()
                    .filter(|w| w.level == level.id())
                    .map(|w| w.need)
                    .min();
                for (tile, need) in needs {
                    let need = need.max(finest.unwrap_or(u8::MAX));
                    let got = places.get(&(level.id(), tile));
                    assert!(
                        finest.is_none() || got.is_some_and(|k| *k <= need),
                        "{at}: {level:?} {tile:?} at {need}: {got:?}"
                    );
                }
            }
            let reach_m = tile_reach_m(
                &lattice, levels, top, own.0, relief_m, radial_m, PIXEL, step,
            );
            for tile in tiles_within(&lattice, dir, reach_m) {
                assert!(
                    places.contains_key(&(BASE_LEVEL, tile)),
                    "{at}: the rows' {tile:?}"
                );
            }
        }
        assert!(shorter > 40, "{shorter} of the shard's reaches shorter");
    }
}

/// ★ G-PLACE-READS: what a client's pieces read stands in the places of its eye. For eyes low over the two bodies, a
/// piece of each rung that reads tiles is taken anywhere inside the rung's own ring, half of them in its last
/// hundredth; the tiles that it reads, and those that its parents on the next coarser rung read, stand in the eye's
/// places at the mean level that the rung reads.
#[test]
fn an_eyes_places_hold_every_tile_that_a_clients_pieces_read() {
    for (body_name, body, rules) in bodies() {
        let lattice = body.macro_lattice().expect("a lattice");
        let levels = pyramid_levels(&lattice);
        let relief_m = body
            .with_fine_band_m(BAND.0, BAND.1, BAND.2)
            .expect("a band")
            .ground_range_m()
            .1;
        let books =
            FineLevel::ALL.map(|l| FineBook::new(l, &body, &lattice, BAND.2).expect("a book"));
        let rows_rung = tile_rung(&lattice, levels, body.ladder().rungs - 1);
        let mut draw = Draw(3);
        let mut read = 0usize;
        for (n, height) in [2.0, 200.0, 3_000.0]
            .into_iter()
            .cycle()
            .take(18)
            .enumerate()
        {
            let eye = draw.direction(n % 3);
            let radial_m = body.radius_m() + height;
            let places = held(&rules, &rules.fine(eye, radial_m, None));
            let base = rules
                .base(eye, radial_m, None)
                .expect("a place of the rows");
            let rows: BTreeSet<_> = rules.tiles(base).into_iter().collect();
            for rung in 0..=FineLevel::L1.top_rung() {
                // The client's own ring: the rung's ask edge, no farther than the ground is seen.
                let asked = rung_ask_m(rung, PIXEL, handover_step_m(&body, &lattice, levels, rung));
                let low_m = body.radius_m() + f64::from(BAND.0);
                let seen = crate::artifact::reach_m(low_m, radial_m - low_m, relief_m);
                let ring = if seen < asked { seen } else { asked } / body.radius_m();
                for m in 0..24 {
                    let share = if m % 2 == 0 {
                        draw.share()
                    } else {
                        1.0 - 0.01 * draw.share()
                    };
                    let chord = ring * share;
                    let over = draw.beside(eye, if chord < 1.9 { chord } else { 1.9 });
                    let at = format!(
                        "{body_name}, eye {n}, rung {rung}, {} m off",
                        chord * body.radius_m()
                    );
                    for (rung, face, x, y) in piece_and_parents(&body, rung, over) {
                        for book in &books {
                            let level = book.level();
                            let need = rung.saturating_sub(level.rung());
                            for key in book.tiles_of_chunk(face, rung, x, y) {
                                let tile = (key.face.index(), key.tx as u32, key.ty as u32);
                                let got = places.get(&(level.id(), tile));
                                // (The 128 m level under rung 7 is read where no 16 m tile stands, whole: its own
                                // places.)
                                assert!(
                                    got.is_some_and(|k| *k <= need),
                                    "{at}: rung {rung} reads {level:?} {tile:?} at {need}: {got:?}"
                                );
                                read += 1;
                            }
                        }
                        if rung <= rows_rung {
                            for tile in tiles_of_chunk(
                                &lattice,
                                ChunkKey {
                                    face,
                                    rung,
                                    x,
                                    y,
                                    z: 0,
                                },
                            ) {
                                assert!(
                                    rows.contains(&tile),
                                    "{at}: rung {rung} reads the rows' {tile:?}"
                                );
                                read += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(read > 10_000, "{read}");
    }
}

/// The piece of `rung` over a direction and the pieces of the next coarser rung that it reads as its parents (the
/// client's own rule, `vd_client::chunks::parent_keys`), those inside the face.
fn piece_and_parents(body: &BodyDefinition, rung: u8, over: [f64; 3]) -> Vec<(u8, Face, i32, i32)> {
    let edge = CHUNK_EDGE as i32;
    let face = face_of(over);
    let (t, s) = face_coords(face, over);
    let cells = |rung: u8| body.ladder().cells_per_edge(rung);
    let (x, y) = (
        index_of(unbend(t), cells(rung)).div_euclid(edge),
        index_of(unbend(s), cells(rung)).div_euclid(edge),
    );
    let side = |i: i32| if i.rem_euclid(2) == 0 { -1 } else { 1 };
    let last = (cells(rung + 1) as i32 - 1).div_euclid(edge);
    let (px, py) = (x.div_euclid(2), y.div_euclid(2));
    let mut out = vec![(rung, face, x, y)];
    for (x, y) in [
        (px, py),
        (px + side(x), py),
        (px, py + side(y)),
        (px + side(x), py + side(y)),
    ] {
        if (0..=last).contains(&x) && (0..=last).contains(&y) {
            out.push((rung + 1, face, x, y));
        }
    }
    out
}

/// ★ G-PLACE-SHARED: a crowd shares its places. A thousand players within 100 m of a landing field name a few places
/// among them, not a thousand lists: never more than the cells that a circle 200 m wide can touch, four for each disc.
#[test]
fn a_crowd_round_one_landing_field_shares_its_places() {
    for (body_name, body, rules) in bodies() {
        let mut draw = Draw(4);
        for class in 0..3 {
            let field = draw.direction(class);
            let mut shared: BTreeMap<u128, usize> = BTreeMap::new();
            let mut each = 0usize;
            for _ in 0..1_000 {
                let chord = 100.0 * draw.share() / body.radius_m();
                let dir = draw.beside(field, chord);
                let radial_m = body.radius_m() + 2.0;
                let mut names = rules.fine(dir, radial_m, None);
                names.extend(rules.base(dir, radial_m, None));
                names.extend(rules.trees(dir, radial_m));
                each = names.len();
                for name in names {
                    *shared.entry(name.id()).or_default() += 1;
                }
            }
            println!(
                "{body_name}, class {class}: {} places of {each} discs for 1 000 players",
                shared.len()
            );
            assert_eq!(
                each, 11,
                "the rows, six of the 128 m level, three of the 16 m level, the trees"
            );
            assert!(shared.len() <= 4 * each, "{}", shared.len());
            assert_eq!(shared.values().sum::<usize>(), 1_000 * each);
        }
    }
}

/// ★ G-PLACE-PRICE: a shared list names more tiles than an eye's own: for each eye the tiles of its places against the
/// tiles of its exact call, at each fine level that names more than two hundred, at most a tenth more.
#[test]
fn a_shared_list_is_a_little_longer_than_an_eyes_own() {
    for (body_name, body, rules) in bodies() {
        let mut draw = Draw(5);
        for level in FineLevel::ALL {
            let (mut own, mut shared, mut worst) = (0usize, 0usize, 0.0);
            for (n, height) in HEIGHTS.into_iter().cycle().take(48).enumerate() {
                let dir = draw.direction(n % 3);
                let radial_m = body.radius_m() + height;
                let names = rules.fine(dir, radial_m, None);
                let names: Vec<PlaceName> = names
                    .into_iter()
                    .filter(|w| w.level == level.id())
                    .collect();
                let (o, s) = (
                    fine_needs_of_head(level, &body, BAND, dir, radial_m, PIXEL).len(),
                    held(&rules, &names).len(),
                );
                if o > 200 {
                    let price = s as f64 / o as f64 - 1.0;
                    worst = if price > worst { price } else { worst };
                    own += o;
                    shared += s;
                }
            }
            let mean = shared as f64 / own as f64 - 1.0;
            println!(
                "{body_name} {level:?}: {own} names, {shared} by places: {:.2} % more in the mean, {:.2} % at worst",
                100.0 * mean,
                100.0 * worst
            );
            assert!(worst < 0.10, "{body_name} {level:?}: {worst}");
        }
    }
}

/// ★ THE NAMES THEMSELVES: the least reach is the exact call's; a view too high for a level has no place of it, one
/// higher than the trees' reach no place of trees; a body whose head states no sea has the rows' place alone; a
/// direction with no length, or none that is a number, has none; a name with no face names nothing; two names differ
/// where any word differs.
#[test]
fn a_name_states_what_it_reads_and_nothing_else() {
    let [(_, body, rules), _] = bodies();
    let lattice = body.macro_lattice().expect("a lattice");
    let levels = pyramid_levels(&lattice);
    let dir = [0.6, 0.0, 0.8];
    let r = body.radius_m();
    for height in HEIGHTS {
        assert_eq!(
            rules.least_reach_m(r + height),
            crate::artifact::fine_reach_least_of_head(&body, BAND, r + height, PIXEL),
            "{height}"
        );
    }
    let needs = |height: f64| -> Vec<(u8, u8)> {
        let names = rules.fine(dir, r + height, None);
        names.iter().map(|w| (w.level, w.need)).collect()
    };
    assert_eq!(
        needs(2.0),
        [
            (1, 0),
            (1, 1),
            (1, 2),
            (1, 3),
            (1, 4),
            (1, 5),
            (2, 0),
            (2, 1),
            (2, 2)
        ]
    );
    assert_eq!(needs(600_000.0), [(1, 2), (1, 3), (1, 4), (1, 5)]);
    assert_eq!(needs(1.0e8), []);
    assert_eq!(rules.least_reach_m(r + 1.0e8), None);
    // The trees: under 8 km over the highest ground, and a narrower disc the higher the view.
    let top_m = rules.ground_m.1;
    let trees = |over_m: f64| {
        rules
            .trees(dir, top_m + over_m)
            .map(|w| (w.level, w.need, w.reach))
    };
    let cell_m = rules.cell_m(0);
    assert_eq!(
        trees(-50.0),
        Some((2, TREES_NEED, (8_000.0 / cell_m).ceil() as u16))
    );
    assert!(trees(7_000.0).expect("a narrower disc").2 < trees(0.0).expect("a disc").2);
    assert_eq!(trees(8_000.1), None);
    // A body with no sea: the rows alone. A body too small for a lattice: no places at all.
    let dry = PlaceRules::of(
        &body,
        (BAND.0, BAND.1, crate::artifact::DRY_M),
        levels,
        PIXEL,
    )
    .expect("places");
    assert_eq!(dry.fine(dir, r, None), []);
    assert_eq!(dry.trees(dir, r), None);
    assert_eq!(dry.least_reach_m(r), None);
    assert!(dry.base(dir, r, None).is_some());
    assert_eq!(
        PlaceRules::of(&body.without_macro_lattice(), BAND, levels, PIXEL),
        None
    );
    // No direction, no place.
    for bad in [[0.0; 3], [f64::NAN, 0.0, 1.0], [f64::INFINITY, 0.0, 0.0]] {
        assert_eq!(rules.fine(bad, r, None), []);
        assert_eq!(rules.base(bad, r, None), None);
        assert_eq!(rules.trees(bad, r), None);
    }
    let name = rules.base(dir, r, None).expect("a place of the rows");
    assert_eq!(rules.tiles(PlaceName { face: 6, ..name }), []);
    let near = PlaceName {
        level: 1,
        need: 2,
        scale: 3,
        face: 4,
        i: 5,
        j: 6,
        reach: 7,
    };
    let others = [
        PlaceName { level: 2, ..near },
        PlaceName { need: 3, ..near },
        PlaceName { scale: 4, ..near },
        PlaceName { face: 5, ..near },
        PlaceName { i: 6, ..near },
        PlaceName { j: 7, ..near },
        PlaceName { reach: 8, ..near },
    ];
    assert!(others.iter().all(|other| other.id() != near.id()));
    assert_eq!(
        near.id(),
        (1 << 104) | (2 << 96) | (3 << 88) | (4 << 80) | (7 << 64) | (5 << 32) | 6
    );
}

/// ★ A NAME READS BACK FROM ITS NUMBER, whatever it reads: a view's ground, its trees, the artifact's tiles, and the
/// ground under a body.
#[test]
fn a_name_reads_back_from_its_number() {
    let mut draw = Draw(11);
    let mut read = BTreeSet::new();
    for (_, body, rules) in bodies() {
        for class in 0..3 {
            for height in HEIGHTS {
                let dir = draw.direction(class);
                let radial_m = body.radius_m() + height;
                let mut names = rules.fine(dir, radial_m, None);
                names.extend(rules.base(dir, radial_m, None));
                names.extend(rules.trees(dir, radial_m));
                names.extend(rules.tread(dir, radial_m, 0.0));
                for name in names {
                    assert_eq!(PlaceName::of_id(name.id()), name);
                    read.insert(name.need);
                }
            }
        }
    }
    let whose = [0, 1, 2, 3, 4, 5, TREES_NEED, TREAD_NEED];
    assert_eq!(read, BTreeSet::from(whose));
}

/// ★ WHOSE PLANTS A VIEW TAKES, and which levels a place's readers take: the standing trees' place first and the 16 m
/// tiles that the view reads whole, no other; a place that is read at a level takes that one and each coarser one; the
/// trees' tiles and the ground under a body are read whole.
///
/// **Example.** A walker's client takes the trees of the tiles within 8 km, and the ground cover of the tiles that it
/// draws at one metre a cell. A pilot 600 km up takes no plants.
#[test]
fn a_view_takes_the_plants_of_the_trees_place_and_of_the_tiles_that_it_reads_whole() {
    let [(_, body, rules), _] = bodies();
    let dir = [0.6, 0.0, 0.8];
    let plants = |height: f64| {
        let radial_m = body.radius_m() + height;
        let fine = rules.fine(dir, radial_m, None);
        rules.plants(dir, radial_m, &fine)
    };
    let low = plants(2.0);
    let whose: Vec<(u8, u8)> = low.iter().map(|name| (name.level, name.need)).collect();
    assert_eq!(whose, [(2, TREES_NEED), (2, 0)]);
    assert!(low.iter().all(|name| name.takes_plants()));
    assert_eq!(plants(600_000.0), []);

    let radial_m = body.radius_m() + 2.0;
    let mut names = rules.fine(dir, radial_m, None);
    names.extend(rules.base(dir, radial_m, None));
    names.extend(rules.trees(dir, radial_m));
    names.extend(rules.tread(dir, radial_m, 0.0));
    let takes = names.iter().filter(|name| name.takes_plants());
    let takes: BTreeSet<PlaceName> = takes.copied().collect();
    assert_eq!(takes, low.into_iter().collect());
    let reads = |name: &PlaceName| -> Vec<u8> { (0..6).filter(|k| name.reads(*k)).collect() };
    for name in &names {
        let from = if name.need < TREES_NEED { name.need } else { 0 };
        assert_eq!(reads(name), (from..6).collect::<Vec<u8>>(), "{name:?}");
    }
    assert_eq!(rules.highest_m(), body.radius_m() + f64::from(BAND.1));
}

/// ★ G-TREAD: every tile of the finest level that holds ground within [`TREAD_REACH_M`] of a body, a crate or a station of sixty
/// kilometres, stands in the place under it, on a face, at its edge and at a corner of the cube; a body whose lowest point stands higher than that
/// over the highest ground holds none, and nobody holds any where no fine level applies.
#[test]
fn a_body_treads_on_all_the_ground_that_it_can_reach() {
    let mut draw = Draw(23);
    for (what, body, rules) in bodies() {
        let lattice = body.macro_lattice().expect("a lattice");
        let holder = |level: FineLevel, dir: [f64; 3]| {
            let face = face_of(dir);
            let (t, s) = face_coords(face, dir);
            let node = |t: f64| index_of(unbend(t), lattice.edge) as u32;
            let at = |t: f64| node(t) >> level.tile_nodes_shift();
            (face.index(), at(t), at(s))
        };
        let top_m = rules.ground_m.1;
        let mut longest = 0;
        for class in 0..3 {
            for k in 0..80 {
                let dir = draw.direction(class);
                let own_m = [0.0, 21.0, 2_500.0, 30_000.0][k % 4];
                let reach_m = TREAD_REACH_M + own_m;
                let radial_m = draw.between(body.radius_m(), top_m + reach_m);
                let name = rules.tread(dir, radial_m, own_m).expect("a low body");
                assert_eq!(name.level, FineLevel::L2.id());
                let tiles = rules.tiles(name);
                longest = longest.max(if own_m < 100.0 { tiles.len() } else { 0 });
                for _ in 0..12 {
                    let chord = draw.share() * reach_m / body.radius_m();
                    let near = holder(FineLevel::L2, draw.beside(dir, chord));
                    assert!(
                        tiles.contains(&near),
                        "{what}, class {class}: {near:?} is not in {tiles:?}"
                    );
                }
                let high = rules.tread(dir, top_m + reach_m + 1.0, own_m);
                assert_eq!(high, None, "{what}: a body high over the ground");
            }
        }
        // (Four tiles meet at a corner of a tile.)
        assert!(longest <= 4, "{what}: a body holds {longest} tiles");
        assert_eq!(rules.tread([0.0; 3], top_m, 0.0), None, "no direction");
        let dry = PlaceRules {
            fine: Vec::new(),
            ..rules
        };
        assert_eq!(dry.tread([1.0, 0.0, 0.0], top_m, 0.0), None, "a dry moon");
    }
}

/// ★ G-TREAD-FEW (F8-17a, rule (z)): WHO MOVES OPENS A FEW PLACES A SECOND, HOWEVER FAST IT IS, and a person on foot holds little more than one tile. A
/// body goes along a great circle for ten seconds, says at each twentieth of a second where it is, and counts what it flies in a quarter of a second
/// to its own size, as the realm's step does.
///
/// **Example.** A pilot flies a metre over the plain at 7.9 km/s: the planet's computer opens four to eight places a second for them, and the
/// person beside whom they pass opens one in a minute and a half.
///
/// PREDICTED before its run: PASSES: at most eight a second at each speed; 1.1 to 1.3 tiles in the middle at a walk (2.0 with a reach of two
/// kilometres).
#[test]
fn g_tread_few_who_moves_opens_a_few_places_a_second() {
    let mut draw = Draw(29);
    for (what, body, rules) in bodies() {
        let radial_m = body.radius_m() + 2.0;
        for speed_mps in [1.4, 100.0, 1_000.0, 7_900.0] {
            let (mut opened, mut tiles, ways) = (BTreeSet::new(), 0, 60);
            for way in 0..ways {
                let start = draw.direction(way % 3);
                let ahead = draw.beside(start, 0.5);
                // (The way across the start, one long; ten seconds of it are a hundredth of a turn.)
                let dot: f64 = (0..3).map(|k| start[k] * ahead[k]).sum();
                let across = [0, 1, 2].map(|k| ahead[k] - dot * start[k]);
                let long = across.iter().map(|x| x * x).sum::<f64>().sqrt();
                for tick in 0..200 {
                    let turn = f64::from(tick) / 20.0 * speed_mps / body.radius_m();
                    let at = [0, 1, 2].map(|k| start[k] + across[k] / long * turn);
                    let name = rules.tread(at, radial_m, speed_mps * 0.25);
                    opened.insert((way, name.expect("a low body").id()));
                }
                let name = rules.tread(start, radial_m, 0.0).expect("a low body");
                tiles += rules.tiles(name).len();
            }
            let each_s = opened.len() as f64 / (ways as f64 * 10.0);
            assert!(each_s <= 8.0, "{what}, {speed_mps} m/s: {each_s} a second");
            let held = tiles as f64 / ways as f64;
            assert!((1.0..1.4).contains(&held), "{what}: {held} tiles");
        }
    }
}

/// ★ THE CELL FOLLOWS THE REACH: its half diagonal is at most a 64th of the reach where such a cell exists, and the
/// next larger one's is more; the smallest cell stands for a short reach, one cell a face for a reach past every face.
#[test]
fn a_places_cell_is_a_share_of_its_reach() {
    for (_, _, rules) in bodies() {
        let half = |scale: u8| rules.cell_m(scale) / std::f64::consts::SQRT_2;
        for reach_m in [10_000.0, 20_000.0, 160_000.0, 1.5e6] {
            let scale = rules.scale_of(reach_m);
            assert!(half(scale) <= reach_m / CELL_SHARE, "{reach_m}: {scale}");
            assert!(half(scale + 1) > reach_m / CELL_SHARE, "{reach_m}: {scale}");
        }
        assert_eq!(rules.scale_of(0.0), 0);
        assert_eq!(rules.scale_of(100.0), 0);
        let whole = rules.scale_of(1.0e12);
        assert!((1u32 << whole) >= rules.subs());
        assert!((1u32 << (whole - 1)) < rules.subs());
    }
}

/// ★ G-PLACE-COST (a reading, release): what a view's names cost, what a place's list costs, and what a flight costs a
/// second: 8 km/s along a great circle 100 km up, the names read at each half second, each new list made once.
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
#[allow(
    clippy::disallowed_methods,
    reason = "a reading of the clock, never a law"
)]
fn reading_what_a_place_costs() {
    let [(_, body, rules), _] = bodies();
    let r = body.radius_m();
    let mut draw = Draw(6);
    let eyes: Vec<[f64; 3]> = (0..10_000).map(|n| draw.direction(n % 3)).collect();
    let t = std::time::Instant::now();
    let named: usize = eyes
        .iter()
        .map(|dir| rules.fine(*dir, r + 2.0, None).len())
        .sum();
    println!(
        "reading: a view's fine names {:.2} us ({named})",
        t.elapsed().as_secs_f64() * 1e6 / 10_000.0
    );
    for (what, height) in [("2 m up", 2.0), ("600 km up", 600_000.0)] {
        for name in rules.fine(eyes[0], r + height, None) {
            let t = std::time::Instant::now();
            let tiles = rules.tiles(name).len();
            println!(
                "reading: {what}, level {} need {} reach {} of {:.0} m: {tiles} tiles in {:.0} us",
                name.level,
                name.need,
                name.reach,
                rules.cell_m(name.scale),
                t.elapsed().as_secs_f64() * 1e6
            );
        }
        let t = std::time::Instant::now();
        let own = fine_needs_of_head(FineLevel::L1, &body, BAND, eyes[0], r + height, PIXEL).len();
        println!(
            "reading: {what}, an eye's own call at the 128 m level: {own} tiles in {:.0} us",
            t.elapsed().as_secs_f64() * 1e6
        );
    }
    let mut open: BTreeSet<u128> = BTreeSet::new();
    let (mut lists, mut tiles) = (0usize, 0usize);
    let t = std::time::Instant::now();
    for beat in 0..240 {
        let chord = 8_000.0 * 0.5 * f64::from(beat) / r;
        let (cos, sin) = (
            1.0 - 0.5 * chord * chord,
            chord * (1.0 - 0.25 * chord * chord).sqrt(),
        );
        for name in rules.fine([cos, sin, 0.1], r + 100_000.0, None) {
            if open.insert(name.id()) {
                lists += 1;
                tiles += rules.tiles(name).len();
            }
        }
    }
    println!(
        "reading: a flight of 120 s at 8 km/s: {lists} lists of {tiles} tiles, {:.2} ms a second of flight",
        t.elapsed().as_secs_f64() * 1e3 / 120.0
    );
}
