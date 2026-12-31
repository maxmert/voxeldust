//! ★ THE PLACE (F8-15d, 2026-12-22; ruling PH83: robust and scalable): THE GROUND THAT A VIEW READS, NAMED BY WHERE THE
//! VIEW STANDS AND NOT BY WHO LOOKS.
//!
//! WHY. The gateway and the planet's shard named the tiles of each view by the view's own eye (`fine_needs_of_head`),
//! so each player round one spaceport cost a list of some thousand tiles, again at each beat, while all of them read
//! the same ground. RUN (release, a planet of the home planet's size, a view 2 m up): 2 180 tiles of the 128 m level
//! and 454 of the 16 m level, 1.1 ms a player a beat, so a thousand players cost the gateway 1.1 s in one tick of 50
//! ms.
//!
//! WHAT A PLACE IS. One DISC of the ground: a cell of the planet's cube that the view's direction falls in, and a reach
//! round that cell. Every view over the cell reads the same list. A view reads one disc for each mean level of each
//! fine level, one for the artifact's own tiles, and one for the standing trees.
//!
//! - THE CELL IS A SHARE OF THE REACH: the largest one whose half diagonal is at most a 64th of the reach
//!   ([`CELL_SHARE`]). So a far ring's cell changes every 16 to 32 km of a flight and a near one's every 256 m, and a
//!   place's list is a few hundredths longer than an eye's own.
//! - THE LIST HOLDS EVERY EYE'S OWN: it names the tiles within the reach, rounded up to a whole cell, and one more half
//!   diagonal of the cell's middle. The angle from the middle to a tile is at most the angle from the eye to the tile
//!   and the angle from the middle to the eye; and the chord of a sum of two angles is at most the sum of their chords.
//! - BOTH ENDS NAME ONE CELL. [`PlaceRules`] chooses the cell by what the artifact's HEAD states, which the gateway and
//!   the planet's shard both hold. The shard also knows the true ground under the eye, so its reach is the shorter one;
//!   it is counted in the same cell and never passes the head's. So the shard's list lies inside the gateway's, and the
//!   gateway keeps every tile that the shard sends.
//!
//! **Example.** A thousand pilots stand round the spaceport's landing field. The near ground is one place of 256 m or a
//! few of them, the far hills one place of 32 km. The planet's shard names each list once, and the gateway reads each
//! list once for the thousand.

use super::level::FineLevel;
use crate::artifact::{
    LEAST_ROUND_OFF, MeanAsk, PLANTS_TREES_REACH_M, TILE_EDGE, mean_asks, reaches_of,
    tile_reach_asked_m, tile_ring_of, tiles_within_of,
};
use crate::body::BodyDefinition;
use crate::macro_lattice::MacroLattice;
use vd_seed::bend::{Face, direction, face_coords, face_of, unbend};
use vd_seed::ladder::{corner_param, index_of};

/// The level byte of a place of the artifact's own tiles (the fine levels state [`FineLevel::id`], from one up).
pub const BASE_LEVEL: u8 = 0;

/// The need byte of the standing trees' place: the 16 m tiles within [`PLANTS_TREES_REACH_M`] of a view, whatever mean
/// level the view reads them at. No fine level has so many mean levels.
pub const TREES_NEED: u8 = 0xF0;

/// The smallest cells along one macro node: a node is about 8 km on every body, so the smallest cell is about 128 m.
const SUB_NODES: u32 = 64;

/// A cell's half diagonal is at most this share of its place's reach (a 64th): the price of a shared list is about
/// twice that in reach, four times that in tiles.
const CELL_SHARE: f64 = 64.0;

/// The need byte of the ground under a body ([`PlaceRules::tread`]).
pub const TREAD_NEED: u8 = 0xF1;

/// ★ HOW FAR ROUND A BODY THE REALM HOLDS ITS GROUND, metres, beside the body's own size (F8-17a, rule (z); the step 1 plan's §3.127; it was two
/// kilometres). A floor reads the ground under the body alone, and each read says where it reads. So these metres are for the ticks that a tile
/// takes to come from the realm's own store, two or three. Who flies says how far it comes meanwhile (`vd_sim::stub::stand::tread_path`).
pub const TREAD_REACH_M: f64 = 250.0;

/// ★ A PLACE'S NAME: whose tiles (the level), at which mean level they are read (the need), and the disc: the cell
/// `(i, j)` of `face`, `2^scale` of the smallest cells a side, and the reach round it in whole cells.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PlaceName {
    pub level: u8,
    pub need: u8,
    pub scale: u8,
    pub face: u8,
    pub i: u32,
    pub j: u32,
    pub reach: u16,
}

impl PlaceName {
    /// The finest mean level that a view reads the place's tiles at: the standing trees' tiles and the ground under a
    /// body are read whole.
    #[must_use]
    pub const fn read_at(self) -> u8 {
        if self.need < TREES_NEED { self.need } else { 0 }
    }

    /// Whether the place's readers take mean level `level` of its tiles: the one that they read at, and each coarser
    /// one, which comes before it.
    #[must_use]
    pub const fn reads(self, level: u8) -> bool {
        self.read_at() <= level
    }

    /// ★ WHETHER THE PLACE'S READERS TAKE THE PLANTS OF ITS TILES (rulings B386 to B393): the standing trees' place,
    /// and the 16 m tiles that a view reads whole.
    #[must_use]
    pub const fn takes_plants(self) -> bool {
        (self.level == FineLevel::L2.id()) & ((self.need == 0) | (self.need == TREES_NEED))
    }

    /// The name as one number, for a host that keeps places and reads no ground (`vd_core::ground_place`): two names
    /// are one name where their numbers are equal.
    #[must_use]
    pub const fn id(self) -> u128 {
        ((self.level as u128) << 104)
            | ((self.need as u128) << 96)
            | ((self.scale as u128) << 88)
            | ((self.face as u128) << 80)
            | ((self.reach as u128) << 64)
            | ((self.i as u128) << 32)
            | (self.j as u128)
    }

    /// The name that [`PlaceName::id`] made a number of.
    #[must_use]
    pub const fn of_id(id: u128) -> PlaceName {
        PlaceName {
            level: (id >> 104) as u8,
            need: (id >> 96) as u8,
            scale: (id >> 88) as u8,
            face: (id >> 80) as u8,
            reach: (id >> 64) as u16,
            i: (id >> 32) as u32,
            j: id as u32,
        }
    }
}

/// ★ A BODY'S PLACES, by what its artifact's head states: every length that does not depend on the view, read once. The
/// gateway makes it when a head and a look have come, the planet's shard when its artifact is here.
#[derive(Clone, Debug, PartialEq)]
pub struct PlaceRules {
    lattice: MacroLattice,
    /// The drawn ground's lowest and highest distance from the centre, metres (the head's band on the body).
    ground_m: (f64, f64),
    /// The highest ground over the radius, metres: what a far peak adds to the horizon.
    relief_m: f64,
    /// The highest point of the solved ground that the head states, metres from the centre.
    highest_m: f64,
    /// The ring of the artifact's own tiles: its ask and what its last piece reads past it.
    ring_m: (f64, f64),
    /// Each fine level's asks, the coarsest mean level first; empty where the levels do not apply (a body with no sea).
    fine: Vec<(FineLevel, Vec<MeanAsk>)>,
}

impl PlaceRules {
    /// The places of `body` under the head's band `(lowest metre, highest metre, sea)` and pyramid count, for the
    /// reference view's pixel; `None` for a body too small for a macro lattice.
    #[must_use]
    pub fn of(
        body: &BodyDefinition,
        (low_m, high_m, sea_m): (i32, i32, i16),
        levels: u32,
        pixel_rad: f64,
    ) -> Option<PlaceRules> {
        let lattice = body.macro_lattice()?;
        let banded = body.with_fine_band_m(low_m, high_m, sea_m).unwrap_or(*body);
        let (low, high) = banded.ground_range_m();
        let served = FineLevel::ALL
            .into_iter()
            .filter(|_| super::read::applies(sea_m));
        Some(PlaceRules {
            ground_m: (body.radius_m() + low, body.radius_m() + high),
            relief_m: high,
            highest_m: body.radius_m() + f64::from(high_m),
            ring_m: tile_ring_of(body, &lattice, levels, pixel_rad),
            fine: served
                .map(|level| (level, mean_asks(level, &banded, &lattice, pixel_rad)))
                .collect(),
            lattice,
        })
    }

    /// ★ THE ARTIFACT'S OWN TILES UNDER A VIEW, one place: the whole ring for a host that reads no ground (`own` is
    /// `None`), and no farther than the ground is seen for the realm's shard, which states the lowest and the highest
    /// ground that can stand under the view (`own`, metres from the centre). `None` for a direction with no length.
    #[must_use]
    pub fn base(&self, dir: [f64; 3], radial_m: f64, own: Option<(f64, f64)>) -> Option<PlaceName> {
        let ring_m = self.ring_m.0 + self.ring_m.1;
        let mine_m = own.map_or(ring_m, |(low, _)| {
            tile_reach_asked_m(self.ring_m, low, self.relief_m, radial_m)
        });
        self.name((BASE_LEVEL, 0), dir, (ring_m, mine_m))
    }

    /// ★ THE FINE TILES UNDER A VIEW, one place for each mean level of each fine level, in the order that a view is
    /// served: the 128 m level from its finest mean level to its coarsest, then the 16 m level the same way. A mean
    /// level that the view stands too high for has no place. `own` as in [`PlaceRules::base`].
    ///
    /// **Example.** A walker on the belt reads six places of the 128 m level (whole tiles out to about 160 km, then the
    /// coarse copies out to 1 500 km) and three of the 16 m level; a pilot 600 km up reads the four coarse places of
    /// the 128 m level.
    #[must_use]
    pub fn fine(&self, dir: [f64; 3], radial_m: f64, own: Option<(f64, f64)>) -> Vec<PlaceName> {
        let ground = own.unwrap_or(self.ground_m);
        let mut names = Vec::new();
        for (level, asks) in &self.fine {
            // The same mean levels stand at the same place in both lists, the coarsest first; the shorter list decides.
            let head = reaches_of(asks, radial_m, self.ground_m, self.relief_m);
            let mine = reaches_of(asks, radial_m, ground, self.relief_m);
            names.extend(head.iter().zip(&mine).rev().filter_map(
                |(&(need, head_m), &(_, own_m))| {
                    self.name((level.id(), need), dir, (head_m, own_m))
                },
            ));
        }
        names
    }

    /// ★ THE STANDING TREES' PLACE: the 16 m tiles within [`PLANTS_TREES_REACH_M`] of the view, its height over the
    /// highest ground counted in (`trees_within_of_head`'s own measure, by the head at both ends). `None` for a view
    /// higher than that, a body with no fine level, or a direction with no length.
    #[must_use]
    pub fn trees(&self, dir: [f64; 3], radial_m: f64) -> Option<PlaceName> {
        let over_m = radial_m - self.ground_m.1;
        let high_m = if over_m > 0.0 { over_m } else { 0.0 };
        if self.fine.is_empty() | (high_m > PLANTS_TREES_REACH_M) {
            return None;
        }
        let along_m = (PLANTS_TREES_REACH_M * PLANTS_TREES_REACH_M - high_m * high_m).sqrt();
        self.name((FineLevel::L2.id(), TREES_NEED), dir, (along_m, along_m))
    }

    /// ★ THE PLACES WHOSE PLANTS A VIEW TAKES (rulings B386 to B393), `fine` being the places of its ground: the
    /// standing trees within their reach first, then the 16 m tiles that it reads whole. Both ends name them by this
    /// one call.
    #[must_use]
    pub fn plants(&self, dir: [f64; 3], radial_m: f64, fine: &[PlaceName]) -> Vec<PlaceName> {
        let whole = fine.iter().copied().filter(|name| name.takes_plants());
        self.trees(dir, radial_m).into_iter().chain(whole).collect()
    }

    /// ★ THE HIGHEST DISTANCE FROM THE CENTRE AT WHICH ANY GROUND IS DRAWN, metres: the head's band, the finer levels'
    /// law counted in. A body whose lowest point is over it touches no ground.
    #[must_use]
    pub const fn top_m(&self) -> f64 {
        self.ground_m.1
    }

    /// The highest point of the solved ground, metres from the centre, by the head: a host that reads no ground takes a
    /// falling view to come down there.
    #[must_use]
    pub const fn highest_m(&self) -> f64 {
        self.highest_m
    }

    /// ★ THE GROUND UNDER A BODY that the realm steps: one place of the FINEST level that the body has (F8-17a, rule (z)), the tiles within
    /// [`TREAD_REACH_M`] of the body, which reaches `own_m` from its centre itself. (Where a finer tile is not there a coarser one stands in for it:
    /// who holds the tiles knows that, `vd_bins::body_ground`.) None for a body that stands higher than that over the highest ground, so a body in
    /// orbit holds no ground; and none where no fine level applies.
    ///
    /// Its cell is the widest one that is no wider than the reach. So a walker opens a place in a minute and a half, and the fastest body fewer than
    /// eight a second.
    ///
    /// **Example.** A crate falls toward the home belt from 40 km. A little over the highest summit the planet's shard begins to hold the ground
    /// under it, one tile or a few, and the crate comes down on the ground that every player sees.
    #[must_use]
    pub fn tread(&self, dir: [f64; 3], radial_m: f64, own_m: f64) -> Option<PlaceName> {
        let reach_m = TREAD_REACH_M + own_m;
        let (level, _) = self.fine.last()?;
        if radial_m > self.ground_m.1 + reach_m {
            return None;
        }
        let scale = self.widest_cell(reach_m);
        let reach = (reach_m / self.cell_m(scale)).ceil() as u16;
        self.cell((level.id(), TREAD_NEED), dir, (scale, reach))
    }

    /// ★ THE LEAST REACH OF A VIEW'S FINE PLACES (ruling B86 item 4, send-ahead's step): the reach of the finest mean
    /// level that any fine level names at this height, by the head. A gateway states its views ahead this far apart, so
    /// their places meet along the eye's line. `None` where no fine level names a tile.
    ///
    /// **Example.** 3 km over the home belt: the 16 m level's whole reach, about 20 km; 600 km up: the 128 m level's
    /// level 2, about 700 km.
    #[must_use]
    pub fn least_reach_m(&self, radial_m: f64) -> Option<f64> {
        let finest = |(_, asks): &(FineLevel, Vec<MeanAsk>)| {
            let reaches = reaches_of(asks, radial_m, self.ground_m, self.relief_m);
            reaches.last().map(|&(_, reach_m)| reach_m)
        };
        // The comparison is written out: `f64::min` is disallowed here (SL10 clause 4).
        let nearer = |a: f64, b: f64| if b < a { b } else { a };
        self.fine.iter().filter_map(finest).reduce(nearer)
    }

    /// ★ A PLACE'S TILES, the nearest to the cell's middle first: every tile whose cells come within the place's reach
    /// of any view over the cell. A name that holds no face names nothing.
    #[must_use]
    pub fn tiles(&self, name: PlaceName) -> Vec<(u8, u32, u32)> {
        let Some(face) = Face::from_index(name.face) else {
            return Vec::new();
        };
        let subs = self.subs();
        let span = |i: u32| {
            let lo = i << name.scale;
            let hi = (lo + (1 << name.scale)).min(subs);
            (corner_param(lo as i32, subs), corner_param(hi as i32, subs))
        };
        let (middle, half) = circle_of(face, span(name.i), span(name.j));
        let planet_m = self.lattice.radius_m().to_f64();
        let reach_m =
            f64::from(name.reach) * self.cell_m(name.scale) + (half + LEAST_ROUND_OFF) * planet_m;
        let tile_nodes =
            FineLevel::from_id(name.level).map_or(TILE_EDGE, |level| 1 << level.tile_nodes_shift());
        tiles_within_of(&self.lattice, middle, reach_m, tile_nodes)
    }

    /// The smallest cells along a face's edge.
    fn subs(&self) -> u32 {
        self.lattice.edge * SUB_NODES
    }

    /// The edge of a cell of `scale`, metres at a face's middle.
    fn cell_m(&self, scale: u8) -> f64 {
        self.lattice.node_m() / f64::from(SUB_NODES) * f64::from(1u32 << scale)
    }

    /// ★ THE CELL OF A REACH: the largest whose half diagonal is at most a [`CELL_SHARE`]th of it.
    fn scale_of(&self, reach_m: f64) -> u8 {
        self.widest_cell(reach_m * std::f64::consts::SQRT_2 / CELL_SHARE)
    }

    /// The largest cell that is at most `widest_m` wide; the smallest where none is, and never larger than a face needs.
    fn widest_cell(&self, widest_m: f64) -> u8 {
        let mut scale = 0u8;
        while (self.cell_m(scale + 1) <= widest_m) & ((1u32 << scale) < self.subs()) {
            scale += 1;
        }
        scale
    }

    /// The place of a view over `dir` with the head's reach and its own, metres: the head's reach chooses the cell,
    /// both are counted in it, and the shorter one stands.
    fn name(
        &self,
        read: (u8, u8),
        dir: [f64; 3],
        (head_m, own_m): (f64, f64),
    ) -> Option<PlaceName> {
        let scale = self.scale_of(head_m);
        let cells = |reach_m: f64| (reach_m / self.cell_m(scale)).ceil() as u16;
        self.cell(read, dir, (scale, cells(own_m).min(cells(head_m))))
    }

    /// The place of the cell of `scale` that a direction falls in, with a reach of whole cells; `None` for a direction
    /// with no length, or one that is no number.
    fn cell(
        &self,
        (level, need): (u8, u8),
        dir: [f64; 3],
        (scale, reach): (u8, u16),
    ) -> Option<PlaceName> {
        let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
        if !len.is_normal() {
            return None;
        }
        let face = face_of(dir);
        let (t, s) = face_coords(face, dir);
        let cell = |t: f64| (index_of(unbend(t), self.subs()) as u32) >> scale;
        Some(PlaceName {
            level,
            need,
            scale,
            face: face.index(),
            i: cell(t),
            j: cell(s),
            reach,
        })
    }
}

/// ★ THE CIRCLE ROUND A CELL, `a` × `b` in the face's parameters: the direction of its middle, and the chord to its
/// farthest corner. A cell's edges are arcs of great circles, so its point farthest from the middle is a corner.
fn circle_of(face: Face, a: (f64, f64), b: (f64, f64)) -> ([f64; 3], f64) {
    let middle = direction(face, 0.5 * (a.0 + a.1), 0.5 * (b.0 + b.1));
    let mut half2 = 0.0;
    for (a, b) in [(a.0, b.0), (a.1, b.0), (a.0, b.1), (a.1, b.1)] {
        let corner = direction(face, a, b);
        let (x, y, z) = (
            middle[0] - corner[0],
            middle[1] - corner[1],
            middle[2] - corner[2],
        );
        let away2 = x * x + y * y + z * z;
        if away2 > half2 {
            half2 = away2;
        }
    }
    (middle, half2.sqrt())
}

#[cfg(test)]
mod tests;
