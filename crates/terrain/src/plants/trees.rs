//! ★ THE PLANTS OF A RECTANGLE BY THE LAW (rulings B385–B391; the plants' design §3, §9a step 2): the trees and the shrubs the
//! game's law stands on the trees' level's cells of a rectangle, on the 16 m tiles' own fields ([`super::field`]) — the
//! computation the planet's shard makes once for each finished 16 m tile and stores, the client drawing what it is sent.
//!
//! The game's own path, moved from the client's `try_trees::rect_trees` with its defaults: each node's stand by its water
//! ([`LawField::water_stand`]), each point's canopy share re-tiled at the plane's smooth share (`ln(1 − c)/ln(1 − c̄)`), the
//! clumped law by the ruled sums ([`crate::forest::trees_in_exact`], B388), the shrubs past the treeline on their own points
//! (unclumped, skipped where the field holds none: B390), no plant in a river's water or on a place mostly wet. The plane is
//! read whole (the tile and its eight neighbours held): no fallback to a coarser reading (§4).

use crate::fine::read::{FineBook, FineWater};
use crate::forest::{self, Edge, Tree};
use crate::gf::Gf;
use crate::plants::field::{LawField, P_HELD};
use vd_seed::bend::Face;

/// The shrubs' part of a plane cell, and its wet mark and height parts.
const P_SHRUBS: usize = 4;
const P_SHRUB_H: usize = 5;
const P_WET: usize = 6;

/// Each face cell's own reading kept by the shrubs' pass: whether held, and its share.
type OwnShares = std::collections::BTreeMap<(u8, i32, i32), (bool, f64)>;

/// ★ THE PLANTS OF THE RECTANGLE `(i0, i1, j0, j1)` of the trees' level on `face`: its trees (the trees' level's candidates)
/// and its shrubs (the shrubs' level's, each shrub's kind and height its own point's), each standing on dry ground out of a
/// river's water. `None` where the body's levels do not read.
#[must_use]
pub fn rect_plants(
    field: &mut LawField<'_>,
    body: &crate::BodyDefinition,
    book: &FineBook,
    face: Face,
    rect: (i32, i32, i32, i32),
) -> Option<Vec<Tree>> {
    let lattice = field.lattice();
    let radius = body.radius_m();
    let n0 = f64::from(body.ladder().cells_per_edge(0));
    let level = crate::fine::points::Level::new(
        body.seed(),
        forest::TREE_LEVEL_ID,
        body.ladder().cells_per_edge(forest::TREE_RUNG),
    )?;
    let field = std::cell::RefCell::new(field);
    let mut stands_at = |c: crate::fine::points::CellId| {
        let f = Face::from_index(c.face).unwrap_or(face);
        forest::nodes_around(lattice, f, forest::TREE_RUNG, (c.i, c.j))
            .map(|(n, w)| (field.borrow_mut().water_stand(n), w))
    };
    let mut local_at = |d: [Gf; 3]| local_share(&mut field.borrow_mut(), book, (lattice, n0), d);
    let mut trees = forest::trees_in_exact(
        (&level, Gf::from_f64(radius)),
        face,
        rect,
        &mut stands_at,
        (&mut local_at, Edge::Cells),
        true,
    );
    trees.extend(rect_shrubs(
        &mut field.borrow_mut(),
        body,
        book,
        face,
        rect,
    )?);
    let cells0 = body.ladder().cells_per_edge(0);
    trees.retain(|t| {
        let up = unit(t.dir);
        !in_river(book, up, cells0) && dry_at(book, up, cells0).is_none_or(|dry| dry >= 0.5)
    });
    Some(trees)
}

/// A candidate's unit direction as floats.
fn unit(d: [vd_recipe::Gi; 3]) -> [f64; 3] {
    let scale = (1u64 << vd_recipe::bend::DIR_BITS) as f64;
    let v = d.map(|x| x.raw() as f64 / scale);
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    v.map(|x| x / l)
}

/// A unit direction's face and its rung-0 cell coordinates on a body of `n0` rung-0 cells to a face's edge.
fn chart(d: [f64; 3], n0: f64) -> (Face, f64, f64) {
    let face = vd_seed::bend::face_of(d);
    let (t, s) = vd_seed::bend::face_coords(face, d);
    let at = |c: f64| (vd_seed::bend::unbend(c) + 1.0) / 2.0 * n0;
    (face, at(t), at(s))
}

/// ★ A POINT'S CANOPY SHARE RE-TILED (B293): the stands' stems re-tiled at the point's own canopy share, `ln(1 − c(x)) /
/// ln(1 − c̄)` — `c` the plane's smooth share there, `c̄` the nodes' stands' cover round it; nought where no stand or no plane.
fn local_share(
    field: &mut LawField<'_>,
    book: &FineBook,
    (lattice, n0): (&crate::macro_lattice::MacroLattice, f64),
    d: [Gf; 3],
) -> Gf {
    let (face, cu, cv) = chart(d.map(Gf::to_f64), n0);
    let nodes = forest::nodes_around(lattice, face, 0, (cu.floor() as i32, cv.floor() as i32));
    let (mut cover, mut weight) = (0.0, 0.0);
    for &(n, w) in &nodes {
        if let Some(st) = field.water_stand(n) {
            cover += w.to_f64() * st.cover.to_f64();
            weight += w.to_f64();
        }
    }
    let Some((p, _)) = field.smooth_parts(book, face, (cu, cv)) else {
        return Gf::ZERO;
    };
    if weight <= 0.0 {
        return Gf::ZERO;
    }
    let c = Gf::from_f64(p[0]).lesser(Gf::from_f64(0.999));
    let c_bar = Gf::from_f64(cover / weight).clamp(Gf::from_f64(1.0e-3), Gf::from_f64(0.999));
    (Gf::ONE - c).ln() / (Gf::ONE - c_bar).ln()
}

/// ★ THE SHRUBS OF A RECTANGLE (B319; the client's `rect_shrubs`): the shrubs' points (one candidate set a metre) over the
/// trees' rectangle, each node's shrub stand re-tiled at the point's own shrub share; each kept shrub's kind (willow on the wet,
/// dwarf pine on the drained) and height its own point's. None where every plane square the shrubs' reading takes holds no
/// shrub (B390: the pass skipped, the same shrubs).
fn rect_shrubs(
    field: &mut LawField<'_>,
    body: &crate::BodyDefinition,
    book: &FineBook,
    face: Face,
    (i0, i1, j0, j1): (i32, i32, i32, i32),
) -> Option<Vec<Tree>> {
    let level = crate::fine::points::Level::new(
        body.seed(),
        forest::SHRUB_LEVEL_ID,
        body.ladder().cells_per_edge(forest::SHRUB_RUNG),
    )?;
    let lattice = field.lattice();
    let n0 = f64::from(body.ladder().cells_per_edge(0));
    let k = 1i32 << (forest::TREE_RUNG - forest::SHRUB_RUNG);
    let (a0, a1, b0, b1) = (i0 * k, i1 * k, j0 * k, j1 * k);
    if a0 >= 1
        && b0 >= 1
        && f64::from(a1) <= n0 - 1.0
        && f64::from(b1) <= n0 - 1.0
        && shrubs_nought_in(
            field,
            book,
            face,
            (
                (f64::from(a0) - 1.0, f64::from(a1) + 1.0),
                (f64::from(b0) - 1.0, f64::from(b1) + 1.0),
            ),
        )
    {
        return Some(Vec::new());
    }
    let field = std::cell::RefCell::new(field);
    let own: std::cell::RefCell<OwnShares> = Default::default();
    let mut stands_at = |c: crate::fine::points::CellId| {
        let f = Face::from_index(c.face).unwrap_or(face);
        forest::nodes_around(lattice, f, forest::SHRUB_RUNG, (c.i, c.j))
            .map(|(n, w)| (field.borrow_mut().shrub_stand(n), w))
    };
    let mut local_at = |cell: crate::fine::points::CellId, d: [Gf; 3]| {
        let mut f = field.borrow_mut();
        let (pf, cu, cv) = chart(d.map(Gf::to_f64), n0);
        let nodes = forest::nodes_around(lattice, pf, 0, (cu.floor() as i32, cv.floor() as i32));
        let (mut cover, mut weight) = (0.0, 0.0);
        for &(n, w) in &nodes {
            if let Some(st) = f.shrub_stand(n) {
                cover += w.to_f64() * st.cover.to_f64();
                weight += w.to_f64();
            }
        }
        let Some((p, _)) = f.smooth_parts(book, pf, (cu, cv)) else {
            return Gf::ZERO;
        };
        let c = p[P_SHRUBS];
        let h = if c > 1.0e-9 { p[P_SHRUB_H] / c } else { 0.0 };
        own.borrow_mut()
            .insert((cell.face, cell.i, cell.j), (p[P_WET] >= 0.5, h));
        if weight <= 0.0 || c <= 0.0 {
            return Gf::ZERO;
        }
        let c = Gf::from_f64(c).lesser(Gf::from_f64(0.999));
        let c_bar = Gf::from_f64(cover / weight).clamp(Gf::from_f64(1.0e-3), Gf::from_f64(0.999));
        (Gf::ONE - c).ln() / (Gf::ONE - c_bar).ln()
    };
    let mut shrubs = forest::shrubs_in(
        (&level, Gf::from_f64(body.radius_m())),
        face,
        (a0, a1, b0, b1),
        &mut stands_at,
        (&mut local_at, Edge::Cells),
    );
    let own = own.borrow();
    shrubs.retain_mut(|t| {
        let Some(&(wet, h)) = own.get(&(t.cell.face, t.cell.i, t.cell.j)) else {
            return false;
        };
        t.species = if wet {
            forest::Species::Willow
        } else {
            forest::Species::DwarfPine
        };
        t.height_m = Gf::from_f64(h);
        h > 0.0
    });
    Some(shrubs)
}

/// ★ NO SHRUB CAN STAND IN A RECTANGLE (B390): every 16 m square the shrubs' cubic B-spline can read over the rung-0 cells
/// `cu0..cu1` × `cv0..cv1` of `face` held at half or more with a shrub share of nought.
fn shrubs_nought_in(
    field: &mut LawField<'_>,
    book: &FineBook,
    face: Face,
    ((cu0, cu1), (cv0, cv1)): ((f64, f64), (f64, f64)),
) -> bool {
    let cell = f64::from(1u32 << book.level().rung());
    let squares = |c0: f64, c1: f64| {
        (
            (c0 / cell - 0.5).floor() as i64 - 1,
            (c1 / cell - 0.5).floor() as i64 + 2,
        )
    };
    let ((x0, x1), (y0, y1)) = (squares(cu0, cu1), squares(cv0, cv1));
    let s = book.side_shift();
    let n = i64::from(book.edge_cells());
    let m = (1i64 << s) - 1;
    (y0..=y1).all(|y| {
        (x0..=x1).all(|x| {
            if x < 0 || y < 0 || x >= n || y >= n {
                return false;
            }
            field
                .plane_of(book, face, (x >> s) as i32, (y >> s) as i32)
                .is_some_and(|p| {
                    let w = p.levels[0][((y & m) << s | (x & m)) as usize];
                    w[P_HELD] >= 128 && w[P_SHRUBS] == 0
                })
        })
    })
}

/// ★ IN A RIVER'S OWN WATER (B344): the 16 m book's channels hold water at the rung-0 column under `up`.
fn in_river(book: &FineBook, up: [f64; 3], cells: u32) -> bool {
    let face = vd_seed::bend::face_of(up);
    let (t, s) = vd_seed::bend::face_coords(face, up);
    let i = vd_seed::ladder::index_of(vd_seed::bend::unbend(t), cells);
    let j = vd_seed::ladder::index_of(vd_seed::bend::unbend(s), cells);
    matches!(book.shore_water(face, 0, 0, i, j), FineWater::River { .. })
}

/// ★ A PLACE'S DRY SHARE (T4, B305): its four 16 m cells' wet words between their centres; `None` where the book holds none.
fn dry_at(book: &FineBook, up: [f64; 3], cells: u32) -> Option<f64> {
    let (face, cu, cv) = chart(up, f64::from(cells));
    let cell = f64::from(1u32 << book.level().rung());
    let (u, v) = (cu / cell, cv / cell);
    book.wet0(face, u.floor() as i64, v.floor() as i64)?;
    let (fx, fy) = (u - 0.5, v - 0.5);
    let (x, y) = (fx.floor() as i64, fy.floor() as i64);
    let (ax, ay) = (fx - fx.floor(), fy - fy.floor());
    let full = f64::from(crate::fine::tile::WET_FULL);
    let wet: f64 = [
        (0, 0, (1.0 - ax) * (1.0 - ay)),
        (1, 0, ax * (1.0 - ay)),
        (0, 1, (1.0 - ax) * ay),
        (1, 1, ax * ay),
    ]
    .iter()
    .map(|&(dx, dy, w)| {
        w * book
            .wet0(face, x + dx, y + dy)
            .map_or(0.0, |m| (f64::from(m) / full).clamp(0.0, 1.0))
    })
    .sum();
    Some(1.0 - wet)
}
