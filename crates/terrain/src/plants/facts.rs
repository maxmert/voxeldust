//! ★ A STANDING PLANT'S FACTS (ruling B390, "Computed on both"): a plants record names which candidates stand and a tree's
//! layer; every other fact — its kind, height, stem, crown, death and turn — is the law's own function of its candidate's draws
//! and the stands round it, computed again here on whichever host reads the record (the planet's shard for its physics, the
//! client for its drawing) by the one fenced code, so both name the very same plant.

use crate::fine::points::{CellId, Level};
use crate::fine::read::FineBook;
use crate::forest::{self, Edge, Tree};
use crate::gf::Gf;
use crate::plants::field::LawField;
use crate::plants::record::Standing;
use vd_seed::bend::Face;

/// ★ A STANDING TREE'S FACTS: its candidate on the trees' level `level` (the tile's first cell `(i0, j0)` there) and the law's
/// tree in its layer on the stands round its cell ([`forest::layered_tree`]); `None` where its cell or its stand does not read.
#[must_use]
pub fn tree(
    field: &mut LawField<'_>,
    level: &Level,
    face: Face,
    (i0, j0): (i32, i32),
    s: &Standing,
) -> Option<Tree> {
    let n = level.cells_per_edge() as i32;
    let cell = crate::fine::points::chart_cell(face, i0 + s.x as i32, j0 + s.y as i32, n)?;
    let c = level.candidate(cell, s.k);
    let stands = stands(field, cell, forest::TREE_RUNG, false);
    forest::layered_tree(&c, &stands, s.canopy)
}

/// ★ A STANDING SHRUB'S FACTS: its candidate on the shrubs' level `level` (the tile's first cell there `(i0, j0)`), the law's
/// shrub on the shrub stands round it ([`forest::tree_at`], kept whatever its draw), its kind and height its own point's on the
/// plane (willow on the wet, dwarf pine on the drained).
#[must_use]
pub fn shrub(
    field: &mut LawField<'_>,
    (book, radius_m): (&FineBook, Gf),
    level: &Level,
    face: Face,
    (i0, j0): (i32, i32),
    s: &Standing,
) -> Option<Tree> {
    let n = level.cells_per_edge() as i32;
    let cell = crate::fine::points::chart_cell(face, i0 + s.x as i32, j0 + s.y as i32, n)?;
    let cands = level.candidates(cell);
    let unit_r2 = Gf::from_f64(cands[0].r2 as f64) / Gf::from_f64(forest::TWO_POW_80);
    let area = Gf::from_f64(std::f64::consts::PI) * unit_r2 * radius_m * radius_m;
    let stands = stands(field, cell, forest::SHRUB_RUNG, true);
    let mut t = forest::tree_at(
        &cands[usize::from(s.k)],
        &stands,
        (Gf::from_i64(1_000_000), Edge::Cells),
        area,
    )?;
    let (pf, cu, cv) = point(cands[0].dir, f64::from(n));
    let (p, _) = field.smooth_parts(book, pf, (cu, cv))?;
    let share = p[4];
    let h = if share > 1.0e-9 { p[5] / share } else { 0.0 };
    t.species = if p[6] >= 0.5 {
        forest::Species::Willow
    } else {
        forest::Species::DwarfPine
    };
    t.height_m = Gf::from_f64(h);
    Some(t)
}

/// The stands round a cell of rung `rung`: each node's (its shrub stand, or its stand by its water) with its weight.
fn stands(
    field: &mut LawField<'_>,
    cell: CellId,
    rung: u8,
    shrub: bool,
) -> [(Option<forest::Stand>, Gf); 4] {
    let face = Face::from_index(cell.face).unwrap_or(Face::PosX);
    forest::nodes_around(field.lattice(), face, rung, (cell.i, cell.j)).map(|(n, w)| {
        (
            if shrub {
                field.shrub_stand(n)
            } else {
                field.water_stand(n)
            },
            w,
        )
    })
}

/// A candidate's direction's face and its rung-0 cell coordinates (`n0` rung-0 cells to a face's edge): the unit direction the
/// law's own shrub pass reads (`forest::unit_dir`, B395 — the unnormalised one rounded the shrubs' heights 10⁻¹¹ m apart).
fn point(d: [vd_recipe::Gi; 3], n0: f64) -> (Face, f64, f64) {
    let v = forest::unit_dir(d).map(Gf::to_f64);
    let face = vd_seed::bend::face_of(v);
    let (t, s) = vd_seed::bend::face_coords(face, v);
    let at = |c: f64| (vd_seed::bend::unbend(c) + 1.0) / 2.0 * n0;
    (face, at(t), at(s))
}
