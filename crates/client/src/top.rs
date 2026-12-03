//! ★ THE WATER'S OWN SURFACE: THE TOP (ruling B130 item 3; B99 step 4; B129; the one-volume model's top,
//! `docs/investigation/2026-09-27/one_volume_design.md` §1.1–1.4; the build plan
//! `docs/investigation/2026-10-25/water_top_build.md` step T3).
//!
//! The sea's sheet stands one water triangle on each wet GROUND triangle, at the floor's own vertices raised to the
//! level (`crate::chunks`' sheet), so the water has no vertex and no rung of its own, and its height (B129) nothing to
//! stand on. Under the top, each box column states its water's radius ([`crate::chunks::WaterReader`], the reader the
//! sheet and the descent already share), every cell's gap becomes its gap to the higher of its ground and that level
//! (`vd_terrain::lattice::top_box`), and the extractor — unchanged — draws ONE surface: the ground where a column is dry,
//! the water's level where it is wet, one vertex where the two meet — ON THE WATERLINE (`vd_terrain::extract::
//! shore_vertex`). A triangle with a dry vertex is the ground's; one whose three vertices are wet or on the waterline is
//! the water's (a quad around a wet crossing is always the water's: its four groups all hold it), on the top's own vertices, each with its depth to the floor under it (read from
//! the box's own ground cells), its floor's paint, the wind over it and its WET SHARE
//! (`vd_terrain::extract::wet_share`), by which the water's look gives way to the floor's across the shore's one cell.
//!
//! ON BY DEFAULT (rulings B157, B158: after its flights, its cost and the far coast's cure); `VD_WATER_TOP=0` draws the
//! old sheet for a run.
//!
//! **Example.** A rung-0 piece on the beach: its columns over the sea state the sea's radius and its beach columns none.
//! The top's mesh holds the sand up to the waterline and the sea's flat surface at its level beyond, the waterline's
//! groups one vertex each; the sand's triangles draw as ground, the sea's (with the waterline's) as water, each sea
//! vertex 1 m apart — the water's own rung.

use vd_core::glam::DVec3;
use vd_terrain::BodyDefinition;
use vd_terrain::chunk::ChunkKey;
use vd_terrain::extract::{ChunkMesh, VERTEX_QUANTUM};
use vd_terrain::lattice::{HALO, SampleBox};
use vd_terrain::position::vertex_position_m;

use crate::artifact_book::ArtifactCache;
use crate::chunks::{SeaSheet, WaterReader};

/// The top's switch (`VD_WATER_TOP=0` turns it off).
const TOP_ENV: &str = "VD_WATER_TOP";

/// ★ WHETHER THE PIECES ARE BUILT ON THE TOP ([`TOP_ENV`]): on by default (rulings B157, B158). MEASURED (2026-10-28/29):
/// the glides 30 m over the sunlit sea at ~300 and ~1 400 m/s (`fast_flight glide`) hold no hole column and no more
/// change between consecutive frames than the old sheet's (past 13 levels 4 005 against 4 088 pixels a pair at 300 m/s,
/// the fullest 16-pixel block 19 % in both); from 8 000 km, with each column's side its own word ([`top_of`]), the orbit's
/// picture within 1.4 % of its pixels past 8 levels of the old sheet's (4.4 % on the codes alone).
#[must_use]
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var(TOP_ENV).is_ok_and(|v| v.trim() == "0"))
}

/// The waves' height's switch (`VD_WAVE_HEIGHT=0` turns it off).
const HEIGHT_ENV: &str = "VD_WAVE_HEIGHT";

/// ★ WHETHER THE WAVES MOVE THE TOP'S WATER VERTICES (slice S5; `crate::waves`, the motion rows): on the top only
/// ([`on`]), and apart from it — the top alone draws fewer pieces than the old sheet, while the height costs both vertex
/// stages, so each has its own word. On with the top (ruling B157). MEASURED (2026-10-28, the windy sea, the window's path:
/// the reconstruction at 0.67 and the one geometry pass, 1284 × 720 rendered, the waves' clock held): the GPU's frame
/// 22.3 → 32.0 ms at 10 m over the water and 26.5 → 33.7 ms at 100 m — the prepass and the picture's pass each sum the
/// motion; one sum a vertex for both is the cure owed (DEFERRED).
#[must_use]
pub fn height_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| on() && !std::env::var(HEIGHT_ENV).is_ok_and(|v| v.trim() == "0"))
}

/// ★ THE TOP'S TWO BOXES: the top itself, and the box its wet share reads ([`top_of`]).
#[derive(Clone, Debug, PartialEq)]
pub struct TopBox {
    /// The box with every cell's gap to the higher of its ground and its column's water: what the extractor draws.
    pub top: SampleBox,
    /// The box the extractor reads as the ground (`vd_terrain::extract::extract_top`: its wet share and its waterline):
    /// the ground itself, but on a wet column a step over the top wherever the top's code ties the ground's — so a wet
    /// column's edges read wet where its ground stands under its water by less than a gap step.
    pub share: SampleBox,
}

/// ★ THE BOX'S TOP: the box with every cell's gap to the higher of its ground and its column's water
/// (`vd_terrain::lattice::top_box`), each column's water read by the sheet's own reader at the column's direction; `None`
/// with the switch off, on a body or a view that holds no water to read (no sea, no coast mask, no wind yet — the sheet's
/// own path says which, and builds again), and where no column of the box holds water.
///
/// ★ A COLUMN'S SIDE IS ITS OWN WORD (W18; ruling B158): a column with water over it is wet where its ground stands
/// under that water — read off the box where the box's ground stands more than two gap steps from the level, and from the
/// rung's field (the true ground) nearer — as the old sheet reads its vertices' sides; a dry column keeps its ground as
/// its top, and the extractor reads each wet column's share against [`share_box`]. MEASURED (2026-10-29, the pieces a
/// login 8 000 km over the sunlit sea wants, `chunk_bench --draw-census`): the extractor's share reads an edge wet only
/// where its top's code stands under its ground's, and on a shelf shallower than a gap step (128 m at rung 14) the two
/// codes tie — on the codes alone the top drew 8.6 % less sea than the old sheet at rung 14 (11 million km², a coast's
/// shallow sea for hundreds of kilometres, where the old sheet and every nearer rung draw sea: W16), 8.2 % at rung 15,
/// 1.8 % at rung 13; on each column's own side 0.5 %, 0.5 % and 0.6 % (the sea on 190 of rung 14's pieces, as the old
/// sheet's).
#[must_use]
pub fn top_of(
    body: &BodyDefinition,
    artifact: Option<&ArtifactCache>,
    samples: &SampleBox,
) -> Option<TopBox> {
    if !on() {
        return None;
    }
    let artifact = artifact.filter(|a| a.wind_held())?;
    let rung = samples.key.rung;
    let reader = WaterReader::new(body, artifact, rung)?;
    let step_m =
        f64::from(vd_seed::ladder::cell_m(rung)) / vd_terrain::chunk::GAP_STEPS_PER_CELL as f64;
    let wet: Vec<Option<f64>> = samples
        .dirs
        .iter()
        .enumerate()
        .map(|(i, d)| {
            // The column's direction at the bend's fraction bits: its own scale, normalised.
            let dir = DVec3::new(d[0].raw() as f64, d[1].raw() as f64, d[2].raw() as f64)
                .normalize_or_zero()
                .to_array();
            let level = reader.level_r(dir)?;
            let (a, b) = column_of(i);
            let field = || crate::chunks::coarser_field_m(body, Some(artifact), dir, rung);
            column_under(column_ground(body, samples, a, b), level, step_m, field).then_some(level)
        })
        .collect();
    let levels: Vec<_> = wet
        .iter()
        .map(|w| vd_terrain::lattice::water_level(w.map_or(0, level_gap_steps)))
        .collect();
    let top = vd_terrain::lattice::top_box(body, samples, &levels)?;
    let wet: Vec<bool> = wet.iter().map(Option::is_some).collect();
    let share = share_box(samples, &top, &wet);
    Some(TopBox { top, share })
}

/// ★ THE BOX THE SHARE READS ([`TopBox::share`]): the `ground` box, and on each `wet` column (one word a box column, at
/// [`SampleBox::column_index`]) every cell a step over the `top` where the top's code ties the ground's — `max(s, t + 1)`,
/// which changes only the ties (on a wet column the top is never over the ground: `t ≤ s`), so the extractor reads that
/// column's edges wet and its waterline from the ground as before.
fn share_box(ground: &SampleBox, top: &SampleBox, wet: &[bool]) -> SampleBox {
    let mut share = ground.clone();
    for (i, _) in wet.iter().enumerate().filter(|(_, w)| **w) {
        let (a, b) = column_of(i);
        for c in -HALO..vd_terrain::chunk::CHUNK_EDGE as i32 + HALO {
            let k = SampleBox::index(a, b, c);
            let g = &mut share.cells[k].gap;
            *g = (*g).max(top.cells[k].gap.saturating_add(1));
        }
    }
    share
}

/// A box column's local `(a, b)` from its index ([`SampleBox::column_index`]).
fn column_of(i: usize) -> (i32, i32) {
    let e = vd_terrain::lattice::BOX_EDGE;
    ((i % e) as i32 - HALO, (i / e) as i32 - HALO)
}

/// Where a box column's ground stands, as the box holds it.
#[derive(Clone, Copy, Debug, PartialEq)]
enum ColumnGround {
    /// Its crossing from air into rock, a radius in metres.
    At(f64),
    /// Under the box: the radius of the box's lowest cell centre.
    Under(f64),
    /// Over the box: the radius of the box's highest cell centre.
    Over(f64),
}

/// The ground of box column `(a, b)`: its highest crossing from air into rock ([`floor_r_m`] from the box's top), or
/// the box's own edge where the column holds none.
fn column_ground(body: &BodyDefinition, ground: &SampleBox, a: i32, b: i32) -> ColumnGround {
    let q = VERTEX_QUANTUM as i16;
    let top_c = vd_terrain::chunk::CHUNK_EDGE as i16;
    let at = |c: i16| {
        DVec3::from_array(vertex_position_m(
            body,
            ground,
            [a as i16 * q, b as i16 * q, c * q],
        ))
        .length()
    };
    match floor_r_m(body, ground, [a as i16 * q, b as i16 * q, top_c * q]) {
        Some(r) => ColumnGround::At(r),
        None if ground.cell(a, b, -HALO).gap >= 0 => ColumnGround::Under(at(-HALO as i16)),
        None => ColumnGround::Over(at(top_c)),
    }
}

/// ★ WHETHER A COLUMN STANDS UNDER ITS WATER at `level_m` (the old sheet's rule for its vertices, W18): its ground off the
/// box where that stands more than two gap steps (`step_m`) from the level, else the rung's `field` (the true ground; the
/// box's word where the field holds no row).
fn column_under(
    ground: ColumnGround,
    level_m: f64,
    step_m: f64,
    field: impl FnOnce() -> Option<f64>,
) -> bool {
    let near = 2.0 * step_m;
    match ground {
        ColumnGround::At(r) if (r - level_m).abs() > near => r < level_m,
        ColumnGround::At(r) => field().unwrap_or(r) < level_m,
        ColumnGround::Under(bottom) if level_m > bottom + near => true,
        ColumnGround::Over(top) if level_m < top - near => false,
        ColumnGround::Under(bottom) => field().map_or(level_m > bottom, |g| g < level_m),
        ColumnGround::Over(_) => field().is_some_and(|g| g < level_m),
    }
}

/// A water radius in metres in whole gap steps, as the top box reads it (a 128th of a metre: the levels' quarter metres
/// and the sea's whole metres exact).
#[must_use]
pub fn level_gap_steps(r_m: f64) -> i64 {
    (r_m * vd_terrain::chunk::GAP_STEPS_PER_CELL as f64).round() as i64
}

/// The radius of the ground under the top's vertex `v` (quanta of the box's own cell space): down the box column nearest
/// it, the first crossing from air into the ground's rock, placed between the two cells' centres by their gaps as the
/// extractor places a crossing; `None` where the ground stands under the whole box.
fn floor_r_m(body: &BodyDefinition, ground: &SampleBox, v: [i16; 3]) -> Option<f64> {
    let q = i32::from(VERTEX_QUANTUM as i16);
    let edge = vd_terrain::chunk::CHUNK_EDGE as i32;
    let nearest = |x: i16| (i32::from(x) + q / 2).div_euclid(q).clamp(-HALO, edge);
    let (a, b) = (nearest(v[0]), nearest(v[1]));
    let mut c = i32::from(v[2]).div_euclid(q).clamp(-HALO, edge);
    while c > -HALO {
        let (upper, lower) = (ground.cell(a, b, c).gap, ground.cell(a, b, c - 1).gap);
        if (upper >= 0) & (lower < 0) {
            let (m0, m1) = (i64::from(lower).abs(), i64::from(upper).abs());
            let up_q = i64::from(q) * m0 / (m0 + m1);
            let floor_q = i64::from(c - 1) * i64::from(q) + up_q;
            let p = vertex_position_m(body, ground, [v[0], v[1], floor_q as i16]);
            return Some(DVec3::from_array(p).length());
        }
        c -= 1;
    }
    None
}

/// The bare rock's share of the floor under the top's vertex `v`, from the ground's own gaps around the column there —
/// the slope of the box's gap field, the vertical against the horizontal (`crate::surface::vertex_rock` on that normal);
/// nought where the floor stands under the box.
fn floor_rock(ground: &SampleBox, v: [i16; 3]) -> u8 {
    let q = i32::from(VERTEX_QUANTUM as i16);
    let edge = vd_terrain::chunk::CHUNK_EDGE as i32;
    let nearest = |x: i16| (i32::from(x) + q / 2).div_euclid(q).clamp(0, edge - 1);
    let (a, b) = (nearest(v[0]), nearest(v[1]));
    let mut c = i32::from(v[2]).div_euclid(q).clamp(0, edge - 1);
    while c > 0 && ground.cell(a, b, c).gap >= 0 {
        c -= 1;
    }
    let g = |a: i32, b: i32, c: i32| f32::from(ground.cell(a, b, c).gap);
    // The gap grows upward: its gradient points out of the rock, along the floor's normal.
    let n = [
        g(a + 1, b, c) - g(a - 1, b, c),
        g(a, b + 1, c) - g(a, b - 1, c),
        g(a, b, c + 1) - g(a, b, c - 1),
    ];
    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    if len == 0.0 {
        return 0;
    }
    crate::surface::vertex_rock([n[0] / len, n[1] / len, n[2] / len], [0.0, 0.0, 1.0])
}

/// ★ THE TOP'S WATER: the top mesh's triangles split — the ground's (a dry vertex) and the water's (none dry) —
/// and the water's sheet on the top's own vertices: each point the top vertex itself and its morph (the parent's top),
/// its depth to the ground under it (the box's own cells; the rung's field where the ground stands under the box), the
/// floor's paint (its rock by the box's own slope, its height; a dry vertex keeps its own ground's word), the wind and
/// the surface's slope variance over it, its quarter and its wet share. Returns the sheet, the ground's triangles and
/// each top vertex's sheet vertex (`u32::MAX` for none), as the sheet's own builder does; the sheet's `floor_cut` is
/// nought — under the top there is no floor under the water to cut.
#[must_use]
pub fn top_sheet(
    body: &BodyDefinition,
    (artifact, season, river_ctx): (
        &ArtifactCache,
        Option<i64>,
        Option<&crate::chunks::RiverCtx<'_>>,
    ),
    key: ChunkKey,
    (mesh, shares, ground): (&ChunkMesh, &[u8], &SampleBox),
    positions: &[[f32; 3]],
    (dirs, top_r, morph): (&[DVec3], &[f64], &[f32]),
    (surface, heights, quarters): (&[[u8; 4]], &[f32], &[u8]),
) -> (SeaSheet, Vec<[u32; 3]>, Vec<u32>) {
    let wind = crate::chunks::sea_wind_reader(artifact.wind().map(AsRef::as_ref), season);
    let field =
        |d: DVec3| crate::chunks::coarser_field_m(body, Some(artifact), d.to_array(), key.rung);
    // ★ R3 (B346) and B348: a narrower river's own water carries its current's word and the wind it feels.
    let facts = std::cell::RefCell::new(crate::chunks::RiverFacts::new());
    let bank: crate::chunks::BankField<'_> = std::cell::RefCell::new(None);
    let river = |d: DVec3, regional: (f64, DVec3)| {
        crate::chunks::river_surface(
            artifact,
            body,
            key.rung,
            d,
            regional,
            &mut facts.borrow_mut(),
            river_ctx,
            &bank,
        )
    };
    sheet_on_top(
        body,
        (mesh, shares, ground),
        positions,
        (dirs, top_r, morph),
        (surface, heights, quarters),
        (&wind, &field, &river),
    )
}

/// The rivers' reader: a water point's river word and the wind its water feels, where a narrower river holds it.
type RiverAt<'a> = dyn Fn(DVec3, (f64, DVec3)) -> Option<([f32; 4], [f32; 3])> + 'a;

/// The wind's reader: a direction's speed and its vector along the sea's plane.
type WindAt<'a> = dyn Fn(DVec3) -> (f64, DVec3) + 'a;
/// The rung's field: the ground's radius at a direction, where it holds one.
type FloorAt<'a> = dyn Fn(DVec3) -> Option<f64> + 'a;

/// [`top_sheet`] on the wind's reader and the rung's field given (the floor where the ground stands under the box).
#[must_use]
fn sheet_on_top(
    body: &BodyDefinition,
    (mesh, shares, ground): (&ChunkMesh, &[u8], &SampleBox),
    positions: &[[f32; 3]],
    (dirs, top_r, morph): (&[DVec3], &[f64], &[f32]),
    (surface, heights, quarters): (&[[u8; 4]], &[f32], &[u8]),
    (wind, field, river): (&WindAt<'_>, &FloorAt<'_>, &RiverAt<'_>),
) -> (SeaSheet, Vec<[u32; 3]>, Vec<u32>) {
    let ladder_radius_m = body.ladder().radius_m();
    let mut sheet = SeaSheet::default();
    let mut ground_tris: Vec<[u32; 3]> = Vec::with_capacity(mesh.triangles.len());
    let mut index: Vec<u32> = vec![u32::MAX; mesh.vertices.len()];
    for t in &mesh.triangles {
        if t.iter().any(|&i| shares[i as usize] == 0) {
            ground_tris.push(*t);
            continue;
        }
        let mut ids = [0u32; 3];
        for (k, &i) in t.iter().enumerate() {
            let g = i as usize;
            if index[g] == u32::MAX {
                index[g] = sheet.vertices.len() as u32;
                let (d, r, m) = (dirs[g], top_r[g], f64::from(morph[g]));
                let wet = shares[g] > 0;
                let floor = if wet {
                    floor_r_m(body, ground, mesh.vertices[g]).or_else(|| field(d))
                } else {
                    Some(r)
                };
                let floor = floor.unwrap_or(r);
                let depth = |water: f64| (water - floor).max(0.0) as f32;
                sheet.vertices.push(positions[g]);
                sheet.radials.push([d.x as f32, d.y as f32, d.z as f32]);
                sheet.morph_m.push(morph[g]);
                sheet.depth_m.push([depth(r), depth(r + m)]);
                let mut paint = surface[g];
                if wet {
                    let rock = floor_rock(ground, mesh.vertices[g]);
                    paint = [rock, rock, 0, 0];
                }
                sheet.floor_surface.push(paint);
                sheet.floor_height_m.push(if wet {
                    (floor - ladder_radius_m) as f32
                } else {
                    heights[g]
                });
                sheet.quarters.push(quarters.get(g).copied().unwrap_or(0));
                let (speed, vector) = wind(d);
                let on_river = if wet { river(d, (speed, vector)) } else { None };
                let wind_here = on_river.map_or(vector.as_vec3().to_array(), |r| r.1);
                sheet
                    .slope_var
                    .push(crate::chunks::cox_munk_slope_var(f64::from(
                        vd_core::glam::Vec3::from_array(wind_here).length(),
                    )));
                sheet.wind.push(wind_here);
                sheet.river.push(on_river.map_or([0.0; 4], |r| r.0));
                sheet.share.push(shares[g]);
            }
            ids[k] = index[g];
        }
        sheet.triangles.push(ids);
    }
    (sheet, ground_tris, index)
}

#[cfg(test)]
mod tests {
    use super::*;
    use vd_seed::bend::Face;
    use vd_terrain::digest::surface_chunk_z;
    use vd_terrain::home::home_planet;
    use vd_terrain::lattice::BOX_EDGE;

    /// ★ A COLUMN'S SIDE (ruling B158, W18's rule): over two gap steps from its level the box's ground decides; nearer, the
    /// rung's field (the true ground), or the box's own word where the field holds no row; a ground under or over the
    /// whole box decides by the box's edge where the level stands two steps clear of it.
    #[test]
    fn a_columns_side_is_its_own_word() {
        let (step, level) = (128.0, 6_345_330.0);
        let none = || None;
        let under = |g: f64| move || Some(g);
        // Far from the level: the box's ground alone (the field is never read).
        let unread = || -> Option<f64> { panic!("the field is read only near the level") };
        assert!(column_under(
            ColumnGround::At(level - 300.0),
            level,
            step,
            unread
        ));
        assert!(!column_under(
            ColumnGround::At(level + 300.0),
            level,
            step,
            unread
        ));
        // A shelf 40 m deep whose box ground reads 60 m over the level: the field's true ground decides.
        assert!(column_under(
            ColumnGround::At(level + 60.0),
            level,
            step,
            under(level - 40.0)
        ));
        assert!(!column_under(
            ColumnGround::At(level - 60.0),
            level,
            step,
            under(level + 5.0)
        ));
        assert!(column_under(
            ColumnGround::At(level - 60.0),
            level,
            step,
            none
        ));
        assert!(!column_under(
            ColumnGround::At(level + 60.0),
            level,
            step,
            none
        ));
        // The ground under the whole box.
        assert!(column_under(
            ColumnGround::Under(level - 300.0),
            level,
            step,
            unread
        ));
        assert!(column_under(
            ColumnGround::Under(level - 100.0),
            level,
            step,
            under(level - 150.0)
        ));
        assert!(!column_under(
            ColumnGround::Under(level - 100.0),
            level,
            step,
            under(level + 1.0)
        ));
        assert!(column_under(
            ColumnGround::Under(level - 100.0),
            level,
            step,
            none
        ));
        assert!(!column_under(
            ColumnGround::Under(level + 10.0),
            level,
            step,
            none
        ));
        // The ground over the whole box.
        assert!(!column_under(
            ColumnGround::Over(level + 300.0),
            level,
            step,
            unread
        ));
        assert!(column_under(
            ColumnGround::Over(level + 100.0),
            level,
            step,
            under(level - 1.0)
        ));
        assert!(!column_under(
            ColumnGround::Over(level + 100.0),
            level,
            step,
            under(level + 1.0)
        ));
        assert!(!column_under(
            ColumnGround::Over(level + 100.0),
            level,
            step,
            none
        ));
    }

    /// ★ THE SHARE ON A WET COLUMN'S SIDE (ruling B158): on a real piece whose top ties its ground on every cell (the
    /// water's code no lower than the ground's — a shelf shallower than a gap step), the extractor reads every vertex dry
    /// against the ground, and against [`share_box`] it reads the wet columns' crossings wet; the mesh is the same, and a
    /// dry column's share box is its ground.
    #[test]
    fn a_wet_columns_ties_read_wet() {
        let m = home_planet();
        let key = ChunkKey {
            face: Face::PosX,
            rung: 0,
            x: 300,
            y: 700,
            z: surface_chunk_z(&m, Face::PosX, 0, 300, 700),
        };
        let ground = vd_terrain::sample_box(&m, None, key).expect("in the band");
        let top = ground.clone();
        let (mesh, shares) = vd_terrain::extract::extract_top(&top, &ground);
        assert!(!mesh.vertices.is_empty());
        assert!(shares.iter().all(|&s| s == 0), "a tie reads dry");
        // Half the box's columns wet.
        let wet: Vec<bool> = (0..BOX_EDGE * BOX_EDGE)
            .map(|i| column_of(i).0 < 31)
            .collect();
        let share = share_box(&ground, &top, &wet);
        for (i, &w) in wet.iter().enumerate() {
            let (a, b) = column_of(i);
            assert_eq!(
                share.cell(a, b, 10).gap,
                ground.cell(a, b, 10).gap + i8::from(w)
            );
        }
        let (sided, sided_shares) = vd_terrain::extract::extract_top(&top, &share);
        assert_eq!(sided.triangles, mesh.triangles, "the same mesh");
        let wet_vertices = sided_shares.iter().filter(|&&s| s > 0).count();
        assert!(
            wet_vertices > 0 && wet_vertices < sided_shares.len(),
            "{wet_vertices} of {} vertices wet",
            sided_shares.len()
        );
    }

    /// ★ THE TOP'S SPLIT on a real piece of the home planet with a water stated over half its columns: every ground
    /// triangle dry at a vertex at least, every water triangle wet or on the waterline at all three; the sheet's words one a point; a
    /// fully wet point on the water's level and deep over its floor, a dry one at nought with its own paint; each top
    /// vertex's sheet vertex the one that carries its share.
    #[test]
    fn the_top_splits_into_dry_ground_and_a_water_sheet_on_its_own_vertices() {
        let m = home_planet();
        let key = ChunkKey {
            face: Face::PosX,
            rung: 0,
            x: 300,
            y: 700,
            z: surface_chunk_z(&m, Face::PosX, 0, 300, 700),
        };
        let ground = vd_terrain::sample_box(&m, None, key).expect("in the band");
        // ONE water over the whole piece, at the median of its columns' ground (a layer's lower corner): the columns whose
        // ground stands under it wet, the rest dry, the shore where the ground crosses it — as the shard's connection
        // search states water (no dry column under a wet neighbour's level).
        let mut tops: Vec<i32> = (0..62)
            .flat_map(|a| (0..62).map(move |b| (a, b)))
            .map(|(a, b)| {
                (-1..62)
                    .rev()
                    .find(|&c| ground.cell(a, b, c).gap < 0)
                    .unwrap_or(-1)
            })
            .collect();
        tops.sort_unstable();
        let layer = tops[tops.len() / 2] + 1;
        let level_steps = m.ladder().corner_radius_steps(key.z * 62 + layer, 0);
        let levels = vec![vd_terrain::lattice::water_level(level_steps); BOX_EDGE * BOX_EDGE];
        let top = vd_terrain::lattice::top_box(&m, &ground, &levels).expect("a wet column");
        let (mesh, shares) = vd_terrain::extract::extract_top(&top, &ground);
        let points: Vec<DVec3> = mesh
            .vertices
            .iter()
            .map(|v| DVec3::from_array(vertex_position_m(&m, &top, *v)))
            .collect();
        let dirs: Vec<DVec3> = points.iter().map(|p| p.normalize()).collect();
        let top_r: Vec<f64> = points.iter().map(|p| p.length()).collect();
        let n = mesh.vertices.len();
        let positions = vec![[0.0f32; 3]; n];
        let (morph, surface, heights, quarters) = (
            vec![0.0f32; n],
            vec![[9u8; 4]; n],
            vec![1.0f32; n],
            vec![0u8; n],
        );
        let wind = |_: DVec3| (5.0, DVec3::X);
        let field = |_: DVec3| None;
        let river = |_: DVec3, _: (f64, DVec3)| None;
        let (sheet, ground_tris, index) = sheet_on_top(
            &m,
            (&mesh, &shares, &ground),
            &positions,
            (&dirs, &top_r, &morph),
            (&surface, &heights, &quarters),
            (&wind, &field, &river),
        );
        assert!(!sheet.triangles.is_empty() & !ground_tris.is_empty());
        assert_eq!(
            ground_tris.len() + sheet.triangles.len(),
            mesh.triangles.len()
        );
        assert!(
            ground_tris
                .iter()
                .all(|t| t.iter().any(|&i| shares[i as usize] == 0))
        );
        let sn = sheet.vertices.len();
        for len in [
            sheet.radials.len(),
            sheet.morph_m.len(),
            sheet.depth_m.len(),
            sheet.floor_surface.len(),
            sheet.floor_height_m.len(),
            sheet.slope_var.len(),
            sheet.wind.len(),
            sheet.quarters.len(),
            sheet.share.len(),
        ] {
            assert_eq!(len, sn);
        }
        assert_eq!(sheet.floor_cut, 0);
        let level_m = level_steps as f64 / 128.0;
        let mut wet = 0;
        for (g, &s) in index.iter().enumerate() {
            if s == u32::MAX {
                continue;
            }
            let s = s as usize;
            assert_eq!(sheet.share[s], shares[g]);
            match shares[g] {
                0 => {
                    assert_eq!(sheet.depth_m[s], [0.0, 0.0]);
                    assert_eq!(sheet.floor_surface[s], [9u8; 4]);
                }
                255 => {
                    assert!(
                        (top_r[g] - level_m).abs() < 0.01,
                        "a wet point off the level"
                    );
                    assert!(sheet.depth_m[s][0] >= 0.0);
                    wet += 1;
                }
                _ => {}
            }
        }
        assert!(wet > 0);
        assert!(
            sheet
                .triangles
                .iter()
                .all(|t| t.iter().all(|&i| sheet.share[i as usize] > 0))
        );
    }
}
