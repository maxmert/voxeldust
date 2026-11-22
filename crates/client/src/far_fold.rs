//! ★ THE FAR SHARES' DRAWING (ruling B247 item 3, *"Build it now"*; B178 Q5's data, SL6 yes; B227 "every rung the same
//! view, only coarser"; B233 "no straight lines between kinds of terrain, on all rungs"). A client holds the node rows only
//! in a square of row tiles round its eye (B28's tile reach), and a far texel spans up to thousands of nodes: before this
//! step a far texel read the four nodes at its corners (`crate::substance::texel_nodes`, at rung 17 four of ~3 800) and,
//! past the square, none — today's paint, so the plants, the soils and the provinces stopped at the square's straight edge
//! seen from orbit. The planet's shard now folds every node's ground once per world version
//! ([`vd_terrain::far_shares`]) and ships the fold after the coast mask; here a far texel's ground is THE AREA MEAN OF THE
//! NODES UNDER IT at the level its span reads, its four cells about its centre bilinear and read across the cube's seams,
//! inside the row square or outside it alike.
//!
//! A texel spanning fewer than [`FOLD_MIN_SPAN`] nodes reads its four nodes as before (the fold at that span); where none of
//! them is held it reads the finest level, so no texel falls back to today's paint.
//!
//! **Example.** From the pinned orbit 6 000 km over the home planet the disc is drawn at rungs 13–15: a rung-13 texel spans
//! 3.9 nodes and reads level 2 (cells of 4 × 4 nodes), a rung-15 texel 15.5 nodes and level 4 — each the mean of the same
//! nodes, so the plants and the soils run on unbroken across where the row square's edge stood.

use std::sync::OnceLock;

use vd_seed::bend::Face;
use vd_terrain::chunk::CHUNK_EDGE;
use vd_terrain::far_shares::{
    COVER, COVER_KINDS, Cell, EXPOSURE, FarShares, LAND, PLANTS, PROVINCE, PROVINCES, ROCK,
};
use vd_terrain::macro_lattice::MacroLattice;
use vd_terrain::strata::Province;
use vd_terrain::substance::{Ground, LIFE_FORMS, MATERIALS, ROCK_MATERIALS};

use crate::artifact_book::ArtifactCache;
use crate::substance::{MATERIAL_STEP, NodeDraw};

/// The texel span, in nodes, from which a texel reads the fold.
pub const FOLD_MIN_SPAN: f64 = 3.0;

/// ★ THE FAR SHARES' RUN CONTROL: `VD_FAR_SHARES=0` draws the far texels from their nodes alone, as before the shares
/// shipped — a bench's control for the pictures' "before" (never the product's).
const FAR_SHARES_ENV: &str = "VD_FAR_SHARES";

/// ★ THE ROCK PLANES' RUN CONTROL (S5): `VD_FAR_ROCK=0` draws a far cell's rock by its provinces' rocks as before S5 — a
/// bench's control for the pictures' "before" (never the product's).
const FAR_ROCK_ENV: &str = "VD_FAR_ROCK";

/// Whether a far cell's rock is its rock planes (the default), else its provinces' rocks ([`FAR_ROCK_ENV`]).
#[must_use]
pub fn far_rock_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var(FAR_ROCK_ENV).is_ok_and(|v| v.trim() == "0"))
}

/// Whether the far texels read the far shares (the default), else their nodes alone ([`FAR_SHARES_ENV`]).
#[must_use]
pub fn far_shares_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var(FAR_SHARES_ENV).is_ok_and(|v| v.trim() == "0"))
}

/// ★ A REALM'S FAR SHARES AS THE DRAWING READS THEM: the cache's fold (`None` before it lands, where none ships, or under
/// the run control), with the drawing's own rock composition of each province.
#[derive(Clone, Copy)]
pub struct Far<'a> {
    shares: &'a FarShares,
    rocks: &'a [[f64; ROCK_MATERIALS]; PROVINCES],
    plants: bool,
}

/// The far shares of `cache`, if any.
#[must_use]
pub fn of(cache: &ArtifactCache) -> Option<Far<'_>> {
    let shares = cache.far_shares().filter(|_| far_shares_on())?;
    Some(Far {
        shares,
        rocks: province_rocks(),
        plants: crate::substance::plants_on(),
    })
}

/// ★ EACH PROVINCE'S ROCKS AS THE DRAWING NAMES THEM — the very node draw a near texel reads (`node_draw` on a land node
/// of the province), so a far texel's rock is the near texels' mean by construction, whatever rule the drawing holds.
fn province_rocks() -> &'static [[f64; ROCK_MATERIALS]; PROVINCES] {
    static ROCKS: OnceLock<[[f64; ROCK_MATERIALS]; PROVINCES]> = OnceLock::new();
    ROCKS.get_or_init(|| {
        let mut out = [[0.0; ROCK_MATERIALS]; PROVINCES];
        for (rock, p) in out.iter_mut().zip(Province::ALL) {
            let node = vd_terrain::substance::Node {
                rise: vd_terrain::substance::Rise::Read,
                u_m_yr: vd_terrain::Gf::ZERO,
                alpha: None,
                degree: None,
                soil_m: None,
                province: p,
                shares: vd_terrain::substance::province_rocks(p),
            };
            if let NodeDraw::Land { rock: r, .. } = crate::substance::node_draw(Ground::Land(node))
            {
                *rock = r;
            }
        }
        out
    })
}

impl Far<'_> {
    /// One cell of weight `w` as weighted node draws: one a province that holds its land (and, where plants grow, one a
    /// province and life form, each carrying the cell's whole plant share), so the draws' sums are the cell's own means —
    /// the land weighted by its share of the cell, the rock by its provinces, the plants by their forms.
    fn cell_draws(&self, cell: &Cell, w: f64, out: &mut Vec<(f64, Option<NodeDraw>)>) {
        let s = |v: u8| f64::from(v) / 255.0;
        let land = s(cell[LAND]);
        if (land <= 0.0) | (w <= 0.0) {
            return;
        }
        let mut cover = [0.0; MATERIALS];
        for (c, v) in cover[ROCK_MATERIALS..]
            .iter_mut()
            .zip(&cell[COVER..COVER + COVER_KINDS])
        {
            *c = s(*v);
        }
        let mut forms = [0.0; LIFE_FORMS];
        if self.plants {
            for (f, v) in forms.iter_mut().zip(&cell[PLANTS..PLANTS + LIFE_FORMS]) {
                *f = s(*v);
            }
        }
        let total: f64 = forms.iter().sum();
        let provinces: f64 = cell[PROVINCE..PROVINCE + PROVINCES]
            .iter()
            .map(|v| s(*v))
            .sum();
        if provinces <= 0.0 {
            return;
        }
        // ★ THE CELL'S ROCK (S5): the mean of its land nodes' rock as the record's outcrop names it under each node's own
        // ground — the rock the near drawing reads pixel by pixel; the province's rocks only where the cell carries none.
        let mut rock = [0.0; ROCK_MATERIALS];
        for (r, v) in rock.iter_mut().zip(&cell[ROCK..ROCK + ROCK_MATERIALS]) {
            *r = s(*v);
        }
        let rocks: f64 = if far_rock_on() {
            rock.iter().sum()
        } else {
            0.0
        };
        for r in &mut rock {
            *r /= rocks.max(f64::MIN_POSITIVE);
        }
        for p in 0..PROVINCES {
            let share = s(cell[PROVINCE + p]) / provinces;
            if share <= 0.0 {
                continue;
            }
            let draw = |plant: f64, form: usize| NodeDraw::Land {
                exposure: s(cell[EXPOSURE]),
                rock: if rocks > 0.0 { rock } else { self.rocks[p] },
                cover,
                plant,
                form: form as u8,
                soil_m: 0.0,
                recharge: 0.0,
                province: p as u8,
            };
            let wp = w * land * share;
            if total <= 0.0 {
                out.push((wp, Some(draw(0.0, 0))));
                continue;
            }
            for (f, v) in forms.iter().enumerate() {
                if *v > 0.0 {
                    out.push((wp * v / total, Some(draw(total, f))));
                }
            }
        }
    }

    /// ★ A FAR TEXEL'S GROUND AS THE FOLD: the texel `(tx, ty)` of the piece `(face, rung, x, y)` reads the level its span
    /// spans (the nearest power of two, within the fold's levels), its four cells about its centre bilinear, through the
    /// cube's seams; `None` for a texel spanning fewer than [`FOLD_MIN_SPAN`] nodes unless `unheld` (none of its four
    /// nodes' rows held: the finest level, the nearest the client can read).
    #[must_use]
    pub fn texel(
        &self,
        lattice: &MacroLattice,
        (face, rung, x, y): (Face, u8, i32, i32),
        (tx, ty): (usize, usize),
        unheld: bool,
    ) -> Option<Vec<(f64, Option<NodeDraw>)>> {
        let edge = CHUNK_EDGE as f64;
        let scale = f64::from(1u32 << rung) / f64::from(lattice.cells_per_node);
        let span = MATERIAL_STEP * scale;
        if (span < FOLD_MIN_SPAN) & !unheld {
            return None;
        }
        let k = (span.log2().round() as i64).clamp(
            i64::from(self.shares.first()),
            i64::from(self.shares.last()),
        ) as u32;
        let cell = f64::from(1u32 << k);
        let at = |c: i32, t: usize| -> (i64, f64) {
            // The texel's centre in nodes from the face's corner, then in level-k cells from the first cell's centre.
            let nodes = (edge * f64::from(c) + MATERIAL_STEP * (t as f64 - 0.5)) * scale;
            let v = nodes / cell - 0.5;
            (v.floor() as i64, v - v.floor())
        };
        let ((ci, fi), (cj, fj)) = (at(x, tx), at(y, ty));
        let mut out = Vec::with_capacity(16);
        for (di, dj, w) in [
            (0, 0, (1.0 - fi) * (1.0 - fj)),
            (1, 0, fi * (1.0 - fj)),
            (0, 1, (1.0 - fi) * fj),
            (1, 1, fi * fj),
        ] {
            if let Some(c) = self.shares.cell_at(lattice, k, face, ci + di, cj + dj) {
                self.cell_draws(c, w, &mut out);
            }
        }
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vd_terrain::far_shares::NodeShares;
    use vd_terrain::substance::SHARE_ONE;

    fn lattice() -> MacroLattice {
        vd_terrain::home::home_moon()
            .macro_lattice()
            .expect("a lattice")
    }

    /// ★ A CELL'S DRAWS SUM TO ITS MEANS: a cell of half land, two provinces and two life forms gives weights summing to
    /// its land share, plant shares summing by form to the cell's, and rock by province; a cell with no land gives none.
    #[test]
    fn a_cells_draws_sum_to_its_means() {
        let rocks = province_rocks();
        let far = Far {
            shares: &FarShares::make([0, 0], 0, &lattice(), &|_| None, 1),
            rocks,
            plants: true,
        };
        let mut cell = [0u8; vd_terrain::far_shares::PLANES];
        cell[LAND] = 128;
        cell[EXPOSURE] = 51;
        cell[PLANTS + 3] = 102;
        cell[PLANTS + 5] = 51;
        cell[PROVINCE] = 191;
        cell[PROVINCE + 1] = 64;
        let mut out = Vec::new();
        far.cell_draws(&cell, 1.0, &mut out);
        assert_eq!(out.len(), 4);
        let weight: f64 = out.iter().map(|(w, _)| w).sum();
        assert!((weight - 128.0 / 255.0).abs() < 1e-12);
        let (mut grass, mut forest, mut basement) = (0.0, 0.0, 0.0);
        for (w, d) in &out {
            let Some(NodeDraw::Land {
                plant,
                form,
                province,
                exposure,
                rock,
                ..
            }) = d
            else {
                panic!("land draws only");
            };
            assert!((exposure - 0.2).abs() < 1e-12);
            match form {
                3 => grass += w * plant,
                5 => forest += w * plant,
                _ => panic!("form {form}"),
            }
            if *province == 0 {
                basement += w;
                assert_eq!(*rock, rocks[0]);
            }
        }
        assert!((grass / weight - 0.4).abs() < 1e-12);
        assert!((forest / weight - 0.2).abs() < 1e-12);
        assert!((basement / weight - 191.0 / 255.0).abs() < 1e-12);
        let mut none = Vec::new();
        far.cell_draws(&[0u8; vd_terrain::far_shares::PLANES], 1.0, &mut none);
        assert!(none.is_empty());
        let bare = Far {
            plants: false,
            ..far
        };
        let mut out = Vec::new();
        bare.cell_draws(&cell, 1.0, &mut out);
        assert_eq!(out.len(), 2, "no plants: a draw a province");
    }

    /// ★ THE TEXEL READS THE LEVEL ITS SPAN SPANS: a near texel reads none (its nodes) unless its nodes are not held, a
    /// rung-13 texel reads level 2 and a rung-15 texel level 4 of a fold whose every land node is one exposure — and both
    /// read that exposure back, the texel's weights summing to one over land.
    #[test]
    fn a_far_texel_reads_the_level_its_span_spans() {
        let lattice = lattice();
        let shares = FarShares::make(
            [0, 0],
            0,
            &lattice,
            &|_| {
                Some(NodeShares {
                    land: true,
                    exposure: SHARE_ONE / 2,
                    province: 1,
                    ..NodeShares::default()
                })
            },
            1,
        );
        let far = Far {
            shares: &shares,
            rocks: province_rocks(),
            plants: true,
        };
        let face = Face::ALL[2];
        // The first rung whose texel spans the fold's least span reads the fold; rung 0's texel reads its nodes.
        let first = (0u8..30)
            .find(|r| {
                MATERIAL_STEP * f64::from(1u32 << r) / f64::from(lattice.cells_per_node)
                    >= FOLD_MIN_SPAN
            })
            .expect("a far rung");
        assert_eq!(far.texel(&lattice, (face, 0, 0, 0), (5, 5), false), None);
        for (rung, held) in [(0, false), (first, true), (first + 2, true)] {
            let draws = far
                .texel(&lattice, (face, rung, 0, 0), (5, 5), !held)
                .expect("a fold");
            let weight: f64 = draws.iter().map(|(w, _)| w).sum();
            assert!((weight - 1.0).abs() < 1e-9, "rung {rung}: {weight}");
            assert!(draws.iter().all(|(_, d)| matches!(
                d,
                Some(NodeDraw::Land { exposure, province: 1, .. }) if (exposure - 128.0 / 255.0).abs() < 1e-12
            )));
        }
    }
}
