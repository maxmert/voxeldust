//! ★ EACH FINE POINT'S OWN ROCK (the world move's S3; rulings B229 item 1, B232, B259; the design
//! `docs/investigation/2026-11-11/world_move_outcrop_design.md` §4.1 step 6 and §5.1): the 128 m and 16 m solves read the rock
//! at every point from the world's rock record by the outcrop rule ([`crate::structure::outcrop::contacts_at`]) — the
//! formations' contacts as smooth as the drawn ground, the cover's base, the basement under it — in place of the point's 8 km
//! node's province, whose straight edge stepped the heights along the node squares (B229 item 1, measured at 168007|168008).
//!
//! What a solve reads of a point's column, per formation (a PACKAGE: its units lie under the cell, B203's own rule):
//!
//! - **its erodibility**, the harmonic mean of its members' `(T_shale / T)²` by their shares (Sklar & Dietrich 2001's
//!   `K ∝ T⁻²`; Forte et al. 2016, Perne et al. 2017): the coarse member (sandstone) its sand share, the evaporite (salt) its
//!   evaporite share, the fine member (shale) the rest — `T_shale² / Σ sᵣ Tᵣ²`. A formation with neither (lake mud, the
//!   moon's ejecta, talus, till) reads the fine member's: no member rock is named for breccia, scree or till (MARKED, the
//!   formula's own reading);
//! - **its rock family** for the rock law's envelope (B207–B212): the interbedded stack's (the sedimentary family, the
//!   Chuckanut envelope) where it holds sand, the weak and fissile family's (Santa Cruz) where it holds none;
//! - **its interval** (base and top over the sea) and **whether it lies flat**: B206's hold — a formation stronger than the
//!   rock under it stands at Perne's slope under the rock mass's critical slope at its own thickness — only where its fold
//!   bit is clear (the flat-lying stack Perne's law is written for; a folded formation dips).
//!
//! Under the cover's base the basement: basalt where the record's oceanic indicator reads it, granite else (B232 Q7), the
//! crystalline family, massive (no hold of its own).
//!
//! **Example.** A 16 m point on a valley side at 412 m over the sea: the record's contacts there put a sandstone-rich river
//! formation (sand share 0.6) from 380 to 455 m over a shale-rich shelf formation; the point erodes as the river formation's
//! harmonic mean, `9 / (0.6·25 + 0.4·9) = 0.48` of shale's, and stands at most at Perne's slope over the softer shelf rock.

use std::collections::{BTreeMap, BTreeSet};

use super::points::CellId;
use crate::artifact::node_and_fraction;
use crate::artifact::{Artifact, tile_width};
use crate::body::BodyDefinition;
use crate::gf::Gf;
use crate::macro_lattice::MacroLattice;
use crate::strata::{Stratum, tensile_strength_mpa};
use crate::structure::outcrop::BlockContacts;
use crate::structure::{Contacts, NodesField, OutcropLaws, decode_tile};
use crate::units::{LENGTH_BITS, STEPS_PER_M};
use vd_seed::bend::Face;

/// The rock families' indices (`refine::ROCK_FAMILIES`): the weak and fissile, the sedimentary and foliated (the interbedded
/// stack's), the crystalline.
pub const FAMILY_WEAK: u8 = 0;
pub const FAMILY_STACK: u8 = 1;
pub const FAMILY_CRYSTALLINE: u8 = 2;

/// ★ ONE STRETCH OF A POINT'S COLUMN: the top of a run of heights (over the sea, metres) that one rock holds, the rock's
/// erodibility over shale's, its family and whether it lies flat (a formation's fold bit clear; the basement never).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Segment {
    pub top: Gf,
    pub k: Gf,
    pub family: u8,
    pub flat: bool,
}

/// ★ A POINT'S COLUMN, RESOLVED: the outcrop rule's superposition (`Contacts::rock`: the youngest formation whose interval
/// holds a height, the basement under the cover's base or where no interval holds) laid out once as stretches ascending by
/// height, so a solve's read at any height is one binary search — the contacts' ages over a 6 × 6 block run to dozens, and a
/// scan of them at every read of every pass took the 16 m tile thirteen times as long (MEASURED). Over the top stretch a
/// height reads the top stretch's rock.
#[derive(Clone, Debug, PartialEq)]
pub struct PointColumn {
    /// The cover's base over the sea: at and under it, the basement.
    pub cover_base: Gf,
    /// The stretches over the base, ascending; each runs from the one under's top (the first from the base) to its own.
    pub segments: Vec<Segment>,
    pub basement_k: Gf,
}

/// A rock's erodibility over shale's, `(T_shale / T)²`.
fn rock_k(rock: Stratum) -> Gf {
    let ratio = Gf::from_i64(i64::from(tensile_strength_mpa(Stratum::Shale)))
        / Gf::from_i64(i64::from(tensile_strength_mpa(rock)));
    ratio * ratio
}

/// ★ A FORMATION'S ERODIBILITY over shale's: the harmonic mean of its members' `(T_shale / T)²` by their shares —
/// `T_shale² / Σ sᵣ Tᵣ²`, sandstone its sand share, salt its evaporite share, shale the rest (bytes over 255).
#[must_use]
pub fn package_erodibility(share: u8, evap: u8) -> Gf {
    let t = |r: Stratum| i64::from(tensile_strength_mpa(r));
    let (s, e) = (
        i64::from(share),
        i64::from(evap).min(255 - i64::from(share)),
    );
    let f = 255 - s - e;
    let sum = s * t(Stratum::Sandstone).pow(2)
        + e * t(Stratum::Salt).pow(2)
        + f * t(Stratum::Shale).pow(2);
    Gf::from_i64(255 * t(Stratum::Shale).pow(2)) / Gf::from_i64(sum)
}

/// ★ A FORMATION'S ROCK FAMILY: the interbedded stack's where it holds sand, the weak and fissile family's where it holds none.
#[must_use]
pub fn package_family(share: u8) -> u8 {
    if share > 0 { FAMILY_STACK } else { FAMILY_WEAK }
}

impl PointColumn {
    /// The point's column from its contacts, heights over the sea at `sea_m` (the artifact's).
    #[must_use]
    pub fn of(contacts: &Contacts, sea_m: i16) -> PointColumn {
        let m = |w: vd_recipe::Gi| {
            Gf::from_i64(w.raw()) / Gf::from_i64(STEPS_PER_M << LENGTH_BITS)
                - Gf::from_i32(i32::from(sea_m))
        };
        let basement_k = rock_k(if contacts.basalt {
            Stratum::Basalt
        } else {
            Stratum::Granite
        });
        let basement = |top: Gf| Segment {
            top,
            k: basement_k,
            family: FAMILY_CRYSTALLINE,
            flat: false,
        };
        let cover_base = m(contacts.base);
        // The superposition laid out once (`Contacts::stretches`), each stretch its rock's words.
        let mut segments: Vec<Segment> = Vec::new();
        for (top, layer) in contacts.stretches() {
            let seg = match layer {
                None => basement(m(top)),
                Some(l) => Segment {
                    top: m(top),
                    k: package_erodibility(l.share, l.evap),
                    family: package_family(l.share),
                    flat: l.setting & crate::accommodation::column::PACKAGE_FOLDED == 0,
                },
            };
            // One rock over the next stretch's base: one stretch (its thickness is the rock's).
            match segments.last_mut() {
                Some(last)
                    if (last.k == seg.k)
                        & (last.family == seg.family)
                        & (last.flat == seg.flat) =>
                {
                    last.top = seg.top;
                }
                _ => segments.push(seg),
            }
        }
        PointColumn {
            cover_base,
            segments,
            basement_k,
        }
    }

    /// ★ THE STRETCH AT `h` metres over the sea: `None` (the basement) at or under the cover's base; else the stretch whose run
    /// holds it, a height over the top read in the top stretch. Returns its index too.
    #[must_use]
    pub fn at(&self, h: Gf) -> Option<(usize, &Segment)> {
        if h <= self.cover_base || self.segments.is_empty() {
            return None;
        }
        let k = self
            .segments
            .partition_point(|s| s.top < h)
            .min(self.segments.len() - 1);
        Some((k, &self.segments[k]))
    }

    /// The erodibility at `h`, over shale's.
    #[must_use]
    pub fn erodibility_at(&self, h: Gf) -> Gf {
        self.at(h).map_or(self.basement_k, |(_, s)| s.k)
    }

    /// ★ THE ERODIBILITY OVER A WINDOW (ruling B354; B262 item 1, B203's rule): the stretches inside the `w` metres centred on `h`
    /// read as ONE LAYER — their thickness-weighted harmonic mean, `w / Σ tᵢ/kᵢ`, the rate a river cutting steadily through
    /// them sees (each stretch's time ∝ its thickness over its erodibility). The formations a solve cannot resolve: at a window
    /// of nought the stretch at `h` ([`Self::erodibility_at`]).
    #[must_use]
    pub fn erodibility_over(&self, h: Gf, w: Gf) -> Gf {
        if w <= Gf::ZERO {
            return self.erodibility_at(h);
        }
        let (lo, hi) = (h - w * Gf::HALF, h + w * Gf::HALF);
        // The basement under the cover's base, then each stretch from its base to its top (the top stretch to the window's top).
        let mut resist = Gf::ZERO;
        let mut add = |base: Gf, top: Gf, k: Gf| {
            let (a, b) = (base.greater(lo), top.lesser(hi));
            if b > a {
                resist += (b - a) / k;
            }
        };
        add(lo, self.cover_base.lesser(hi), self.basement_k);
        if self.segments.is_empty() {
            add(self.cover_base, hi, self.basement_k);
        }
        let last = self.segments.len().saturating_sub(1);
        let first = self.segments.partition_point(|s| s.top <= lo);
        for (i, s) in self.segments.iter().enumerate().skip(first) {
            let base = if i == 0 {
                self.cover_base
            } else {
                self.segments[i - 1].top
            };
            if base >= hi {
                break;
            }
            let top = if i == last { hi } else { s.top };
            add(base, top, s.k);
        }
        if resist > Gf::ZERO {
            w / resist
        } else {
            self.erodibility_at(h)
        }
    }

    /// ★ THE COLUMN AS THE SOLVE RESOLVES IT (ruling B354; B262 item 1, B203's rule): each run of consecutive stretches thinner than
    /// `w` metres (the level's vertical resolution) one layer of their thickness-weighted harmonic mean, each thicker stretch its
    /// own; as `(top, ln k)` ascending, the first from minus infinity (the basement under the cover's base), the last to plus
    /// infinity.
    #[must_use]
    pub fn resolved_layers(&self, w: Gf) -> Vec<(Gf, Gf)> {
        let inf = Gf::from_f64(1.0e12);
        let n = self.segments.len();
        let mut out: Vec<(Gf, Gf)> =
            vec![(if n == 0 { inf } else { self.cover_base }, self.basement_k)];
        // A run of thin stretches: its base, its resistance Σ t/k and its top.
        let mut run: Option<(Gf, Gf, Gf)> = None;
        let flush = |run: &mut Option<(Gf, Gf, Gf)>, out: &mut Vec<(Gf, Gf)>| {
            if let Some((base, resist, top)) = run.take() {
                out.push((top, (top - base) / resist));
            }
        };
        for (i, s) in self.segments.iter().enumerate() {
            let base = if i == 0 {
                self.cover_base
            } else {
                self.segments[i - 1].top
            };
            let top = if i + 1 == n { inf } else { s.top };
            if top - base < w {
                let r = (top - base) / s.k;
                run = Some(match run {
                    Some((b0, r0, _)) => (b0, r0 + r, top),
                    None => (base, r, top),
                });
            } else {
                flush(&mut run, &mut out);
                out.push((top, s.k));
            }
        }
        flush(&mut run, &mut out);
        // One rock over the next layer's base: one layer.
        let mut merged: Vec<(Gf, Gf)> = Vec::with_capacity(out.len());
        for (top, k) in out {
            match merged.last_mut() {
                Some(last) if last.1 == k => last.0 = top,
                _ => merged.push((top, k)),
            }
        }
        merged
            .into_iter()
            .map(|(top, k)| (top, k.ln_fine()))
            .collect()
    }

    /// The rock family at `h`.
    #[must_use]
    pub fn family_at(&self, h: Gf) -> usize {
        usize::from(self.at(h).map_or(FAMILY_CRYSTALLINE, |(_, s)| s.family))
    }

    /// ★ THE LAYER AT `h` (B195's contour bands, the contact rule's walk): its stretch's erodibility and the erodibility of
    /// the rock under it, its base and top over the sea, and whether it lies flat; the basement reads its own erodibility
    /// twice, from minus infinity to the cover's base, never flat.
    #[must_use]
    pub fn layer(&self, h: Gf) -> (Gf, Gf, Gf, Gf, bool) {
        match self.at(h) {
            None => (
                self.basement_k,
                self.basement_k,
                Gf::from_f64(f64::MIN),
                self.cover_base,
                false,
            ),
            Some((k, s)) => {
                let (base, under) = match k.checked_sub(1) {
                    None => (self.cover_base, self.basement_k),
                    Some(j) => (self.segments[j].top, self.segments[j].k),
                };
                (s.k, under, base, s.top, s.flat)
            }
        }
    }
}

/// ★ EVERY POINT'S COLUMN over a domain's `cells` (cells of `rung`), from the world's rock record: `None` for a world stored
/// without the record (every generator before 30: its fine solves read each point's node province, byte for byte as
/// before), or where a block does not decode or a cell's sixteen nodes hold no column.
#[must_use]
pub fn point_columns(
    body: &BodyDefinition,
    lattice: &MacroLattice,
    artifact: &Artifact,
    rung: u8,
    cells: &[CellId],
) -> Option<Vec<PointColumn>> {
    point_columns_on(body, lattice, artifact, rung, cells, 1)
}

/// ★ [`point_columns`] ON `workers` THREADS (ruling B381, the solve's speed; B64: the same bytes on any number of them): the blocks
/// the cells read built once each in the cells' order, then every cell's column read from its block over the threads (each a pure
/// function of its block and fractions). One thread: the caller's own.
#[must_use]
pub fn point_columns_on(
    body: &BodyDefinition,
    lattice: &MacroLattice,
    artifact: &Artifact,
    rung: u8,
    cells: &[CellId],
    workers: usize,
) -> Option<Vec<PointColumn>> {
    if artifact.structure.is_empty() {
        return None;
    }
    let mut nodes = BTreeSet::new();
    for c in cells {
        let face = Face::from_index(c.face)?;
        let (ni, nj) = lattice.node_of_cell(rung, c.i, c.j);
        nodes.insert(lattice.index(face, ni, nj));
    }
    let field = NodesField::gather(lattice, &nodes, &|f, tx, ty| {
        let face = Face::from_index(f)?;
        let tile = artifact.tile(face, tx, ty);
        let z: Vec<i16> = tile.rows.iter().map(|r| r.z_m).collect();
        let (w, h) = (
            tile_width(lattice.edge, tx) as usize,
            tile_width(lattice.edge, ty) as usize,
        );
        let columns = decode_tile(&tile.structure, &z, w, h)?;
        Some(std::sync::Arc::new((
            tile.rows.iter().map(|r| (r.z_m, r.province)).collect(),
            columns,
        )))
    })?;
    let laws = OutcropLaws::of(body);
    // Every cell whose stencil starts at the same node reads one block (`BlockContacts`): built once, read by thousands.
    let mut blocks: BTreeMap<(u8, i64, i64), Option<BlockContacts<'_>>> = BTreeMap::new();
    let mut reads = Vec::with_capacity(cells.len());
    for c in cells {
        let face = Face::from_index(c.face)?;
        let (ni, ta) = node_and_fraction(lattice, rung, c.i);
        let (nj, tb) = node_and_fraction(lattice, rung, c.j);
        blocks
            .entry((c.face, ni, nj))
            .or_insert_with(|| BlockContacts::of(lattice, &field, face, ni, nj));
        reads.push(((c.face, ni, nj), ta, tb));
    }
    let column = |i: usize| -> Option<PointColumn> {
        let (block, ta, tb) = reads[i];
        let contacts = blocks[&block].as_ref()?.at(&laws, ta, tb)?;
        Some(PointColumn::of(&contacts, artifact.sea_m))
    };
    crate::par::map_shared(reads.len(), workers, column)
        .into_iter()
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gf(v: f64) -> Gf {
        Gf::from_f64(v)
    }

    #[test]
    fn a_formations_erodibility_is_its_members_harmonic_mean() {
        // All shale: shale's own; all sand: (3/5)²; all salt: (3/2)²; half and half: 9 / (½·25 + ½·9).
        assert!((package_erodibility(0, 0).to_f64() - 1.0).abs() < 1e-12);
        assert!((package_erodibility(255, 0).to_f64() - 0.36).abs() < 1e-12);
        assert!((package_erodibility(0, 255).to_f64() - 2.25).abs() < 1e-12);
        let half = package_erodibility(128, 0).to_f64();
        let want = 255.0 * 9.0 / (128.0 * 25.0 + 127.0 * 9.0);
        assert!((half - want).abs() < 1e-12);
        // An evaporite share past what the sand leaves is the rest.
        assert!(
            (package_erodibility(200, 200).to_f64() - package_erodibility(200, 55).to_f64()).abs()
                < 1e-12
        );
        assert_eq!(package_family(0), FAMILY_WEAK);
        assert_eq!(package_family(1), FAMILY_STACK);
    }

    fn column() -> PointColumn {
        // A sandstone-rich formation from 380 to 455 m over a shale formation from 300 to 380 m, the base at 300 m.
        PointColumn {
            cover_base: gf(300.0),
            segments: vec![
                Segment {
                    top: gf(380.0),
                    k: package_erodibility(0, 0),
                    family: FAMILY_WEAK,
                    flat: true,
                },
                Segment {
                    top: gf(455.0),
                    k: package_erodibility(153, 0),
                    family: FAMILY_STACK,
                    flat: true,
                },
            ],
            basement_k: rock_k(Stratum::Granite),
        }
    }

    #[test]
    fn a_point_reads_the_formation_its_height_stands_in() {
        let c = column();
        assert_eq!(c.erodibility_at(gf(400.0)), package_erodibility(153, 0));
        // Over the top: the top formation.
        assert_eq!(c.erodibility_at(gf(900.0)), package_erodibility(153, 0));
        assert_eq!(c.erodibility_at(gf(380.0)), Gf::ONE);
        // At and under the base: granite.
        assert_eq!(c.erodibility_at(gf(300.0)), rock_k(Stratum::Granite));
        assert_eq!(c.family_at(gf(250.0)), usize::from(FAMILY_CRYSTALLINE));
        let (k, under, base, top, flat) = c.layer(gf(420.0));
        assert_eq!(
            (k, under, base, top, flat),
            (
                package_erodibility(153, 0),
                Gf::ONE,
                gf(380.0),
                gf(455.0),
                true
            )
        );
        let (k, under, base, top, _) = c.layer(gf(350.0));
        assert_eq!(
            (k, under, base, top),
            (Gf::ONE, rock_k(Stratum::Granite), gf(300.0), gf(380.0))
        );
        let (k, under, _, top, flat) = c.layer(gf(100.0));
        assert_eq!(
            (k, under, top, flat),
            (
                rock_k(Stratum::Granite),
                rock_k(Stratum::Granite),
                gf(300.0),
                false
            )
        );
    }

    /// ★ THE RESOLVED STRETCHES ARE THE OUTCROP RULE'S SUPERPOSITION: crossing contacts read the younger, a gap reads the
    /// basement, a height over the youngest top reads that top — at every height, against `Contacts::rock`.
    #[test]
    fn the_stretches_read_as_the_contacts_do() {
        use crate::structure::{Layer, PointRock};
        let w = |m: i64| vd_recipe::Gi::new(m * STEPS_PER_M) << LENGTH_BITS;
        let layer = |lower: i64, upper: i64, age: u16, share: u8| Layer {
            lower: w(lower),
            upper: w(upper),
            age,
            first: age,
            setting: 0,
            share,
            evap: 0,
        };
        // Youngest first: a young sheet 120..160 that crosses an older 100..140, a gap 60..80 under an old one 80..100, the
        // base at 40.
        let contacts = Contacts {
            base: w(40),
            basalt: false,
            layers: vec![
                layer(120, 160, 9, 200),
                layer(100, 140, 7, 50),
                layer(80, 100, 5, 0),
                layer(40, 60, 3, 120),
            ],
        };
        let c = PointColumn::of(&contacts, 0);
        for h in 0..200i64 {
            let want = match contacts.rock(w(h)) {
                PointRock::Basement { .. } => rock_k(Stratum::Granite),
                PointRock::Formation(l) => package_erodibility(l.share, l.evap),
            };
            assert_eq!(c.erodibility_at(Gf::from_i64(h)), want, "at {h} m");
        }
    }
}
