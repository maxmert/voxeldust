//! ★ THE STRATIGRAPHIC COLUMN (ruling B232; the design `docs/investigation/2026-11-11/world_move_outcrop_design.md` §2.2, the
//! bench's S0 with its faults cured, `docs/investigation/2026-11-12/s0_column_faults.md`) — the world move's S1 (ruling B258),
//! the bench's form (`vd_bins::solve_copy::Column`) in the game.
//!
//! Per node the cover's base `B` (sixteenths from the ladder radius; zero inherited cover, B232 Q2: it starts at the first
//! ground) and the PRESERVED PACKAGES, oldest first: each a FORMATION of one depositional system — on LAND (the sweep: the
//! rivers' deposit, the lakes' and the closed bodies' fills, [`LAW_LAND`]), in the SEA (law 4 and anything laid under the
//! connected sea, [`LAW_MARINE`]), the craters' ejecta, the talus and the peak law's debris, the ice's till — with its
//! thickness, its first and last pass, the fold bit, and the law's own FIELDS as the thickness-weighted mean of what was laid
//! (the coarse member's share: the channel belt's sand on land, the shoreface's sand by the closure depth in the sea; the
//! evaporite's share where a closed body's air's demand passes its rain). Every ROCK step (the belts' uplift, the sag, the
//! margins, the foredeep, the rebound) moves `B`, and with it the whole column (the packages are thicknesses over `B`). A
//! SURFACE step down cuts the column from its top (a package emptied is gone: Kolmogorov's preserved increments, via Straub
//! et al. 2012); below the last package the cut is basement. A surface step up lays rock: it grows the top formation when the
//! same system lays on it, else begins a new one; rock laid after a cut took a whole package away begins a new formation over
//! that UNCONFORMITY; rock laid on bare basement re-bases `B` to the ground it was laid on. THE SEA FLOOR'S SINK thins the
//! packages in proportion. The fold bit is set on every package standing at a belt node when its belt's window opens. The
//! column never changes the ground: the outcrop rule (S2) reads it.
//!
//! **Example.** A plain's node: the rivers lay 40 m of channel-belt sand and floodplain mud over many passes (one land
//! formation, its sand share the mean of what was laid), then the sea rises over it and law 4 lays 12 m of shoreface sand (a
//! marine formation over it); a later river cuts 15 m: the marine formation goes and 3 m of the land formation with it, and
//! the next river sand laid there begins a new formation over the unconformity.
#![allow(
    clippy::integer_division,
    reason = "the column's thicknesses are whole sixteenths: a cut's share of a formation's passes and the sink's share of each \
              package are exact integer quotients, one answer on every host"
)]

use crate::belts::{BELT_NONE, Belts};
use crate::climate::Climate;
use crate::gf::Gf;
use crate::river::{BELT_OVER_WIDTH_DEN, BELT_OVER_WIDTH_NUM, EARTH_GRAVITY_MM_S2};
use crate::solve::{Basins, MacroSolve, Z_STEPS_PER_M};

/// The settings a package records (three bits): the system that laid it.
pub const SETTING_RIVER: u8 = 0;
pub const SETTING_LAKE: u8 = 1;
pub const SETTING_CLOSED: u8 = 2;
pub const SETTING_SHELF: u8 = 3;
pub const SETTING_DEEP_SEA: u8 = 4;
pub const SETTING_EJECTA: u8 = 5;
pub const SETTING_TALUS: u8 = 6;
pub const SETTING_TILL: u8 = 7;
/// The settings' names, by their code.
pub const SETTING_NAMES: [&str; 8] = [
    "river",
    "lake",
    "closed basin",
    "shelf",
    "deep sea",
    "ejecta",
    "talus",
    "till",
];
/// A package's setting byte: the setting in the low three bits, the fold bit high.
pub const SETTING_MASK: u8 = 0x07;
pub const PACKAGE_FOLDED: u8 = 0x80;
/// The land's and the sea's depositional systems (a formation's system byte).
pub const LAW_LAND: u8 = SETTING_RIVER;
pub const LAW_MARINE: u8 = SETTING_SHELF;
/// The column file's mark for the formations' form ([`Column::to_bytes`]).
pub const COLUMN_FORMATIONS_MAGIC: u32 = u32::from_le_bytes(*b"COL2");

/// ★ THE SHOREFACE'S CLOSURE DEPTH on Earth's open coasts, metres — a NAMED EARTH CALIBRATION, MARKED (Hallermeier 1981's
/// `d_l = 2.28·H_e − 68.5·H_e²/(g·T_e²)` at H_e ≈ 4 m, T_e ≈ 10 s): the shelf formation's sand share is one above it and falls
/// as `d_c/depth` below it; a wave's height scales as `U²/g`, so the depth goes as Earth's gravity over the body's. The body's
/// own wind (the storm waves' climate) is OWED here.
pub const CLOSURE_DEPTH_EARTH_M: f64 = 8.0;

/// ★ THE CHANNEL'S WIDTH LAW's coefficient at Earth's gravity, metres per √(m³/s) (Leopold & Maddock 1953, the game's own width
/// law, `crate::river`: `w = 3.9·√Q`), widened by the gravity as the width law is.
pub const CHANNEL_WIDTH_COEFF: f64 = 3.9;

/// ★ THE COLUMN'S RESOLUTION, sixteenths: a package thinner than half a metre joins the package over it at each pass's end
/// (the sum over `B` kept exactly) — the record's own rounding to whole metres joins such a package the same way, and the sea
/// floor's sink thins every old package by a share a pass, which integer sixteenths would keep forever as dust.
pub const COLUMN_JOIN_UNDER: i32 = 8;

/// One year in seconds (the Julian year).
const YEAR_S: f64 = 31_557_600.0;

/// One preserved package of the column: a formation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Package {
    /// Its thickness, sixteenths of a metre (over the package under it, or over `B`).
    pub thick: i32,
    /// The last pass that laid rock in it, and the first.
    pub age: u16,
    pub first: u16,
    /// The depositional system ([`SETTING_MASK`]) and the fold bit ([`PACKAGE_FOLDED`]).
    pub setting: u8,
    /// The coarse member's share, `0..=255` (the channel belt's or the shoreface's sand), and the evaporite's.
    pub share: u8,
    pub evap: u8,
}

/// The law that laid a surface step's rock, with what its setting's rule reads.
#[derive(Clone, Copy, Debug)]
pub enum Lay<'a> {
    /// A crater's rim and blanket.
    Ejecta,
    /// The talus and the peak law's debris.
    Talus,
    /// The ice.
    Till,
    /// The sweep: the rivers' deposit on open land, the lakes' and the closed bodies' fills.
    Sweep {
        basins: Option<&'a Basins>,
        climate: &'a Climate,
        gravity_mm_s2: u32,
    },
    /// Law 4 on the sea floor.
    Shelf { gravity_mm_s2: u32 },
    /// Law 4's delta tops over the sea's level (B249 item 5): the rivers' delta plain.
    Topset { gravity_mm_s2: u32 },
}

/// The column's readings over the solve.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ColumnReadings {
    /// Lays that began a new formation over an unconformity.
    pub unconformities: u64,
    /// The rock laid by setting (m³), the cover the surface steps cut (m³), the sink's take from the column (m³).
    pub laid_m3: [f64; 8],
    pub cut_m3: f64,
    pub sunk_m3: f64,
    /// Re-basings, merges whose share byte differed, belt nodes folded, packages joined at a pass's end.
    pub rebased: u64,
    pub merged_other_share: u64,
    pub folded_nodes: u64,
    pub joined: u64,
}

/// ★ THE COLUMN'S STATE over the solve.
#[derive(Clone, Debug)]
pub struct Column {
    /// The cover's base, sixteenths from the ladder radius.
    pub base: Vec<i32>,
    /// Each node's packages, oldest first.
    pub stack: Vec<Vec<Package>>,
    /// ★ THE BELTS' WORDS for the record (S2, the design §3.1; the outcrop rule's fold reads them): each node's TECTONIC
    /// rise (the belts' uplift steps alone, no sag, foredeep or rebound), sixteenths — the crust's thickening, which the
    /// fold's shortening reads by Airy —; and, from [`Column::close`], whether a belt holds the node and its distance to its
    /// plate's boundary in metres (`u32::MAX` on a body with one plate).
    pub uplifted: Vec<i32>,
    pub belt: Vec<bool>,
    pub boundary_m: Vec<u32>,
    mark: Vec<i32>,
    /// Each node's top laid since a cut took a whole package away (an unconformity under the next lay: a new formation).
    exposed: Vec<bool>,
    unconformities: u64,
    laid_m3: [Gf; 8],
    cut_m3: Gf,
    sunk_m3: Gf,
    rebased: u64,
    merged_other_share: u64,
    folded_nodes: u64,
    joined: u64,
}

/// A share in `[0, 1]` as a byte, rounded half up (the bench's `round` on a non-negative number).
fn share_byte(x: Gf) -> u8 {
    (x.clamp(Gf::ZERO, Gf::ONE) * Gf::from_i64(255) + Gf::HALF).to_i64_floor() as u8
}

impl Column {
    /// The column over the first ground `z`: every node's base its ground, no package.
    #[must_use]
    pub fn start(z: &[i32]) -> Column {
        Column {
            base: z.to_vec(),
            stack: vec![Vec::new(); z.len()],
            uplifted: vec![0; z.len()],
            belt: Vec::new(),
            boundary_m: Vec::new(),
            mark: z.to_vec(),
            exposed: vec![false; z.len()],
            unconformities: 0,
            laid_m3: [Gf::ZERO; 8],
            cut_m3: Gf::ZERO,
            sunk_m3: Gf::ZERO,
            rebased: 0,
            merged_other_share: 0,
            folded_nodes: 0,
            joined: 0,
        }
    }

    /// ★ THE BELTS' UPLIFT STEP: a rock step ([`Column::rock`]) whose rise is also the node's tectonic rise
    /// ([`Column::uplifted`]).
    pub fn rock_uplift(&mut self, z: &[i32]) {
        for ((u, &m), &h) in self.uplifted.iter_mut().zip(&self.mark).zip(z) {
            *u += h - m;
        }
        self.rock(z);
    }

    /// ★ THE COLUMN CLOSED at the solve's end: which nodes a belt holds, and each node's distance to its plate's boundary
    /// (the first land's), for the record's belt words.
    pub fn close(&mut self, belts: &Belts, boundary_m: &[u32]) {
        self.belt = belts.kind.iter().map(|&k| k != BELT_NONE).collect();
        self.boundary_m = boundary_m.to_vec();
    }

    /// The rock moved since the last step: `B` rides it, and the packages over it.
    pub fn rock(&mut self, z: &[i32]) {
        for ((b, m), &h) in self.base.iter_mut().zip(self.mark.iter_mut()).zip(z) {
            *b += h - *m;
            *m = h;
        }
    }

    /// The depositional system and its fields of the rock `lay` laid at node `i` (the ground before `before`, after
    /// `state.z[i]`): `(system, sand share, evaporite share)`.
    fn setting_of(lay: &Lay<'_>, state: &MacroSolve, i: usize, before: i32) -> (u8, u8, u8) {
        let steps = Gf::from_i32(Z_STEPS_PER_M);
        let earth_g = Gf::from_i64(EARTH_GRAVITY_MM_S2);
        // The sea floor's rock by the depth it was laid at: the shoreface's sand share, falling to the deep sea's mud.
        let shelf = |gravity_mm_s2: u32| -> (u8, u8, u8) {
            let closure = Gf::from_f64(CLOSURE_DEPTH_EARTH_M) * earth_g
                / Gf::from_i64(i64::from(gravity_mm_s2.max(1)));
            let depth = Gf::from_i32(state.sea_z - state.z[i]) / steps;
            (LAW_MARINE, share_byte(closure / depth.greater(closure)), 0)
        };
        // The channel belt's share of the node: the width law at the node's discharge (gravity-scaled), widened to Leopold &
        // Wolman's meander belt of 2.7 widths.
        let belt = |gravity_mm_s2: u32| -> (u8, u8, u8) {
            let q_m3_s = Gf::from_i64(state.discharge[i] as i64)
                / Gf::from_i64(1_000)
                / Gf::from_f64(YEAR_S);
            let width_m = Gf::from_f64(CHANNEL_WIDTH_COEFF)
                * q_m3_s.sqrt()
                * Gf::from_i64(i64::from(gravity_mm_s2))
                / earth_g;
            let widths = Gf::from_i64(BELT_OVER_WIDTH_NUM) / Gf::from_i64(BELT_OVER_WIDTH_DEN);
            let belt = widths * width_m / Gf::from_i64(state.area[i].max(1) as i64).sqrt();
            (LAW_LAND, share_byte(belt), 0)
        };
        match *lay {
            Lay::Ejecta => (SETTING_EJECTA, 0, 0),
            Lay::Talus => (SETTING_TALUS, 0, 0),
            Lay::Till => (SETTING_TILL, 0, 0),
            Lay::Shelf { gravity_mm_s2 } => shelf(gravity_mm_s2),
            Lay::Topset { gravity_mm_s2 } => belt(gravity_mm_s2),
            Lay::Sweep {
                basins,
                climate,
                gravity_mm_s2,
            } => {
                if state.ocean[i] {
                    return shelf(gravity_mm_s2);
                }
                if basins.is_some_and(|b| b.slot[i] != u32::MAX) {
                    // A closed body hands nothing on: evaporite where the air's demand passes the rain.
                    let arid = climate.pet_mm_yr[i] > climate.rain_mm_yr[i];
                    return (LAW_LAND, 0, if arid { 255 } else { 0 });
                }
                if state.z_flood[i] > before {
                    // A lake's mud.
                    return (LAW_LAND, 0, 0);
                }
                belt(gravity_mm_s2)
            }
        }
    }

    /// The ground moved by the surface since the last step: the column cut from its top, or a package laid.
    pub fn surface(&mut self, state: &MacroSolve, pass: usize, lay: &Lay<'_>) {
        let age = pass as u16;
        let steps = Gf::from_i32(Z_STEPS_PER_M);
        for i in 0..state.z.len() {
            let (before, now) = (self.mark[i], state.z[i]);
            if now == before {
                continue;
            }
            self.mark[i] = now;
            let a = Gf::from_i64(state.area[i].max(1) as i64) / steps;
            let stack = &mut self.stack[i];
            if now < before {
                let mut d = before - now;
                while d > 0 {
                    let Some(top) = stack.last_mut() else { break };
                    let t = top.thick.min(d);
                    // A cut takes the formation's youngest rock: its last pass falls with its thickness, by the formation's
                    // own even rate (its age model; a cut inside it a scour, its first pass kept).
                    if t < top.thick {
                        let span = i64::from(top.age - top.first) + 1;
                        let kept = (span * i64::from(top.thick - t) + i64::from(top.thick) / 2)
                            / i64::from(top.thick);
                        top.age = top.first + (kept.max(1) - 1) as u16;
                    }
                    top.thick -= t;
                    d -= t;
                    self.cut_m3 += Gf::from_i32(t) * a;
                    if top.thick == 0 {
                        stack.pop();
                        self.exposed[i] = true;
                    }
                }
                continue;
            }
            let d = now - before;
            if stack.is_empty() {
                self.rebased += u64::from(before < self.base[i]);
                self.base[i] = before;
            }
            let (setting, share, evap) = Self::setting_of(lay, state, i, before);
            self.laid_m3[usize::from(setting)] += Gf::from_i32(d) * a;
            let exposed = std::mem::replace(&mut self.exposed[i], false);
            self.unconformities += u64::from(exposed & !stack.is_empty());
            match stack.last_mut() {
                Some(top) if (top.setting == setting) & !exposed => {
                    let mean = |a: u8, b: u8| {
                        ((i64::from(a) * i64::from(top.thick)
                            + i64::from(b) * i64::from(d)
                            + i64::from(top.thick + d) / 2)
                            / i64::from(top.thick + d)) as u8
                    };
                    self.merged_other_share += u64::from((top.share != share) | (top.evap != evap));
                    let (s, e) = (mean(top.share, share), mean(top.evap, evap));
                    top.share = s;
                    top.evap = e;
                    top.thick += d;
                    top.age = age;
                }
                _ => stack.push(Package {
                    thick: d,
                    age,
                    first: age,
                    setting,
                    share,
                    evap,
                }),
            }
        }
    }

    /// The sea floor's sink since the last step: the floor carries its whole cover down, so its take thins every package in
    /// proportion, any rest from the top.
    pub fn sink(&mut self, state: &MacroSolve) {
        let steps = Gf::from_i32(Z_STEPS_PER_M);
        for i in 0..state.z.len() {
            let (before, now) = (self.mark[i], state.z[i]);
            if now == before {
                continue;
            }
            self.mark[i] = now;
            let a = Gf::from_i64(state.area[i].max(1) as i64) / steps;
            let stack = &mut self.stack[i];
            let mut take = i64::from(before - now);
            assert!(take > 0, "the sink only takes");
            self.sunk_m3 += Gf::from_i64(take) * a;
            let held: i64 = stack.iter().map(|p| i64::from(p.thick)).sum();
            if held > 0 {
                let want = take.min(held);
                let mut given = 0i64;
                for p in stack.iter_mut() {
                    let r = i64::from(p.thick) * want / held;
                    p.thick -= r as i32;
                    given += r;
                }
                let mut left = want - given;
                for p in stack.iter_mut().rev() {
                    let r = left.min(i64::from(p.thick));
                    p.thick -= r as i32;
                    left -= r;
                }
                take -= want;
                stack.retain(|p| p.thick > 0);
            }
            while take > 0 {
                let Some(top) = stack.last_mut() else { break };
                let t = i64::from(top.thick).min(take);
                top.thick -= t as i32;
                take -= t;
                if top.thick == 0 {
                    stack.pop();
                }
            }
        }
    }

    /// The pass's end: each package under [`COLUMN_JOIN_UNDER`] joins the one over it (the top package stays).
    pub fn consolidate(&mut self) {
        for stack in &mut self.stack {
            let len = stack.len();
            if len < 2 {
                continue;
            }
            let (mut carry, mut carry_first, mut kept) = (0i32, u16::MAX, 0usize);
            for k in 0..len {
                let mut p = stack[k];
                p.thick += carry;
                p.first = p.first.min(carry_first);
                carry = 0;
                carry_first = u16::MAX;
                if (p.thick < COLUMN_JOIN_UNDER) & (k + 1 < len) {
                    carry = p.thick;
                    carry_first = p.first;
                    self.joined += 1;
                    continue;
                }
                stack[kept] = p;
                kept += 1;
            }
            stack.truncate(kept);
        }
    }

    /// The belts' windows that open inside `[t0, t1)`: every package standing at such a node is folded.
    pub fn fold(&mut self, belts: &Belts, t0: u64, t1: u64) {
        for (k, stack) in self.stack.iter_mut().enumerate() {
            let s = belts.start_yr[k];
            if (belts.kind[k] != BELT_NONE) & (s >= t0) & (s < t1) {
                self.folded_nodes += 1;
                for p in stack.iter_mut() {
                    p.setting |= PACKAGE_FOLDED;
                }
            }
        }
    }

    /// The column's own check at the end: the nodes whose packages do not sum to their ground over `B`, and the bare nodes
    /// whose ground stands over `B` (both must be nought).
    #[must_use]
    pub fn mismatches(&self) -> (usize, usize) {
        let (mut summed, mut orphan) = (0usize, 0usize);
        for ((b, s), &m) in self.base.iter().zip(&self.stack).zip(&self.mark) {
            if s.is_empty() {
                orphan += usize::from(m > *b);
            } else {
                let top = i64::from(*b) + s.iter().map(|p| i64::from(p.thick)).sum::<i64>();
                summed += usize::from(top != i64::from(m));
            }
        }
        (summed, orphan)
    }

    /// The readings so far.
    #[must_use]
    pub fn readings(&self) -> ColumnReadings {
        ColumnReadings {
            unconformities: self.unconformities,
            laid_m3: self.laid_m3.map(Gf::to_f64),
            cut_m3: self.cut_m3.to_f64(),
            sunk_m3: self.sunk_m3.to_f64(),
            rebased: self.rebased,
            merged_other_share: self.merged_other_share,
            folded_nodes: self.folded_nodes,
            joined: self.joined,
        }
    }

    /// The column as one file: the mark [`COLUMN_FORMATIONS_MAGIC`], `n` (u32), each node's `B` (i32 sixteenths), each node's
    /// package count (u32), then every package oldest first, node by node: its thickness (i32 sixteenths), last pass (u16),
    /// setting byte and share (u8 each); then, in the same order, every package's first pass (u16) and evaporite share (u8).
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let total: usize = self.stack.iter().map(Vec::len).sum();
        let n = self.base.len();
        let mut out = Vec::with_capacity(8 + n * 8 + total * 11);
        out.extend_from_slice(&COLUMN_FORMATIONS_MAGIC.to_le_bytes());
        out.extend_from_slice(&(n as u32).to_le_bytes());
        for b in &self.base {
            out.extend_from_slice(&b.to_le_bytes());
        }
        for s in &self.stack {
            out.extend_from_slice(&(s.len() as u32).to_le_bytes());
        }
        for p in self.stack.iter().flatten() {
            out.extend_from_slice(&p.thick.to_le_bytes());
            out.extend_from_slice(&p.age.to_le_bytes());
            out.push(p.setting);
            out.push(p.share);
        }
        for p in self.stack.iter().flatten() {
            out.extend_from_slice(&p.first.to_le_bytes());
            out.push(p.evap);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A share byte: nought and one at the ends, rounded half up between.
    #[test]
    fn a_share_is_a_byte() {
        assert_eq!(share_byte(Gf::ZERO), 0);
        assert_eq!(share_byte(Gf::ONE), 255);
        assert_eq!(share_byte(Gf::from_i64(3)), 255);
        assert_eq!(share_byte(Gf::from_f64(0.5)), 128);
    }

    /// A rock step moves the base with the ground; consolidation joins a thin package into the one over it, keeping the sum.
    #[test]
    fn the_base_rides_the_rock_and_thin_packages_join() {
        let mut c = Column::start(&[100, 200]);
        c.rock(&[90, 230]);
        assert_eq!(c.base, vec![90, 230]);
        c.stack[0] = vec![
            Package {
                thick: 5,
                age: 1,
                first: 1,
                setting: LAW_LAND,
                share: 0,
                evap: 0,
            },
            Package {
                thick: 40,
                age: 3,
                first: 2,
                setting: LAW_MARINE,
                share: 10,
                evap: 0,
            },
        ];
        c.consolidate();
        assert_eq!(c.stack[0].len(), 1);
        assert_eq!(c.stack[0][0].thick, 45);
        assert_eq!(c.stack[0][0].first, 1);
        assert_eq!(c.readings().joined, 1);
        // The column's file starts with its mark and its node count.
        let bytes = c.to_bytes();
        assert_eq!(&bytes[..4], b"COL2");
        assert_eq!(
            u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
            2
        );
    }
}
