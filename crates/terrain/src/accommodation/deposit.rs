//! ★ THE RIVERS' DEPOSIT (ruling B224 Q9; `docs/investigation/2026-11-10/river_deposit_sources.md`) — the world move's S1
//! (ruling B258), the bench's form (`vd_bins::solve_copy`, ACCOMMODATION_DEPOSIT) under the float fence.
//!
//! The rivers drop the rock they cannot carry. Davy & Lague 2009's erosion–deposition (the bed gains `D = V·Qs/Q`, `V` a
//! settling rate, `Qs` the rock the water carries) in Hergarten 2020's rescaled form (his eq. 34: the cut times `1 + V·A/Q`,
//! so ground that rises evenly wears exactly as the joint law's calibration says, and rock is laid only where the uplift is
//! uneven), on each node's OUTFLOW (Shobe et al. 2017 eq. 30–31: a node never lays more rock than reaches it). Implicit on the
//! sweep's own tree, outlets first, the node's height `x` over its receiver's base solving `x − x₀′ + c′·(x/L)^n = 0` with
//! `x₀′ = x₀ + V·W/(Q + V·a)`, `c′ = c·(Q + V·A)/(Q + V·a)` (`W` the rock reaching it from its donors over the sweep, `a` its
//! area, `A` its drainage area); the donors' rock coupled by Yuan et al. 2019's Gauss–Seidel iterations, each tree until no
//! node's height changes. Only DRY nodes lay rock: the rock reaching a lake or the sea goes on by the game's own walk
//! (`MacroSolve::deposit_basins_grouped`), which receives the NET rock at each dry chain's exit. Laid rock is as hard as its
//! region's own (B224 Q9) and loads the plate at the named sediment density (B224 Q6) — in the air on land, less fresh water's
//! in the lakes the walk fills.
//!
//! **THE PORT.** Every number the bench computed with add, subtract, multiply, divide and the round-to-integral family is the
//! same IEEE operation here; the one change is the height's carried fraction, a 32-bit float on the bench (the fence admits no
//! `f32`), a [`Gf`] here.
//!
//! **Example.** A river leaves a range onto a plain whose ground the belts raised less than the range: on the plain the
//! node's outflow carries more rock than its slope can, `x₀′` lifts its height over its receiver, and the laid rock builds
//! the plain up from its donors' rock, the rest handed on down the chain to the walk at the lake or the sea it ends in.
#![allow(
    clippy::integer_division,
    reason = "the rock is whole sixteenths over a node's area with the remainder carried, and the walk's total over the mouths \
              in proportion: exact integer quotients, one answer on every host"
)]
use std::collections::BTreeMap;

use crate::gf::Gf;
use crate::land::CONTINENTAL_CRUST_DENSITY_KGM3;
use crate::macro_lattice::NO_NODE;
use crate::solve::{
    ACTIVE_FULL, BasinGroups, Basins, DRY, DepositReport, JOINT_K_LP, JOINT_N, JOINT_TOLERANCE_M,
    MacroSolve, SweepReport, Z_STEPS_PER_M, joint_root,
};
use crate::strata::Province;

/// The settling rate `V = 1/ζ`, m/yr: Guerit et al. 2019's median ζ, 17 yr/m, over 68 natural catchment–fan systems read at
/// `n = 2` (NAMED; not yet recomputed at the joint law's `n = 2.2` — their Table DR2 unread).
pub const DEPOSIT_V_M_YR: f64 = 1.0 / 17.0;

/// The laid rock's density, kg/m³ (ruling B224 Q6: the middle of 2 300–2 500, named), and fresh water's.
pub const SEDIMENT_DENSITY_KGM3: f64 = 2_400.0;
pub const FRESH_WATER_DENSITY_KGM3: f64 = 1_000.0;

/// The iterations a tree may take before the sweep stops it and counts it unsettled — a numerical bound read as a finding
/// (an unsettled tree is reported), never a law.
pub const DEPOSIT_ITERATIONS_BOUND: u32 = 64;

/// The rock each mouth handed the sea, and the water that carried it: `(sixteenths·m², m³)`, by mouth node.
pub type MouthsBook = BTreeMap<u32, (u128, Gf)>;

/// One node's state as the deposit's sweep holds it (the game's sweep cell with its area).
#[derive(Clone, Copy, Debug)]
struct DepositCell {
    z: i32,
    z_flood: i32,
    pit: u32,
    ocean: bool,
    receiver: u32,
    chord: u32,
    discharge: u64,
    erodibility_q8: u32,
    active: u32,
    removed: u32,
    pending: i32,
    cut: u32,
    area: u64,
    /// The node's height over its whole sixteenths, carried from sweep to sweep: a deposit under a sixteenth a sweep is
    /// otherwise rounded away every sweep (measured on the wet moon, 2026-11-11: nothing laid net over 1 600 sweeps).
    frac: Gf,
    /// ★ B343's overfill: the room this sweep filled at a lake node the rock overfilled, sixteenths (the lake's laid rock).
    filled: u32,
}

impl DepositCell {
    /// The game's base level: a lake at its flood level, the connected ocean at the sea's level, every other node at its
    /// ground — never under the ground.
    fn base(&self, sea_z: i32) -> i32 {
        let level = if self.pit > 0 {
            self.z_flood
        } else if self.ocean {
            sea_z
        } else {
            DRY
        };
        self.z.max(level)
    }

    fn dry(&self) -> bool {
        !self.ocean & (self.pit == 0)
    }
}

/// The deposit's readings over the solve.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DepositReadings {
    pub sweeps: u64,
    pub trees: u64,
    pub iterations: u64,
    pub max_iterations: u32,
    pub unsettled: u64,
    pub cycled: u64,
    /// Volumes, sixteenths·m²: cut from dry nodes, laid on dry nodes, handed to the walk at the dry chains' exits.
    pub cut: i128,
    pub laid: i128,
    pub exits: i128,
    /// The walk's lake fills (sixteenths, summed over nodes) whose load the named density lightened.
    pub lake_fill: i64,
    /// The rock to the sea the mouths' trace found down the trees, and the walk's own total (sixteenths·m²).
    pub traced: u128,
    pub to_sea: u128,
}

/// One core's share of the deposit's sweep.
struct DepositGroup {
    cells: Vec<DepositCell>,
    report: SweepReport,
    readings: DepositReadings,
    carries: Vec<(u32, i128)>,
}

/// The joint law's words for the deposit's sweep.
struct DepositStep {
    dt_yr: Gf,
    k_lp: Gf,
    basement: Gf,
    n_exp: Gf,
    tolerance: Gf,
    v_m_yr: Gf,
    /// The laid rock's load over the basement's, on land (`ρs/ρc`).
    air_load: Gf,
    /// ★ B343's bench: a lake's rest goes on down its receivers as the dry chain's supply ([`crate::solve::Accommodation::lake_pass`]).
    lake_pass: bool,
    /// ★ B343's second candidate: an overfilled lake node is filled to its level and graded by the law
    /// ([`crate::solve::Accommodation::lake_overfill`]).
    lake_overfill: bool,
    /// The rock laid under fresh water over the basement's load (`(ρs − ρw)/ρc`): a filled room's load.
    lake_load: Gf,
}

/// A 128-bit volume as a fenced number (the conversion IEEE-754 fixes: round to nearest).
fn gf_of_i128(v: i128) -> Gf {
    Gf::from_f64(v as f64)
}

/// Round half away from zero, under the fence (the bench's `f64::round`).
fn round_half_away(x: Gf) -> i32 {
    // Exact at every magnitude: the fraction after truncation is exact (Sterbenz), so the half is compared exactly — where
    // `(x + 0.5).floor()` rounds 0.49999999999999994 up and misreads odd integers past 2⁵².
    let t = x.trunc();
    let f = x - t;
    let r = if f >= Gf::HALF {
        t + Gf::ONE
    } else if f <= -Gf::HALF {
        t - Gf::ONE
    } else {
        t
    };
    r.to_i64_floor() as i32
}

/// A lake node (B343's bench): under its flood level, not the connected ocean.
fn lake(c: &DepositCell) -> bool {
    !c.ocean & (c.pit > 0)
}

/// ★ THE REST A LAKE NODE PASSES ON (B343's bench): the rock reaching it (`inflow`, sixteenths·m²; none where less than none)
/// less its room — its pit over its area, the room the game's walk fills (`MacroSolve`'s `room_dz`).
fn lake_rest(inflow: i128, cell: &DepositCell, orig: &DepositCell) -> i128 {
    let inflow = inflow.max(0);
    let room = i128::from(cell.pit) * i128::from(orig.area);
    inflow - inflow.min(room)
}

/// A node's rock handed on to its receiver: into the dry chain's supply (`next`), or — under B343's bench — into a lake
/// node's inflow (`lake_in`, none where less than none); nothing past the group or into the sea.
fn pass_down(
    cells: &[DepositCell],
    skip: usize,
    lake_pass: bool,
    k: usize,
    out: i128,
    next: &mut [i128],
    lake_in: &mut [i128],
) {
    let r = cells[k].receiver;
    if (r == NO_NODE) || ((r as usize) < skip) {
        return;
    }
    let r = r as usize;
    if cells[r].dry() {
        next[r] += out;
    } else if lake_pass && lake(&cells[r]) {
        lake_in[r] += out.max(0);
    }
}

/// One core's trees swept with the deposit.
#[allow(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "one sweep: the cells, the iterations, the exits, in their order, on the solve's own carries"
)]
fn deposit_group(
    st: &MacroSolve,
    list: &[u32],
    skip: usize,
    local: &[u32],
    active: Option<&[u32]>,
    law: &DepositStep,
    carry: &[i128],
    frac: &[Gf],
) -> DepositGroup {
    let orig: Vec<DepositCell> = list
        .iter()
        .map(|&v| {
            let i = v as usize;
            let r = st.receiver[i];
            DepositCell {
                z: st.z[i],
                z_flood: st.z_flood[i],
                pit: st.pit[i],
                ocean: st.ocean[i],
                receiver: if r == NO_NODE {
                    NO_NODE
                } else {
                    local[r as usize]
                },
                chord: st.chord[i],
                discharge: st.discharge[i],
                erodibility_q8: st.erodibility_q8[i],
                active: active.map_or(ACTIVE_FULL, |a| a[i]),
                removed: st.removed[i],
                pending: st.pending[i],
                cut: st.cut_now[i],
                area: st.area[i].max(1),
                frac: frac[i],
                filled: 0,
            }
        })
        .collect();
    let len = orig.len();
    // Each node's drainage area (its own included) and its tree, outlets first for the tree and leaves first for the area.
    let mut up_area: Vec<Gf> = orig.iter().map(|c| Gf::from_i64(c.area as i64)).collect();
    for k in (skip..len).rev() {
        let r = orig[k].receiver;
        if (r != NO_NODE) && (r as usize >= skip) {
            let add = up_area[k];
            up_area[r as usize] += add;
        }
    }
    let mut tree = vec![u32::MAX; len];
    let mut trees = 0u32;
    for k in skip..len {
        let r = orig[k].receiver;
        tree[k] = if (r != NO_NODE) && (r as usize >= skip) {
            tree[r as usize]
        } else {
            trees += 1;
            trees - 1
        };
    }
    let mut settled = vec![false; trees as usize];
    let mut iterations = vec![0u32; trees as usize];
    let mut cells = orig.clone();
    let mut w_in = vec![0i128; len];
    // The rock two iterations back: an integer fixed point may cycle between two states (each rounds the other's rock),
    // which is read as settled and counted.
    let mut w_back = vec![-1i128; len];
    // ★ B343's overfill: the rock that reached each lake node at the last iteration and the one before (its room decides it).
    let mut lake_w = vec![0i128; len];
    let mut lake_back = vec![-1i128; len];
    let mut report = SweepReport::default();
    let mut readings = DepositReadings::default();
    let steps = Gf::from_i32(Z_STEPS_PER_M);
    let full = Gf::from_i64(i64::from(ACTIVE_FULL));
    let thousand = Gf::from_i64(1_000);
    loop {
        let mut changed = vec![false; trees as usize];
        let mut any = false;
        for (t, s) in settled.iter().enumerate() {
            if !s {
                iterations[t] += 1;
                any = true;
            }
        }
        if !any {
            break;
        }
        for k in skip..len {
            let t = tree[k] as usize;
            if settled[t] {
                continue;
            }
            cells[k] = orig[k];
            let r = cells[k].receiver;
            if r == NO_NODE {
                continue;
            }
            let base = cells[r as usize].base(st.sea_z);
            let cell = &mut cells[k];
            // The game's lake rule (B46 item 2).
            let mut supply = w_in[k];
            if cell.pit > 0 {
                let level = base.max(cell.z);
                cell.z_flood = level;
                cell.pit = (i64::from(level) - i64::from(cell.z)) as u32;
                if cell.pit > 0 {
                    // ★ B343's overfill: more rock reached the node than its room holds — the room is filled to the level
                    // (laid under the lake's water) and the node is dry ground for the law with the rest as its supply.
                    let room = i128::from(cell.pit) * i128::from(cell.area);
                    let inflow = w_in[k] + lake_w[k];
                    if !(law.lake_overfill && (inflow > room)) {
                        continue;
                    }
                    let dz = cell.pit as i32;
                    cell.z = level;
                    cell.pit = 0;
                    cell.filled = dz as u32;
                    cell.pending += round_half_away(Gf::from_i32(-dz) * law.lake_load);
                    supply = inflow - room;
                }
            }
            if cell.active == 0 {
                continue;
            }
            let share = Gf::from_i64(i64::from(cell.active)) / full;
            let q = Gf::from_i64(cell.discharge as i64) / thousand;
            let rock = Gf::from_i64(i64::from(cell.erodibility_q8)) / law.basement;
            let c = law.dt_yr * share * law.k_lp * rock * q;
            let length = Gf::from_i64(i64::from(cell.chord.max(1)));
            let (x0, cp) = if cell.ocean {
                // The connected ocean's nodes cut as the game's, and lay nothing (the sea's own law is law 4's).
                (Gf::from_i32(cell.z - base) / steps, c)
            } else {
                let v = law.v_m_yr * share;
                let a = Gf::from_i64(cell.area as i64);
                let denom = q + v * a;
                let w_m3 = gf_of_i128(supply) / steps;
                (
                    Gf::from_i32(cell.z - base) / steps + v * w_m3 / denom,
                    c * (q + v * up_area[k]) / denom,
                )
            };
            if cell.ocean && (x0 <= Gf::ZERO) {
                continue;
            }
            let x = if (x0 <= Gf::ZERO) | (cp <= Gf::ZERO) {
                x0
            } else {
                joint_root(x0, cp, length, law.n_exp, law.tolerance)
            };
            let exact = Gf::from_i32(base) + x * steps + cell.frac;
            let z_new = exact.to_i64_floor() as i32;
            cell.frac = exact - Gf::from_i32(z_new);
            let cut = cell.z - z_new;
            if cut > 0 {
                cell.z -= cut;
                cell.removed = cell.removed.saturating_add(cut as u32);
                cell.pending = cell.pending.saturating_add(cut);
                // The walk's source: the ocean's cut as the game's; a dry node hands its rock on through `W`.
                cell.cut = if cell.ocean { cut as u32 } else { 0 };
            } else if cut < 0 {
                cell.z -= cut;
                cell.pending += round_half_away(Gf::from_i32(cut) * law.air_load);
                cell.cut = 0;
            } else {
                cell.cut = 0;
            }
        }
        // The rock's way down the dry chains, leaves first: each dry node passes on what reached it and what it cut, less
        // what it laid; at a chain's end (a lake, the sea, a read-only root) the rest is the walk's. ★ Under B343's bench a
        // lake node keeps what its room holds (its pit over its area, the walk's own room) and passes the rest on down its
        // receivers: past the lake it reaches the dry chain below as its supply.
        let mut next = vec![0i128; len];
        let mut lake_in = vec![0i128; len];
        for k in (skip..len).rev() {
            if settled[tree[k] as usize] {
                continue;
            }
            let out = if cells[k].dry() {
                next[k] + i128::from(orig[k].z - cells[k].z) * i128::from(orig[k].area)
            } else if law.lake_pass && lake(&cells[k]) {
                lake_rest(lake_in[k], &cells[k], &orig[k])
            } else {
                continue;
            };
            pass_down(&cells, skip, law.lake_pass, k, out, &mut next, &mut lake_in);
        }
        // A tree settles when the rock reaching each of its nodes is the rock its heights were solved with (Yuan et al.'s
        // fixed point, exact in the integers); a tree no rock moves through settles at its first iteration.
        let mut cycling = vec![true; trees as usize];
        for k in skip..len {
            let t = tree[k] as usize;
            if settled[t] {
                continue;
            }
            if next[k] != w_back[k] {
                cycling[t] = false;
            }
            if next[k] != w_in[k] {
                changed[t] = true;
            }
            w_back[k] = w_in[k];
            w_in[k] = next[k];
            if law.lake_overfill {
                if lake_in[k] != lake_back[k] {
                    cycling[t] = false;
                }
                if lake_in[k] != lake_w[k] {
                    changed[t] = true;
                }
                lake_back[k] = lake_w[k];
                lake_w[k] = lake_in[k];
            }
        }
        for t in 0..trees as usize {
            if settled[t] {
                continue;
            }
            if !changed[t] || cycling[t] || (iterations[t] >= DEPOSIT_ITERATIONS_BOUND) {
                settled[t] = true;
                readings.cycled += u64::from(changed[t] && cycling[t]);
                readings.unsettled += u64::from(changed[t] && !cycling[t]);
            }
        }
    }
    // The exits: each dry chain's end hands its rock to the walk as whole sixteenths over its area, the rest carried to the
    // node's next sweep. Recomputed once on the settled cells.
    let mut flux = vec![0i128; len];
    let mut lake_flux = vec![0i128; len];
    let mut carries = Vec::new();
    for k in (skip..len).rev() {
        let (o, c) = (orig[k], cells[k]);
        let dz = i128::from(o.z - c.z) * i128::from(o.area);
        report.skipped_lake += usize::from(c.pit > 0);
        if o.z > c.z {
            report.lowered += 1;
            report.max_cut = report.max_cut.max(o.z - c.z);
            report.total_cut += (o.z - c.z) as u64;
        }
        if c.dry() {
            if dz > 0 {
                readings.cut += dz;
            } else {
                readings.laid -= dz;
            }
        }
        // ★ B343's bench: a lake node hands the walk what its room holds (the walk fills it from this node) and passes the
        // rest on as the sweep did; where the rest finds no dry chain below (the sea, a root), the walk takes it here too.
        if law.lake_pass && lake(&c) {
            let rest = lake_rest(lake_flux[k], &c, &o);
            let keep = lake_flux[k].max(0) - rest;
            let r = c.receiver;
            let onward = (r != NO_NODE)
                && (r as usize >= skip)
                && (cells[r as usize].dry() || lake(&cells[r as usize]));
            if onward {
                pass_down(&cells, skip, true, k, rest, &mut flux, &mut lake_flux);
            }
            let total = keep + if onward { 0 } else { rest } + carry[list[k] as usize];
            let area = i128::from(o.area);
            let whole = total / area;
            cells[k].cut = u32::try_from(whole).unwrap_or(u32::MAX);
            readings.exits += total;
            carries.push((list[k], total - whole * area));
            continue;
        }
        if !c.dry() {
            continue;
        }
        let out = flux[k] + dz;
        let r = c.receiver;
        if (r != NO_NODE) && (r as usize >= skip) && cells[r as usize].dry() {
            flux[r as usize] += out;
            continue;
        }
        if law.lake_pass && (r != NO_NODE) && (r as usize >= skip) && lake(&cells[r as usize]) {
            // The chain's rock and its end's carried remainder go into the lake; the end keeps no carry.
            lake_flux[r as usize] += out.max(0) + carry[list[k] as usize];
            carries.push((list[k], 0));
            continue;
        }
        let total = out.max(0) + carry[list[k] as usize];
        let area = i128::from(o.area);
        let whole = total / area;
        cells[k].cut = u32::try_from(whole).unwrap_or(u32::MAX);
        readings.exits += total;
        carries.push((list[k], total - whole * area));
    }
    readings.trees = u64::from(trees);
    readings.iterations = iterations.iter().map(|&i| u64::from(i)).sum();
    readings.max_iterations = iterations.iter().copied().max().unwrap_or(0);
    DepositGroup {
        cells,
        report,
        readings,
        carries,
    }
}

/// ★ THE SWEEP WITH THE RIVERS' DEPOSIT: [`MacroSolve::sweep_grouped`]'s capture, deal and gather, the deposit's sweep in
/// place of the joint law's, the game's own walk on the net rock, and the lakes' fills loading the plate at the named sediment
/// density less fresh water's; with a mouths' book, the rock each river hands the sea booked with its water (law 4's source).
#[allow(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "the game's sweep's own steps in their order, with the deposit's own books"
)]
pub fn sweep_depositing(
    state: &mut MacroSolve,
    dt_yr: Gf,
    active: Option<&[u32]>,
    basins: Option<&Basins>,
    groups: &BasinGroups,
    carry: &mut [i128],
    frac: &mut [Gf],
    readings: &mut DepositReadings,
    mouths: Option<&mut MouthsBook>,
    lake_pass: bool,
    lake_overfill: bool,
) -> SweepReport {
    let mut report = SweepReport::default();
    let law = DepositStep {
        dt_yr,
        k_lp: Gf::from_f64(JOINT_K_LP),
        basement: Gf::from_i64(i64::from(Province::CrystallineBasement.erodibility_q8())),
        n_exp: Gf::from_f64(JOINT_N),
        tolerance: Gf::from_f64(JOINT_TOLERANCE_M),
        v_m_yr: Gf::from_f64(DEPOSIT_V_M_YR),
        air_load: Gf::from_f64(SEDIMENT_DENSITY_KGM3)
            / Gf::from_f64(CONTINENTAL_CRUST_DENSITY_KGM3),
        lake_pass: lake_pass | lake_overfill,
        lake_overfill,
        lake_load: (Gf::from_f64(SEDIMENT_DENSITY_KGM3) - Gf::from_f64(FRESH_WATER_DENSITY_KGM3))
            / Gf::from_f64(CONTINENTAL_CRUST_DENSITY_KGM3),
    };
    state.cut_now.iter_mut().for_each(|c| *c = 0);
    if let Some(b) = basins {
        report.drained = state.drain_to_saddles(b);
    }
    let threads = state.cores.threads();
    let st: &MacroSolve = state;
    let carry_in: &[i128] = carry;
    let frac_in: &[Gf] = frac;
    let swept = crate::par::per_range(groups.lists.len(), threads, |r| {
        r.map(|g| {
            deposit_group(
                st,
                &groups.lists[g],
                groups.skip[g],
                &groups.local,
                active,
                &law,
                carry_in,
                frac_in,
            )
        })
        .collect::<Vec<_>>()
    });
    let swept: Vec<DepositGroup> = swept.into_iter().flatten().collect();
    readings.sweeps += 1;
    for part in &swept {
        report.lowered += part.report.lowered;
        report.skipped_lake += part.report.skipped_lake;
        report.max_cut = report.max_cut.max(part.report.max_cut);
        report.total_cut += part.report.total_cut;
        let r = &part.readings;
        readings.trees += r.trees;
        readings.iterations += r.iterations;
        readings.max_iterations = readings.max_iterations.max(r.max_iterations);
        readings.unsettled += r.unsettled;
        readings.cycled += r.cycled;
        readings.cut += r.cut;
        readings.laid += r.laid;
        readings.exits += r.exits;
        for &(node, rest) in &part.carries {
            carry[node as usize] = rest;
        }
    }
    let n = state.node_count();
    let cell = |i: usize| -> Option<&DepositCell> {
        let g = groups.group[i];
        if g == NO_NODE {
            return None;
        }
        Some(&swept[g as usize].cells[groups.local[i] as usize])
    };
    let z: Vec<i32> = (0..n)
        .map(|i| cell(i).map_or(state.z[i], |c| c.z))
        .collect();
    let z_flood: Vec<i32> = (0..n)
        .map(|i| cell(i).map_or(state.z_flood[i], |c| c.z_flood))
        .collect();
    let pit: Vec<u32> = (0..n)
        .map(|i| cell(i).map_or(state.pit[i], |c| c.pit))
        .collect();
    let removed: Vec<u32> = (0..n)
        .map(|i| cell(i).map_or(state.removed[i], |c| c.removed))
        .collect();
    let pending: Vec<i32> = (0..n)
        .map(|i| cell(i).map_or(state.pending[i], |c| c.pending))
        .collect();
    let cut_now: Vec<u32> = (0..n)
        .map(|i| cell(i).map_or(state.cut_now[i], |c| c.cut))
        .collect();
    for (i, f) in frac.iter_mut().enumerate() {
        if let Some(c) = cell(i) {
            *f = c.frac;
        }
    }
    let filled: Vec<u32> = (0..n).map(|i| cell(i).map_or(0, |c| c.filled)).collect();
    drop(swept);
    state.z = z;
    state.z_flood = z_flood;
    state.pit = pit;
    state.removed = removed;
    state.pending = pending;
    state.cut_now = cut_now;
    let laid = std::mem::take(&mut state.laid);
    state.laid = laid
        .iter()
        .zip(&state.cut_now)
        .zip(&filled)
        .map(|((&l, &c), &f)| l.saturating_sub(c).saturating_add(f))
        .collect();
    let before = state.z.clone();
    let deposit = match basins {
        Some(b) => state.deposit_basins_grouped(b, groups),
        None => {
            let (filled, total_fill) = state.deposit();
            DepositReport {
                filled,
                total_fill,
                ..DepositReport::default()
            }
        }
    };
    // The lakes' fills: laid under fresh water, they load the plate at the sediment's density less the water's (B224 Q6);
    // the walk took a whole step of basement's load off each, so the difference is handed back.
    let lake_load = (Gf::from_f64(SEDIMENT_DENSITY_KGM3) - Gf::from_f64(FRESH_WATER_DENSITY_KGM3))
        / Gf::from_f64(CONTINENTAL_CRUST_DENSITY_KGM3);
    for (i, (&now, &was)) in state.z.iter().zip(&before).enumerate() {
        let dz = now - was;
        if dz > 0 {
            state.pending[i] += dz - round_half_away(Gf::from_i32(dz) * lake_load);
            readings.lake_fill += i64::from(dz);
        }
    }
    let laid = std::mem::take(&mut state.laid);
    state.laid = laid
        .iter()
        .zip(state.z.iter().zip(&before))
        .map(|(&l, (&now, &was))| l.saturating_add(now.saturating_sub(was).max(0) as u32))
        .collect();
    if let Some(book) = mouths {
        book_mouths(state, &before, deposit.to_sea, book, readings, dt_yr);
    }
    report.filled = deposit.filled;
    report.total_fill = deposit.total_fill;
    report.rock_to_sea = deposit.to_sea;
    report.rock_over_spill = deposit.over_spill;
    report.rock_dropped = deposit.dropped;
    report.rock_stuck = deposit.stuck;
    report.rock_remainder = deposit.remainder;
    report.rock_refused = deposit.refused;
    report
}

/// ★ THE MOUTHS' BOOK (law 4's source, ruling B224): the rock each river hands the sea this sweep. The game's walk sums it
/// into `to_sea`; the trace follows it again down the trees, leaves first — each node's rock from its donors and its own share
/// for the walk, less the lake room the walk filled at it — to the tree's end on the connected ocean. What the trace cannot
/// see (the rest a full closed body passes on over its saddle) is spread over the traced mouths in proportion, so the book
/// holds the walk's total exactly. ★ WITH ITS WATER: each mouth's discharge at this sweep over the sweep's years is booked
/// beside its rock, so the rock is read against the water that carried it.
pub fn book_mouths(
    state: &MacroSolve,
    before: &[i32],
    to_sea: u128,
    book: &mut MouthsBook,
    readings: &mut DepositReadings,
    dt_yr: Gf,
) {
    let n = state.node_count();
    let mut flux = vec![0u128; n];
    let mut in_order = vec![false; n];
    let mut found: Vec<(u32, u128)> = Vec::new();
    let step = |i: usize, flux: &mut [u128], found: &mut Vec<(u32, u128)>| {
        let a = u128::from(state.area[i].max(1));
        let raised = u128::from((state.z[i] - before[i]).max(0) as u32) * a;
        let f = (flux[i] + u128::from(state.cut_now[i]) * a).saturating_sub(raised);
        let r = state.receiver[i];
        if r != NO_NODE {
            flux[r as usize] += f;
        } else if state.ocean[i] && (f > 0) {
            found.push((i as u32, f));
        }
    };
    for &v in &state.order {
        in_order[v as usize] = true;
        step(v as usize, &mut flux, &mut found);
    }
    for (i, &ordered) in in_order.iter().enumerate() {
        if !ordered && (state.receiver[i] == NO_NODE) {
            step(i, &mut flux, &mut found);
        }
    }
    let traced: u128 = found.iter().map(|&(_, f)| f).sum();
    readings.traced += traced;
    readings.to_sea += to_sea;
    if traced == 0 {
        return;
    }
    // The walk's total over the traced mouths in proportion, the last unit to the largest.
    let mut given = 0u128;
    let mut largest = (0u32, 0u128);
    let thousand = Gf::from_i64(1_000);
    for &(m, f) in &found {
        let share = f * (to_sea / traced) + f * (to_sea % traced) / traced;
        let entry = book.entry(m).or_insert((0, Gf::ZERO));
        entry.0 += share;
        entry.1 += Gf::from_i64(state.discharge[m as usize] as i64) / thousand * dt_yr;
        given += share;
        if f > largest.1 {
            largest = (m, f);
        }
    }
    book.entry(largest.0).or_insert((0, Gf::ZERO)).0 += to_sea - given;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A volume past 2⁶³ converts as IEEE-754 rounds it; rounding half away from zero both ways.
    #[test]
    fn the_deposits_conversions_hold() {
        let big: i128 = 3 * (1i128 << 64);
        assert_eq!(gf_of_i128(big).to_f64(), 3.0 * 18_446_744_073_709_551_616.0);
        assert_eq!(gf_of_i128(-7).to_f64(), -7.0);
        assert_eq!(round_half_away(Gf::from_f64(-1.5)), -2);
        assert_eq!(round_half_away(Gf::from_f64(1.5)), 2);
        assert_eq!(round_half_away(Gf::from_f64(0.49)), 0);
    }

    /// A dry cell's base is its ground; a lake's its flood level; the ocean's the sea's, never under the ground.
    #[test]
    fn a_cells_base_is_the_games() {
        let mut c = DepositCell {
            z: 100,
            z_flood: 150,
            pit: 0,
            ocean: false,
            receiver: NO_NODE,
            chord: 1,
            discharge: 0,
            erodibility_q8: 0,
            active: 0,
            removed: 0,
            pending: 0,
            cut: 0,
            area: 1,
            frac: Gf::ZERO,
            filled: 0,
        };
        assert_eq!(c.base(500), 100);
        assert!(c.dry());
        c.pit = 50;
        assert_eq!(c.base(500), 150);
        assert!(!c.dry());
        c.pit = 0;
        c.ocean = true;
        assert_eq!(c.base(500), 500);
        assert_eq!(c.base(50), 100);
    }
}
