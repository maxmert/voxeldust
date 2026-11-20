//! ★ LAW 4, THE SHELF (ruling B224 Q4–Q7; `docs/investigation/2026-11-10/shelf_deposit_sources.md` §2.1, §4.3) — the world
//! move's S1 (ruling B258), the bench's form (`vd_bins::solve_copy`, ACCOMMODATION_SHELF with the sink, the graded front and
//! the storm waves) under the float fence.
//!
//! The rock the rivers hand the sea (the mouths' book the deposit's sweep keeps, [`MouthsBook`]) spreads over the sea floor by
//! slope-driven diffusion, `∂z/∂t = ∇·(D∇z) + q_mouth/A` (Kenyon & Turcotte 1985; Jordan & Flemings 1991). Only the rock laid
//! on the sea floor moves: the bare basement does not diffuse, so a node's outflow runs only while the node holds laid rock —
//! the set of covered blocks found by repeating the solve until it settles. Solved IMPLICITLY once a pass (backward Euler; the
//! front equilibrates within a pass) by conjugate gradients on the coarse level that resolves the law's reach in a pass,
//! `√(D·Δt)`, by eight blocks; each block's change is laid on its 8 km sea nodes toward the smooth floor between the blocks'
//! centres (S0's fault 3) or taken from its cover in proportion. Laid under the sea, the rock loads the plate at the named
//! sediment density less sea water's (Q6); the running sea rises over what it displaces (Q7, measured). The rock is kept: what
//! the sixteenths cannot hold is carried to the next pass's largest source.
//!
//! - **THE GRADED FRONT** (ruling B249 item 5; `docs/investigation/2026-11-13/graded_front.md` §1): the implicit step is solved
//!   with the sea's level as its obstacle (held blocks at the sea, the front graded by the same diffusion), the blocks coupled
//!   by their wet cross-section, a held block's mean at the sea with its nodes on the smooth surface through it, and the rock
//!   past the sea laid as the rivers' delta tops — a fan from each held block's main river at its rivers' graded slope (S0's
//!   ring fill, the bench's earlier form, is not the game's).
//! - **THE STORM WAVES' DIFFUSIVITY** (ruling B250 item 2; B237; `docs/investigation/2026-11-11/storm_waves_sources.md`,
//!   `docs/investigation/2026-11-10/shelf_deposit_sources.md` §2.4; `graded_front.md` §9): the diffusivity is the delta front's
//!   plus the TIME MEAN of Friedrichs & Wright 2004's wave-supported gravity flow over the body's own wave climate,
//!   `D(h) = D_g + ⟨Ri_c²·u_b(h)³/(c_d·s·g)⟩`, with `u_b = π·H/(T·sinh kh)` (linear waves, `ω² = g·k·tanh kh`), `H` broken at
//!   McCowan's `0.78·h`, and each season's `H`, `T` grown by its own wind over its own fetch (the CEM's fetch-limited laws,
//!   USACE 2002 eq. II-2-36) up to Pierson & Moskowitz 1964's fully developed sea. The fetch is walked upwind over the sea's
//!   blocks in the body's 3-D frame and ends where the growth meets the fully developed sea (the law's own end). The seasons'
//!   sixteen winds are the climate's own (each season fully develops its sea, the study's §2.1); no storm list yet (the home
//!   planet is calm by law, B148), no swell, no tides (registered). Read at each climate call; each face's depth the pass's
//!   start (the diffusivity lagged a pass).
//! - **THE SEA FLOOR'S SINK** (ruling B225 Q10 (a); `docs/investigation/2026-11-11/sea_floor_sink_sources.md`): the rock laid
//!   on OCEANIC crust goes down with its floor as the plates renew it, at Parsons' steady rate (Parsons 1982; the destruction
//!   uniform over ages, Becker et al. 2009; the deep sea's exponential record, Peters & Husson 2017): once a pass
//!   `s ← s·exp(−k·φ_oc·Δt)`, `k = 3/t_m` (the mean remaining life of floor chosen by area in the steady triangle of ages,
//!   `t_m/3`), `t_m` the plates' own turnover (the belts' law, no new constant), `φ_oc` the node's oceanic share; rock on
//!   continental crust is kept. The removed rock goes to the mantle (booked), unloading the plate at the sediment's density
//!   less sea water's; the share accreted at the trench is none first (the study's Q2).
//!
//! **THE PORT.** Every number the bench computed with add, subtract, multiply, divide, square root and the round-to-integral
//! family is the same IEEE operation here, in the bench's order (its sums fold from `−0.0` as the standard library's do; its
//! `min`/`max` are written as comparisons with `f64::min`/`max`'s answer for a NaN). What the fence changes: the bench's
//! 32-bit floats (the oceanic share, the sink's carried fraction, the seas' heights and periods) are 64-bit [`Gf`]s, and the
//! fans' distances the lattice's whole-metre chords they were made from; the transcendental functions are written out —
//! `exp` as [`Gf::exp_fine`], `powf` as [`Gf::powf_fine`], `tanh`, `sinh` and `cbrt` from them (`tanh_fenced`, `sinh_fenced`,
//! `cbrt_fenced`), `sin` and `cos` by [`crate::accommodation::sin_series`] on the folded angle, `hypot` as the root of the sum
//! of squares, `powi` as products, and `ln 1.95` as its bits; `f64::round` as `round_half_away`. The conjugate gradients' sums
//! run in one fixed order and their matrix products node by node, and the fans are planned on every core and laid in their
//! order, so the bytes are the same on any number of cores (ruling B64).
//!
//! **Example.** A river hands the sea 40 km³ in a pass at a mouth on a narrow shelf: the block holding the mouth takes the rock
//! as its source, the implicit step spreads it over the blocks around within the law's reach (~330 km on the home planet), the
//! coast's block fills to the sea's level and is held there, and what it cannot hold — `λ`, the rock past the sea — is laid as
//! a delta fan from the river's mouth at the slope its water can carry the load, its plain over the sea staged for
//! [`Shelf::topset`] and its front under the sea laid now.
use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BinaryHeap};
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering as Memory};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, mpsc};

use vd_recipe::Gi;
use vd_recipe::bend::DIR_BITS;

use crate::accommodation::deposit::{DEPOSIT_V_M_YR, MouthsBook, SEDIMENT_DENSITY_KGM3};
use crate::accommodation::sin_series;
use crate::gf::Gf;
use crate::land::{CONTINENTAL_CRUST_DENSITY_KGM3, Land, WATER_DENSITY_KGM3};
use crate::macro_lattice::{MacroLattice, NO_NODE};
use crate::seasons::chain::{CLIMATE_ROWS, SeasonState};
use crate::seasons::grid::ClimateGrid;
use crate::solve::{JOINT_K_LP, JOINT_N, MacroSolve, Z_STEPS_PER_M};
use crate::strata::Province;

/// Friedrichs & Wright 2004's critical Richardson number (the stratified flow's stability, Miles–Howard) and the bed's drag
/// coefficient (Friedrichs 2009's slides, a NAMED Earth calibration).
pub const WAVE_RI_C: f64 = 0.25;
pub const WAVE_BED_DRAG: f64 = 0.003;
/// McCowan 1894's breaking limit, the height over the depth.
pub const WAVE_BREAKING: f64 = 0.78;
/// The von Kármán constant (the neutral log law lifting the 10 m wind to Pierson & Moskowitz's 19.5 m).
const VON_KARMAN: f64 = 0.4;
/// `ln 1.95` (the log law's height ratio, 19.5 m over 10 m) as the bits the host's logarithm gives: a constant stated exactly.
const LN_1_95: Gf = Gf::from_bits(0x3fe5_5edb_b450_a914);

/// The delta front's diffusivity, m²/yr: Kenyon & Turcotte 1985's fits to the Mississippi, Fraser and Rhine deltas, ~10⁴ as
/// quoted by Flemings & Jordan 1990 (ruling B224 Q4: MARKED second-hand until read at first hand).
pub const SHELF_DIFFUSIVITY_M2_YR: f64 = 1.0e4;

/// Numerical bounds, read as findings (each run past them is counted), never laws: the covered set's rounds and the
/// conjugate gradients' steps; the gradients stop at a relative residual of 10⁻¹⁰.
pub const SHELF_ROUNDS_BOUND: u32 = 64;
pub const SHELF_CG_BOUND: u32 = 20_000;
pub const SHELF_CG_TOLERANCE: f64 = 1.0e-10;

/// One year in seconds (the Julian year).
const YEAR_S: f64 = 31_557_600.0;

/// Which of the law's parts run beside the graded front, which always does: the storm waves' diffusivity and the sea floor's
/// sink (the bench compares them; the game runs both).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShelfLaws {
    pub waves: bool,
    pub sink: bool,
}

impl Default for ShelfLaws {
    /// The game's law: both parts on.
    fn default() -> ShelfLaws {
        ShelfLaws {
            waves: true,
            sink: true,
        }
    }
}

/// The shelf's readings over the solve (the caller prints them).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ShelfReadings {
    pub passes: u64,
    /// Rock handed to the sea (m³), laid on the 8 km nodes, taken back from them, laid within 200 m of the sea's level.
    pub supplied: Gf,
    pub laid: Gf,
    pub taken: Gf,
    pub shallow: Gf,
    /// 8 km sea nodes the fill raised over the sea's level (new land), summed over passes.
    pub new_land: u64,
    /// The covered set's rounds and the gradients' steps: summed and at most; runs past their bounds.
    pub rounds: u64,
    pub rounds_max: u32,
    pub cg_steps: u64,
    pub cg_max: u32,
    pub unsettled: u64,
    pub unconverged: u64,
    /// Rock the solve asked of bare blocks (the covered set unsettled at its bound), m³.
    pub created: Gf,
    /// ★ THE SEA'S LEVEL AS THE STEP'S OBSTACLE (B249 item 5): blocks held at the sea's level, summed over the passes; the
    /// rock past it the held blocks laid as the rivers' delta tops (m³); the fans laid, the farthest node a fan reached (m),
    /// and the fans' slopes (min, max, and the sum of slope × volume over the volume, for their mean by rock).
    pub held_blocks: u64,
    pub to_tops: Gf,
    pub fans: u64,
    pub fan_reach_max: Gf,
    pub fan_slope_min: Gf,
    pub fan_slope_max: Gf,
    pub fan_slope_sum: Gf,
    pub fan_volume: Gf,
    /// The highest fan apex over the sea (m).
    pub fan_apex_max: Gf,
    /// ★ THE MOUTHS OVER THE SEA (2026-11-15, `graded_front.md` §10.4): the fans whose mouth node stood over the sea's level,
    /// their rock (m³) and the highest such mouth (m over the sea).
    pub fans_over_sea: u64,
    pub fan_over_sea_volume: Gf,
    pub fan_mouth_over_sea_max: Gf,
    /// The rock of held blocks no river reaches, waiting in their books (m³).
    pub no_river: Gf,
    /// The storm waves' last wave base, the median over the sea's blocks (m).
    pub wave_base_p50: Gf,
    /// ★ THE MOUTHS' ROCK AGAINST THEIR WATER (the graded front's finding): the rock handed the sea at mouths whose
    /// rock-to-water ratio by volume (the book's rock over the water booked with it) passes 10⁻³, 10⁻² and 10⁻¹, and at
    /// mouths with no water (m³); and the rock moved down to the sea's new mouths from mouths the coast left (m³).
    pub load_over: [Gf; 4],
    pub moved_down: Gf,
    /// Rock the sea floor's sink took to the mantle, m³.
    pub sunk: Gf,
    /// The sea's level (sixteenths) at the first and the last pass.
    pub sea_first: Option<i32>,
    pub sea_last: i32,
}

/// One mouth's rock and water at a pass, in its block ([`ShelfPass::mouths`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MouthRock {
    pub block: u32,
    pub mouth: u32,
    /// The rock handed the sea this pass, m³, and the water that carried it, m³ a year over the pass.
    pub rock_m3: Gf,
    pub water_m3_yr: Gf,
}

/// One delta fan a pass laid ([`ShelfPass::fans`]): its apex over the sea (m), its graded slope, its block's rivers' summed
/// discharge (m³/yr) and load (m³/yr), and its volume (m³).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FanRecord {
    pub apex_m: Gf,
    pub slope: Gf,
    pub discharge_m3_yr: Gf,
    pub load_m3_yr: Gf,
    pub volume_m3: Gf,
}

/// One pass's own record ([`Shelf::pass`]), for a caller that reads a pass apart from the sums.
#[derive(Clone, Debug, Default)]
pub struct ShelfPass {
    /// The mouths on the connected ocean that handed the sea rock this pass, by block.
    pub mouths: Vec<MouthRock>,
    /// The delta fans laid, largest first.
    pub fans: Vec<FanRecord>,
    /// The blocks held at the sea's level.
    pub held_blocks: u64,
    /// The fans' plans made again on the laying thread because a fan laid after the plan started touched its ground — the
    /// cores' reading, never the world's: it depends on the planners' timing (the ground laid does not).
    pub fans_planned_again: u64,
}

/// The storm waves' climate at a climate call ([`Shelf::wave_climate`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WaveReadings {
    /// The sea's blocks with a wave climate.
    pub sea_blocks: usize,
    /// The wave base (where `⟨D_w⟩` falls to `D_g`), m: the 10th, 50th, 90th percentile and the most.
    pub wave_base_m: [Gf; 4],
    /// The highest season's sea, m.
    pub highest_sea_m: Gf,
}

/// ★ LAW 4's STATE OVER THE SOLVE: the coarse blocks the step is solved on, the cover that stands, the sink, the mouths' book,
/// the rock carried, the readings, the staged delta plain, the fans' scratches and the storm waves.
pub struct Shelf {
    coarse: MacroLattice,
    parent: Vec<u32>,
    /// Each coarse block's 8 km nodes (`nodes[start[c]..start[c + 1]]`).
    start: Vec<u32>,
    nodes: Vec<u32>,
    /// Each block's four edge neighbours, and the pyramid level of the blocks (`2^level` nodes a side).
    edges: Vec<[u32; 4]>,
    level: u32,
    /// The law's reach in a mean pass, m.
    reach_m: Gf,
    /// ★ THE COVER THAT STANDS (S0's fault 1, 2026-11-12; `docs/investigation/2026-11-12/s0_column_faults.md` §1): the cover's
    /// base per 8 km node (sixteenths from the ladder radius; zero inherited cover, B232 Q2) — it rides every rock step and
    /// re-bases where rock is laid on bare basement, as the column's own `B` — and the ground at the last step. The rock law 4
    /// may move and the sink may carry down is the cover standing over it, `max(0, z − base)`, whatever law laid it.
    base: Vec<i32>,
    mark: Vec<i32>,
    /// The sink: its rate a year (nought: off), each node's oceanic share, and each node's removal under a sixteenth carried
    /// to the next pass.
    sink_per_yr: Gf,
    oceanic: Vec<Gf>,
    sink_frac: Vec<Gf>,
    /// ★ THE MOUTHS' BOOK: the rock each river mouth handed the sea this pass (sixteenths·m², the deposit's sweep books it)
    /// with the water that carried it (m³: each booking sweep's discharge at the mouth over its years).
    pub book: MouthsBook,
    /// The rock carried to the next pass (sixteenths·m²; negative where a pass laid more than it was given).
    carry: Gf,
    pub readings: ShelfReadings,
    /// The pass's rock over the sea's level (node, sixteenths), staged by [`Shelf::pass`] for [`Shelf::topset`], and the
    /// delta fans' scratch (made at the first fan).
    staged: Vec<(u32, i32)>,
    scratch: Option<FanScratch>,
    /// The fans' planners' scratches, one a thread, and each node's neighbours and direction ([`lay_fans`]; made at the first
    /// fan).
    fan_workers: Vec<FanScratch>,
    fan_nbrs: Option<Arc<Vec<[u32; 8]>>>,
    fan_dirs: Option<Arc<Vec<[Gi; 3]>>>,
    /// ★ The storm waves: each block's sixteen seasons' height and period (m, s), read at each climate call, and the body's
    /// gravity (m/s²); `None` while the law is off or no climate was read.
    waves: Option<Vec<[(Gf, Gf); 16]>>,
    wave_on: bool,
    gravity_m_s2: Gf,
}

impl Shelf {
    /// Law 4 over `lattice` for passes of `pass_yr` years (the mean pass), the plates' turnover `t_m_yr` (the belts' law) and
    /// the ground `z` at the start; `None` where the lattice has no coarse level.
    #[must_use]
    pub fn of(
        lattice: &MacroLattice,
        pass_yr: Gf,
        land: &Land,
        t_m_yr: u64,
        z: &[i32],
        laws: ShelfLaws,
    ) -> Option<Shelf> {
        let sink_per_yr = if laws.sink & (t_m_yr > 0) {
            Gf::from_f64(3.0) / Gf::from_f64(t_m_yr as f64)
        } else {
            Gf::ZERO
        };
        let oceanic: Vec<Gf> = land
            .crust
            .iter()
            .map(|&c| Gf::from_i64(i64::from(255 - c)) / Gf::from_i64(255))
            .collect();
        let reach_m = (Gf::from_f64(SHELF_DIFFUSIVITY_M2_YR) * pass_yr).sqrt();
        let mut k = 0u32;
        let mut level = 0u32;
        while let Some(c) = lattice.coarser(level) {
            if Gf::from_f64(c.node_m()) <= reach_m / Gf::from_i64(8) {
                k = level;
            }
            level += 1;
        }
        let coarse = lattice.coarser(k)?;
        let n = lattice.node_count();
        let m = coarse.node_count();
        let parent: Vec<u32> = (0..n as u32)
            .map(|node| {
                let (face, i, j) = lattice.split(node);
                coarse.index(face, i >> k, j >> k)
            })
            .collect();
        let mut count = vec![0u32; m + 1];
        for &c in &parent {
            count[c as usize + 1] += 1;
        }
        for c in 0..m {
            count[c + 1] += count[c];
        }
        let start = count.clone();
        let mut nodes = vec![0u32; n];
        for (node, &c) in parent.iter().enumerate() {
            nodes[count[c as usize] as usize] = node as u32;
            count[c as usize] += 1;
        }
        // The stencil's edge slots: (0, −1), (−1, 0), (1, 0), (0, 1).
        let edges: Vec<[u32; 4]> = (0..m as u32)
            .map(|c| {
                let nb = coarse.neighbours(c);
                [nb[1], nb[3], nb[4], nb[6]]
            })
            .collect();
        Some(Shelf {
            coarse,
            parent,
            start,
            nodes,
            edges,
            level: k,
            reach_m,
            base: z.to_vec(),
            mark: z.to_vec(),
            sink_per_yr,
            oceanic,
            sink_frac: vec![Gf::ZERO; n],
            book: BTreeMap::new(),
            carry: Gf::ZERO,
            readings: ShelfReadings::default(),
            staged: Vec::new(),
            scratch: None,
            fan_workers: Vec::new(),
            fan_nbrs: None,
            fan_dirs: None,
            waves: None,
            wave_on: laws.waves,
            gravity_m_s2: Gf::ZERO,
        })
    }

    /// The law's reach in a mean pass, `√(D·Δt)`, m.
    #[must_use]
    pub fn reach_m(&self) -> Gf {
        self.reach_m
    }

    /// The coarse level the step is solved on.
    #[must_use]
    pub fn coarse(&self) -> &MacroLattice {
        &self.coarse
    }

    /// The cover's base per 8 km node, sixteenths (the column's own `B`).
    #[must_use]
    pub fn base(&self) -> &[i32] {
        &self.base
    }

    /// The rock carried to the next pass, sixteenths·m².
    #[must_use]
    pub fn carry(&self) -> Gf {
        self.carry
    }

    /// The sink's rate, a year (nought: off).
    #[must_use]
    pub fn sink_per_yr(&self) -> Gf {
        self.sink_per_yr
    }

    /// The pass's shelf: the book spread by the law under the sea's level as its obstacle, laid on the 8 km nodes, and the
    /// rock the sea cannot hold laid as the rivers' delta tops — its part under the sea here, its part over the sea staged for
    /// [`Shelf::topset`] (the column reads the two apart: the delta front is the sea's, the delta plain the rivers').
    #[allow(
        clippy::too_many_lines,
        reason = "one law's pass: the blocks, the rounds, the laying, the delta tops, the readings"
    )]
    pub fn pass(&mut self, state: &mut MacroSolve, dt_yr: Gf, threads: usize) -> ShelfPass {
        let steps = Gf::from_i32(Z_STEPS_PER_M);
        let sea = Gf::from_i32(state.sea_z) / steps;
        let dt_one = larger(dt_yr, Gf::ONE);
        let before = state.z.clone();
        let mut log = ShelfPass::default();
        let r = &mut self.readings;
        r.passes += 1;
        r.sea_first.get_or_insert(state.sea_z);
        r.sea_last = state.sea_z;
        let m = self.coarse.node_count();
        // 1. The blocks over the connected ocean: their sea area, mean floor (m over the sea's level) and laid rock (m³).
        let mut area = vec![Gf::ZERO; m];
        let mut z0 = vec![Gf::ZERO; m];
        let mut laid = vec![Gf::ZERO; m];
        for (i, &c) in self.parent.iter().enumerate() {
            if state.ocean[i] {
                let a = of_u64(state.area[i].max(1));
                let c = c as usize;
                area[c] += a;
                z0[c] += (Gf::from_i32(state.z[i]) / steps - sea) * a;
                laid[c] += Gf::from_i32((state.z[i] - self.base[i]).max(0)) / steps * a;
            }
        }
        for c in 0..m {
            if area[c] > Gf::ZERO {
                z0[c] = z0[c] / area[c];
            }
        }
        // 2. The sources: each mouth's book at its block, the carried rock with the largest; each block's mouths, their
        // rock (m³) and the water that carried it (m³/yr over the pass) kept for its delta's top. ★ A MOUTH THE COAST LEFT
        // within the pass (B251's third reading, 2026-11-13): its rock and water follow the river down today's receivers to
        // where it meets the sea now. Where the way meets no sea (a closed body), the book keeps them at the old mouth for a
        // later pass.
        let mut source = vec![Gf::ZERO; m];
        let mut mouths: BTreeMap<u32, Vec<(u32, Gf, Gf)>> = BTreeMap::new();
        let mut kept: MouthsBook = BTreeMap::new();
        let mut moved: MouthsBook = BTreeMap::new();
        let mut moved_down = Gf::ZERO;
        for (&mouth, &(v, w)) in &self.book {
            let mut at = mouth as usize;
            for _ in 0..state.node_count() {
                if state.ocean[at] || (state.receiver[at] == NO_NODE) {
                    break;
                }
                at = state.receiver[at] as usize;
            }
            let at = if state.ocean[at] { at as u32 } else { mouth };
            if at != mouth {
                moved_down += of_u128(v) / steps;
            }
            let e = moved.entry(at).or_insert((0, Gf::ZERO));
            e.0 += v;
            e.1 += w;
        }
        for (&mouth, &(v, w)) in &moved {
            if state.ocean[mouth as usize] {
                let c = self.parent[mouth as usize];
                source[c as usize] += of_u128(v) / steps;
                mouths
                    .entry(c)
                    .or_default()
                    .push((mouth, of_u128(v) / steps, w / dt_one));
            } else {
                kept.insert(mouth, (v, w));
            }
        }
        r.moved_down += moved_down;
        self.book = kept;
        let supplied = sum(source.iter().copied());
        r.supplied += supplied;
        if let Some(big) = (0..m).max_by(|&a, &b| total_cmp(source[a], source[b]).then(b.cmp(&a)))
            && (source[big] + self.carry / steps > Gf::ZERO)
        {
            source[big] += self.carry / steps;
            self.carry = Gf::ZERO;
        }
        // 3. The implicit step, `a·z + Σ κ(z − z_j) = a·z₀ + s`, over the blocks whose rock moves (the covered set by
        // rounds), ★ WITH THE SEA'S LEVEL AS ITS OBSTACLE (ruling B249 item 5; `docs/investigation/2026-11-13/
        // graded_front.md`): no block's floor stands over the sea. A block the free solve would raise over it is HELD at the
        // sea's level (a delta's top stands at the sea, Kenyon & Turcotte 1985's boundary) and the solve repeated, so the
        // front beyond it is graded by the same diffusion from the sea's level; a held block whose own balance would take
        // rock out of it is let go (the primal–dual active set of the obstacle problem). What a held block receives over
        // what fills it to the sea and what it passes on to the front, `λ = a·z₀ + s + Σ κ·z_j ≥ 0`, is the rock the sea
        // cannot hold within the law's reach this pass: the rivers' delta top (step 5).
        let kappa = Gf::from_f64(SHELF_DIFFUSIVITY_M2_YR) * dt_yr;
        let base: Vec<Gf> = (0..m)
            .map(|c| {
                if area[c] > Gf::ZERO {
                    z0[c] - laid[c] / area[c]
                } else {
                    Gf::ZERO
                }
            })
            .collect();
        let mut moving: Vec<bool> = (0..m)
            .map(|c| (laid[c] > Gf::ZERO) | (source[c] > Gf::ZERO))
            .collect();
        let mut z: Vec<Gf> = (0..m)
            .map(|c| {
                if area[c] > Gf::ZERO {
                    z0[c] + source[c] / area[c]
                } else {
                    Gf::ZERO
                }
            })
            .collect();
        // A block that once gave more than it held stays still for the pass (its switches are monotone, so the rounds end):
        // measured on the wet moon, 2026-11-11, blocks switched back and forth to the bound every pass.
        let mut stilled = vec![false; m];
        let mut held = vec![false; m];
        // ★ THE COUPLING BY THE WET CROSS-SECTION (2026-11-13; `docs/investigation/2026-11-13/graded_front.md` §1.3): the flux
        // between two blocks runs through the 8 km node links that cross their shared edge wet on both sides — the
        // diffusion's own finite-volume form on the wet domain, each such link carrying `1/2^k` of a whole wet edge's `κ`.
        let side = Gf::from_i64(i64::from(1u32 << self.level));
        let mut cross = vec![[0u32; 4]; m];
        for (i, &c) in self.parent.iter().enumerate() {
            if !state.ocean[i] {
                continue;
            }
            let ring = state.lattice.neighbours(i as u32);
            for slot in [1usize, 3, 4, 6] {
                let q = ring[slot];
                if (q == NO_NODE) || !state.ocean[q as usize] {
                    continue;
                }
                let d = self.parent[q as usize];
                if d == c {
                    continue;
                }
                if let Some(k) = self.edges[c as usize].iter().position(|&e| e == d) {
                    cross[c as usize][k] += 1;
                }
            }
        }
        // ★ THE STORM WAVES (B250 item 2): each face's diffusivity over the delta front's, `D(h)/D_g`, at the face's depth (the
        // two blocks' mean depth at the pass's start), each block's own wave climate read there and the two averaged. The
        // gain reads only the pass's start, so it is read once a pass for every face the rounds may couple (the bench read it
        // again at each round: the same numbers).
        let gravity = self.gravity_m_s2;
        let edges = &self.edges;
        let gain: Vec<[Gf; 4]> = match self.waves.as_ref() {
            None => vec![[Gf::ONE; 4]; m],
            Some(w) => crate::par::map(m, threads, |c| {
                let mut g = [Gf::ONE; 4];
                if area[c] <= Gf::ZERO {
                    return g;
                }
                for (k, &d) in edges[c].iter().enumerate() {
                    if (d == NO_NODE)
                        || (d as usize <= c)
                        || (area[d as usize] <= Gf::ZERO)
                        || (cross[c][k] == 0)
                    {
                        continue;
                    }
                    g[k] = wave_gain(w, &z0, c, d as usize, gravity);
                }
                g
            }),
        };
        let mut adj: Vec<Vec<(u32, Gf)>> = vec![Vec::new(); m];
        let mut rounds = 0u32;
        let milli = Gf::from_f64(1.0e-3);
        loop {
            rounds += 1;
            // The edges whose upslope block holds laid rock, each once, weighted by their wet cross-section.
            adj.iter_mut().for_each(Vec::clear);
            for c in 0..m {
                if area[c] <= Gf::ZERO {
                    continue;
                }
                for (k, &d) in self.edges[c].iter().enumerate() {
                    if (d == NO_NODE)
                        || (d as usize <= c)
                        || (area[d as usize] <= Gf::ZERO)
                        || (cross[c][k] == 0)
                    {
                        continue;
                    }
                    let d = d as usize;
                    let up = if z[c] >= z[d] { c } else { d };
                    if !moving[up] {
                        continue;
                    }
                    let w = kappa * Gf::from_i64(i64::from(cross[c][k])) / side * gain[c][k];
                    adj[c].push((d as u32, w));
                    adj[d].push((c as u32, w));
                }
            }
            let domain: Vec<u32> = (0..m as u32)
                .filter(|&c| !held[c as usize] && !adj[c as usize].is_empty())
                .collect();
            for c in 0..m {
                if area[c] <= Gf::ZERO {
                    continue;
                }
                if held[c] {
                    z[c] = Gf::ZERO;
                } else if adj[c].is_empty() {
                    z[c] = z0[c] + source[c] / area[c];
                }
            }
            let (cg, converged) = shelf_cg(&domain, &adj, &area, &z0, &source, &mut z, threads);
            r.cg_steps += u64::from(cg);
            r.cg_max = r.cg_max.max(cg);
            r.unconverged += u64::from(!converged);
            // A block that gave more than it held stops giving; a block that received starts to give. A free block over the
            // sea is held at it; a held block whose balance would take rock out is let go.
            let mut changed = false;
            for c in 0..m {
                if area[c] <= Gf::ZERO {
                    continue;
                }
                let rock = (z[c] - base[c]) * area[c];
                let tol = milli * area[c];
                if moving[c] & (rock < -tol) {
                    moving[c] = false;
                    stilled[c] = true;
                    changed = true;
                } else if !moving[c] & !stilled[c] & (rock > tol) {
                    moving[c] = true;
                    changed = true;
                }
                if !held[c] && (z[c] * area[c] > tol) {
                    held[c] = true;
                    changed = true;
                } else if held[c] {
                    let lambda = area[c] * z0[c]
                        + source[c]
                        + sum(adj[c].iter().map(|&(d, w)| w * z[d as usize]));
                    if lambda < -tol {
                        held[c] = false;
                        changed = true;
                    }
                }
            }
            if !changed || (rounds >= SHELF_ROUNDS_BOUND) {
                r.unsettled += u64::from(changed);
                break;
            }
        }
        r.rounds += u64::from(rounds);
        r.rounds_max = r.rounds_max.max(rounds);
        for c in 0..m {
            if held[c] {
                z[c] = Gf::ZERO;
            }
        }
        // Each held block's rock past the sea's level (m³): λ, signed (a held block's last small balance below nought is
        // laid by its own fill, never invented).
        let lambda: Vec<Gf> = (0..m)
            .map(|c| {
                if held[c] {
                    area[c] * z0[c]
                        + source[c]
                        + sum(adj[c].iter().map(|&(d, w)| w * z[d as usize]))
                } else {
                    Gf::ZERO
                }
            })
            .collect();
        // A block left under its basement (an edge whose direction turned in the last round) is raised to it, and the rock
        // that takes is owed by the next pass's largest source (the carry), counted.
        for c in 0..m {
            if (area[c] > Gf::ZERO) & (z[c] < base[c]) {
                let owed = (base[c] - z[c]) * area[c];
                r.created += owed;
                self.carry -= owed * steps;
                z[c] = base[c];
            }
        }
        // 4. Each block's change on its 8 km sea nodes. ★ THE FLOOR THE LAW LEAVES IS SMOOTH (S0's fault 3, 2026-11-12;
        // `docs/investigation/2026-11-12/s0_column_faults.md` §3): the law's reach in a pass (√(D·Δt), ~350 km) is ten blocks,
        // so under it the floor's shorter waves are gone — the rock fills toward the surface the solved block floors make,
        // read BILINEARLY between the blocks' centres (the rebound's smooth read, ruling B37 item 3), each block shifting that
        // surface by one level so it lays or takes exactly its change. A free block's nodes stand under the sea; a HELD
        // block's mean is the sea's level itself, so its nodes follow the same surface through it — the landward ones over
        // the sea, the seaward ones under it, the shoreline where the shifted surface crosses the sea (B249 item 5: never a
        // block filled flat to the sea's level).
        let k = self.level;
        let half = 1i32 << k;
        let span = 2 * half;
        let slot = |si: i32, sj: i32| {
            let r = ((sj + 1) * 3 + (si + 1)) as usize;
            r - usize::from(r > 4)
        };
        // A node's target floor, sixteenths: the solved floors (m over the sea) of its block and the three next to it on its
        // side, by their bilinear weights; a block with no sea, or none at a cube corner, gives its weight to the node's own.
        let coarse = &self.coarse;
        let target = |i: usize, c: usize| -> Gf {
            let (_, ii, jj) = state.lattice.split(i as u32);
            let a = 2 * (ii & (half - 1)) + 1 - half;
            let b = 2 * (jj & (half - 1)) + 1 - half;
            let (di, dj) = (a.signum(), b.signum());
            let (a, b) = (Gf::from_i32(a.abs()), Gf::from_i32(b.abs()));
            let df = Gf::from_i32(span);
            let around = coarse.neighbours(c as u32);
            let mut w_own = (df - a) * (df - b);
            let mut total = Gf::ZERO;
            for (nb, w) in [
                (around[slot(di, 0)], a * (df - b)),
                (around[slot(0, dj)], (df - a) * b),
                (around[slot(di, dj)], a * b),
            ] {
                if (nb != NO_NODE) && (area[nb as usize] > Gf::ZERO) {
                    total += w * z[nb as usize];
                } else {
                    w_own += w;
                }
            }
            total += w_own * z[c];
            (total / (df * df) + sea) * steps
        };
        let mut zn = state.z.clone();
        for c in 0..m {
            if area[c] <= Gf::ZERO {
                continue;
            }
            // A held block lays what fills it to the sea's level in the mean (and a last small negative balance off it).
            let change = ((z[c] - z0[c]) * area[c] + smaller(lambda[c], Gf::ZERO)) * steps; // sixteenths·m²
            let cap = !held[c];
            let block: Vec<usize> = self.nodes[self.start[c] as usize..self.start[c + 1] as usize]
                .iter()
                .map(|&v| v as usize)
                .filter(|&i| state.ocean[i])
                .collect();
            let mut done = Gf::ZERO;
            if change == Gf::ZERO {
                continue;
            }
            // Each node's floor over its target (sixteenths), its area, the cover standing on it and the room under the sea.
            let over: Vec<(Gf, Gf, Gf, Gf)> = block
                .iter()
                .map(|&i| {
                    (
                        Gf::from_i32(state.z[i]) - target(i, c),
                        of_u64(state.area[i].max(1)),
                        Gf::from_i32((state.z[i] - self.base[i]).max(0)),
                        Gf::from_i32((state.sea_z - state.z[i]).max(0)),
                    )
                })
                .collect();
            let wet = sum(over.iter().map(|o| o.1));
            let rise = |delta: Gf, o: Gf, room: Gf| -> Gf {
                let up = positive(delta - o);
                if cap { smaller(up, room) } else { up }
            };
            // The block's one shift, by halving: the rock it lays (`change > 0`, every node filled to the shifted target —
            // a free block's never over the sea) or takes (each node down to it, never under its cover's base) is its change.
            let moved = |delta: Gf| -> Gf {
                sum(over.iter().map(|&(o, a, h, room)| {
                    if change > Gf::ZERO {
                        rise(delta, o, room) * a
                    } else {
                        smaller(positive(o - delta), h) * a
                    }
                }))
            };
            let want = change.abs();
            let (lo0, hi0) = over.iter().fold(
                (Gf::from_f64(f64::MAX), Gf::from_f64(f64::MIN)),
                |(l, h), o| (smaller(l, o.0 - o.2), larger(h, o.0)),
            );
            // Every node of a free block filled to the sea: the most it can lay.
            let full = over
                .iter()
                .fold(Gf::from_f64(f64::MIN), |h, o| larger(h, o.0 + o.3));
            let delta = if (change < Gf::ZERO) && (moved(lo0) <= want) {
                lo0
            } else if (change > Gf::ZERO) && cap && (moved(full) <= want) {
                full
            } else {
                let (mut lo, mut hi) = if change > Gf::ZERO {
                    let top = hi0 + want / wet + Gf::ONE;
                    (
                        smaller(lo0, hi0) - Gf::ONE,
                        if cap { smaller(full, top) } else { top },
                    )
                } else {
                    (lo0 - Gf::ONE, hi0 + Gf::ONE)
                };
                for _ in 0..64 {
                    let mid = Gf::HALF * (lo + hi);
                    let more = if change > Gf::ZERO {
                        moved(mid) < want
                    } else {
                        moved(mid) > want
                    };
                    if more {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                Gf::HALF * (lo + hi)
            };
            for (&i, &(o, a, h, room)) in block.iter().zip(&over) {
                if change > Gf::ZERO {
                    let dz = floor_i32(rise(delta, o, room));
                    if dz >= 1 {
                        zn[i] += dz;
                        done += Gf::from_i32(dz) * a;
                    }
                } else {
                    let take = floor_i32(smaller(positive(o - delta), h));
                    if take > 0 {
                        zn[i] -= take;
                        done -= Gf::from_i32(take) * a;
                    }
                }
            }
            self.carry += change - done;
        }
        // 5. ★ THE DELTA'S TOP, GRADED BY THE RIVERS (ruling B249 item 5): each held block's rock past the sea's level, λ, laid
        // from the block's MAIN RIVER's mouth (the most discharge) as a fan whose surface falls from its apex at the graded
        // slope of the block's rivers together — the slope at which the rivers' law (the joint law with the deposit, the
        // sweep's own: `V·q_s = K_lp·r·Q·(Q + V·A)·S^n`, where a node neither cuts nor lays the load it carries) carries the
        // block's whole load `q_s` with their summed discharge `Q` and area `A` (Swenson et al. 2000's fluvial topset) — over
        // land and sea alike, the largest first. The shoreline is where that surface meets the sea: round about the mouth,
        // never a block's edge. A held block no river reaches (no discharge at its mouths) builds no delta top: its λ waits
        // in its mouth's book for a later pass, counted.
        for (&block, list) in &mouths {
            for &(mouth, v, q) in list {
                let ratio = if q > Gf::ZERO {
                    v / dt_one / q
                } else {
                    Gf::from_f64(f64::INFINITY)
                };
                for (k, bound) in [1.0e-3, 1.0e-2, 1.0e-1].into_iter().enumerate() {
                    if ratio > Gf::from_f64(bound) {
                        r.load_over[k] += v;
                    }
                }
                if q <= Gf::ZERO {
                    r.load_over[3] += v;
                }
                log.mouths.push(MouthRock {
                    block,
                    mouth,
                    rock_m3: v,
                    water_m3_yr: q,
                });
            }
        }
        if lambda.iter().any(|&l| l > Gf::ZERO) {
            let n = state.node_count();
            let mut up: Vec<Gf> = state.area.iter().map(|&a| of_u64(a.max(1))).collect();
            for &v in &state.order {
                let rcv = state.receiver[v as usize];
                if rcv != NO_NODE {
                    let add = up[v as usize];
                    up[rcv as usize] += add;
                }
            }
            let basement = Gf::from_i64(i64::from(Province::CrystallineBasement.erodibility_q8()));
            let v_settle = Gf::from_f64(DEPOSIT_V_M_YR);
            let exponent = Gf::ONE / Gf::from_f64(JOINT_N);
            let mut fans: Vec<Fan> = Vec::new();
            for c in 0..m {
                let l = lambda[c];
                if l <= Gf::ZERO {
                    continue;
                }
                r.to_tops += l;
                let (mut q, mut a_d) = (Gf::ZERO, Gf::ZERO);
                let mut main: Option<(Gf, u32)> = None;
                for &(mouth, _, qm) in mouths.get(&(c as u32)).into_iter().flatten() {
                    q += qm;
                    a_d += up[mouth as usize];
                    if main.is_none_or(|(b, bm)| (qm > b) | ((qm == b) & (mouth < bm))) {
                        main = Some((qm, mouth));
                    }
                }
                let q_s = source[c] / dt_one;
                let slope = main.filter(|_| q > Gf::ZERO).map(|(_, p)| {
                    let rock = Gf::from_i64(i64::from(state.erodibility_q8[p as usize])) / basement;
                    graded_slope(
                        v_settle * q_s
                            / (Gf::from_f64(JOINT_K_LP) * rock * q * (q + v_settle * a_d)),
                        exponent,
                    )
                });
                match (main, slope) {
                    (Some((_, p)), Some(sl)) if (sl > Gf::ZERO) & sl.is_finite() => {
                        fans.push(Fan {
                            volume: l,
                            mouth: p,
                            slope: sl,
                            q,
                            q_s,
                        });
                    }
                    _ => {
                        r.no_river += l;
                        let at = main.map(|(_, p)| p).or_else(|| {
                            self.nodes[self.start[c] as usize..self.start[c + 1] as usize]
                                .iter()
                                .copied()
                                .find(|&v| state.ocean[v as usize])
                        });
                        if let Some(at) = at {
                            self.book.entry(at).or_insert((0, Gf::ZERO)).0 += to_u128(l * steps);
                        } else {
                            self.carry += l * steps;
                        }
                    }
                }
            }
            fans.sort_by(|a, b| total_cmp(b.volume, a.volume).then(a.mouth.cmp(&b.mouth)));
            for f in &fans {
                let over_m = Gf::from_i32(zn[f.mouth as usize] - state.sea_z) / steps;
                if over_m > Gf::ZERO {
                    r.fans_over_sea += 1;
                    r.fan_over_sea_volume += f.volume;
                    r.fan_mouth_over_sea_max = larger(r.fan_mouth_over_sea_max, over_m);
                }
            }
            let scratch = self.scratch.get_or_insert_with(|| FanScratch::of(n));
            let nbrs = self
                .fan_nbrs
                .get_or_insert_with(|| {
                    Arc::new(crate::par::map(n, threads, |i| {
                        state.lattice.neighbours(i as u32)
                    }))
                })
                .clone();
            let dirs = self
                .fan_dirs
                .get_or_insert_with(|| {
                    Arc::new(crate::par::map(n, threads, |i| {
                        state.lattice.direction(i as u32)
                    }))
                })
                .clone();
            let (laid, replanned) = lay_fans(
                &mut zn,
                &state.lattice,
                &state.area,
                &fans,
                Gf::from_i32(state.sea_z),
                scratch,
                &mut self.fan_workers,
                Some(nbrs),
                Some(dirs),
                threads,
            );
            log.fans_planned_again = replanned;
            for (f, &(put, reach, apex)) in fans.iter().zip(&laid) {
                self.carry += f.volume * steps - put;
                log.fans.push(FanRecord {
                    apex_m: apex,
                    slope: f.slope,
                    discharge_m3_yr: f.q,
                    load_m3_yr: f.q_s,
                    volume_m3: f.volume,
                });
                r.fans += 1;
                r.fan_reach_max = larger(r.fan_reach_max, reach);
                r.fan_slope_sum += f.slope * f.volume;
                r.fan_volume += f.volume;
                r.fan_slope_min = if r.fans == 1 {
                    f.slope
                } else {
                    smaller(r.fan_slope_min, f.slope)
                };
                r.fan_slope_max = larger(r.fan_slope_max, f.slope);
                r.fan_apex_max = larger(r.fan_apex_max, apex);
            }
        }
        let held_now = held.iter().filter(|&&h| h).count() as u64;
        r.held_blocks += held_now;
        log.held_blocks = held_now;
        // 6. The pass's change node by node: under the sea it loads the plate at the sediment's density less sea water's (Q6)
        // and is laid now; over the sea (the delta plain) it is staged for [`Shelf::topset`] and loads in the air.
        let load = (Gf::from_f64(SEDIMENT_DENSITY_KGM3) - Gf::from_f64(WATER_DENSITY_KGM3))
            / Gf::from_f64(CONTINENTAL_CRUST_DENSITY_KGM3);
        let shallow = state.sea_z.saturating_sub(200 * Z_STEPS_PER_M);
        self.staged.clear();
        for i in 0..zn.len() {
            let (was, now) = (before[i], zn[i]);
            if now == was {
                continue;
            }
            let a = of_u64(state.area[i].max(1)) / steps;
            if now < was {
                let take = was - now;
                state.z[i] = now;
                state.pending[i] += round_i32(Gf::from_i32(take) * load);
                r.taken += Gf::from_i32(take) * a;
                continue;
            }
            let under = (now.min(state.sea_z.max(was)) - was).max(0);
            let over = now - was - under;
            state.z[i] = was + under;
            state.pending[i] -= round_i32(Gf::from_i32(under) * load);
            r.laid += Gf::from_i32(now - was) * a;
            if now >= shallow {
                r.shallow += Gf::from_i32(now - was) * a;
            }
            if over > 0 {
                self.staged.push((i as u32, over));
                r.new_land += 1;
            }
        }
        // The lays on bare basement re-base the cover there.
        self.surface(&state.z);
        log
    }

    /// ★ THE DELTA PLAIN (B249 item 5): the pass's rock over the sea's level, staged by [`Shelf::pass`], laid — the rivers'
    /// own system, loading the plate in the air.
    pub fn topset(&mut self, state: &mut MacroSolve) {
        let air =
            Gf::from_f64(SEDIMENT_DENSITY_KGM3) / Gf::from_f64(CONTINENTAL_CRUST_DENSITY_KGM3);
        for &(i, over) in &self.staged {
            let i = i as usize;
            state.z[i] += over;
            state.pending[i] -= round_i32(Gf::from_i32(over) * air);
        }
        self.staged.clear();
        self.surface(&state.z);
    }

    /// The ground moved by the surface since the last step: rock laid on bare basement re-bases the cover there (the column's
    /// rule).
    pub fn surface(&mut self, z: &[i32]) {
        for ((b, m), &h) in self.base.iter_mut().zip(self.mark.iter_mut()).zip(z) {
            if (h > *m) & (*m < *b) {
                *b = *m;
            }
            *m = h;
        }
    }

    /// The rock moved since the last step: the base rides it.
    pub fn rock(&mut self, z: &[i32]) {
        for ((b, m), &h) in self.base.iter_mut().zip(self.mark.iter_mut()).zip(z) {
            *b += h - *m;
            *m = h;
        }
    }

    /// ★ THE SEA FLOOR'S SINK, the pass's fifth and last step after [`Shelf::pass`] (apart, so the column reads it alone):
    /// the laid rock on oceanic crust goes down with its floor.
    pub fn sink(&mut self, state: &mut MacroSolve, dt_yr: Gf) {
        let steps = Gf::from_i32(Z_STEPS_PER_M);
        let load = (Gf::from_f64(SEDIMENT_DENSITY_KGM3) - Gf::from_f64(WATER_DENSITY_KGM3))
            / Gf::from_f64(CONTINENTAL_CRUST_DENSITY_KGM3);
        if self.sink_per_yr > Gf::ZERO {
            for i in 0..self.base.len() {
                let (held, share) = ((state.z[i] - self.base[i]).max(0), self.oceanic[i]);
                if (held <= 0) | (share <= Gf::ZERO) {
                    continue;
                }
                let gone = Gf::ONE - (-self.sink_per_yr * share * dt_yr).exp_fine();
                let exact = Gf::from_i32(held) * gone + self.sink_frac[i];
                let take = floor_i32(exact).min(held);
                self.sink_frac[i] = exact - Gf::from_i32(take);
                if take > 0 {
                    state.z[i] -= take;
                    state.pending[i] += round_i32(Gf::from_i32(take) * load);
                    self.readings.sunk += Gf::from_i32(take) / steps * of_u64(state.area[i].max(1));
                }
            }
        }
        self.surface(&state.z);
    }

    /// Each block's sixteen seasons' sea `(height m, period s)` from the last climate call (the comparison's reading); `None`
    /// while the waves are off or no climate was read.
    #[must_use]
    pub fn wave_seas(&self) -> Option<&[[(Gf, Gf); 16]]> {
        self.waves.as_deref()
    }

    /// The laid rock standing at the solve's end on oceanic and on continental crust (by each node's share), m³.
    #[must_use]
    pub fn stock_by_crust(&self, state: &MacroSolve) -> (Gf, Gf) {
        let steps = Gf::from_i32(Z_STEPS_PER_M);
        let (mut oc, mut co) = (Gf::ZERO, Gf::ZERO);
        for (i, &share) in self.oceanic.iter().enumerate() {
            let v = Gf::from_i32((state.z[i] - self.base[i]).max(0)) / steps
                * of_u64(state.area[i].max(1));
            oc += v * share;
            co += v * (Gf::ONE - share);
        }
        (oc, co)
    }

    /// ★ THE WAVE CLIMATE (B250 item 2), read at a climate call: for every block over the connected ocean, each season's sea
    /// from the season's surface wind at the block's climate cell (the cells' law and the heated winds' departures) over
    /// the fetch walked upwind over the sea's blocks along the great circle, in the body's 3-D frame, block by block, to land
    /// or to where the growth meets the fully developed sea. `None` (nothing read) while the waves are off or the climate
    /// holds no season's winds.
    pub fn wave_climate(
        &mut self,
        state: &MacroSolve,
        seasons: &SeasonState,
        gravity_mm_s2: u32,
        radius_m: Gf,
        threads: usize,
    ) -> Option<WaveReadings> {
        if !self.wave_on || seasons.last_season_winds.is_empty() {
            return None;
        }
        let g = Gf::from_i64(i64::from(gravity_mm_s2)) / Gf::from_i64(1_000);
        self.gravity_m_s2 = g;
        let m = self.coarse.node_count();
        let mut wet = vec![false; m];
        for (i, &c) in self.parent.iter().enumerate() {
            wet[c as usize] |= state.ocean[i];
        }
        let grid = ClimateGrid::new(radius_m, CLIMATE_ROWS);
        let winds = &seasons.last_season_winds;
        let step = Gf::from_f64(self.coarse.node_m());
        let coarse = self.coarse;
        let unit = Gf::from_i64(1 << DIR_BITS);
        let seas: Vec<[(Gf, Gf); 16]> = crate::par::map(m, threads, |c| {
            let mut out = [(Gf::ZERO, Gf::ZERO); 16];
            if !wet[c] {
                return out;
            }
            let p = coarse
                .direction(c as u32)
                .map(|v| Gf::from_i64(v.raw()) / unit);
            let cell = grid.cell_at(p);
            let pole = [Gf::ZERO, Gf::ZERO, Gf::ONE];
            let east = cross(pole, p);
            let east = if length(east) > Gf::from_f64(1.0e-9) {
                normalize(east)
            } else {
                [Gf::ONE, Gf::ZERO, Gf::ZERO]
            };
            let north = cross(p, east);
            for (sea, w) in out.iter_mut().zip(winds.iter()) {
                let e = w.cell_east[cell] + w.dep_east[cell];
                let n = w.cell_north[cell] + w.dep_north[cell];
                let u10 = hypot_fenced(e, n);
                if u10 <= Gf::ZERO {
                    continue;
                }
                // Upwind: against the way the wind blows.
                let blow = add(scale(east, e), scale(north, n));
                let up = [(-blow[0]) / u10, (-blow[1]) / u10, (-blow[2]) / u10];
                let (_, _, x_full) = wave_of(u10, Gf::ZERO, g);
                let mut fetch = Gf::ZERO;
                let mut k = 1u32;
                while fetch < x_full {
                    let a = Gf::from_i64(i64::from(k)) * step / radius_m;
                    let q = normalize(add(scale(p, cos_fenced(a)), scale(up, sin_fenced(a))));
                    let b = node_under(&coarse, q) as usize;
                    if !wet[b] {
                        break;
                    }
                    fetch = Gf::from_i64(i64::from(k)) * step;
                    k += 1;
                }
                // Half a block of open water round the block's own centre is its own fetch.
                let (h, t, _) = wave_of(u10, fetch + Gf::HALF * step, g);
                *sea = (h, t);
            }
            out
        });
        // The readings: each block's wave base (where the mean wave diffusivity falls to the delta front's), over the
        // blocks with a sea.
        let with_sea: Vec<&[(Gf, Gf); 16]> = seas
            .iter()
            .filter(|s| s.iter().any(|&(h, _)| h > Gf::ZERO))
            .collect();
        let mut wave_base =
            crate::par::map(with_sea.len(), threads, |k| wave_base_of(with_sea[k], g));
        wave_base.sort_by(|a, b| total_cmp(*a, *b));
        let at = |f: f64| -> Gf {
            let last = Gf::from_i64((wave_base.len().max(1) - 1) as i64);
            let k = (last * Gf::from_f64(f)).to_i64_floor() as usize;
            wave_base.get(k).copied().unwrap_or(Gf::ZERO)
        };
        let readings = WaveReadings {
            sea_blocks: wave_base.len(),
            wave_base_m: [at(0.1), at(0.5), at(0.9), at(1.0)],
            highest_sea_m: seas
                .iter()
                .flat_map(|s| s.iter())
                .map(|&(h, _)| h)
                .fold(Gf::ZERO, larger),
        };
        self.readings.wave_base_p50 = readings.wave_base_m[1];
        self.waves = Some(seas);
        Some(readings)
    }
}

/// A block's wave base: where the time mean of the wave diffusivity over its seasons falls to the delta front's, by halving
/// the depth's logarithm between 1 cm and 2 km; nought where even 1 cm's is under it.
fn wave_base_of(seas: &[(Gf, Gf); 16], g: Gf) -> Gf {
    let d_g = Gf::from_f64(SHELF_DIFFUSIVITY_M2_YR);
    let (mut lo, mut hi) = (Gf::from_f64(0.01), Gf::from_f64(2_000.0));
    if wave_mean_d(seas, lo, g) < d_g {
        return Gf::ZERO;
    }
    for _ in 0..50 {
        let mid = (lo * hi).sqrt();
        if wave_mean_d(seas, mid, g) >= d_g {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// A face's storm-wave gain, `D(h)/D_g` at the two blocks' mean depth at the pass's start, each block's own wave climate read
/// there and the two averaged; one where the face stands at or over the sea.
fn wave_gain(waves: &[[(Gf, Gf); 16]], z0: &[Gf], c: usize, d: usize, g: Gf) -> Gf {
    let h = Gf::from_f64(-0.5) * (z0[c] + z0[d]);
    if h <= Gf::ZERO {
        return Gf::ONE;
    }
    let dw = Gf::HALF * (wave_mean_d(&waves[c], h, g) + wave_mean_d(&waves[d], h, g));
    Gf::ONE + dw / Gf::from_f64(SHELF_DIFFUSIVITY_M2_YR)
}

/// The rivers' graded slope `x^(1/n)` (the joint law with the deposit solved for `S`); nought where `x` is not a positive
/// finite number (the bench's power of nought, of an infinity or of a NaN fails the fan's test the same way).
fn graded_slope(x: Gf, exponent: Gf) -> Gf {
    if (x > Gf::ZERO) & x.is_finite() {
        x.powf_fine(exponent)
    } else {
        Gf::ZERO
    }
}

/// The conjugate gradients for the shelf's implicit step on `domain` (Jacobi-preconditioned; the matrix `a + Σκ` on the
/// diagonal and `−κ` off it, symmetric and positive definite), from `z` as it stands. Returns the steps and whether the
/// residual fell under the tolerance. ★ THE SAME BYTES ON ANY NUMBER OF CORES (B64): the matrix product is computed node by
/// node on the cores (each node's own sum in its adjacency's order), and every inner product is one sum in the domain's
/// order on one thread.
fn shelf_cg(
    domain: &[u32],
    adj: &[Vec<(u32, Gf)>],
    area: &[Gf],
    z0: &[Gf],
    source: &[Gf],
    z: &mut [Gf],
    threads: usize,
) -> (u32, bool) {
    if domain.is_empty() {
        return (0, true);
    }
    let n = domain.len();
    let mut local = vec![u32::MAX; z.len()];
    for (k, &c) in domain.iter().enumerate() {
        local[c as usize] = k as u32;
    }
    let diag: Vec<Gf> = domain
        .iter()
        .map(|&c| area[c as usize] + sum(adj[c as usize].iter().map(|&(_, w)| w)))
        .collect();
    // The neighbours outside the domain hold their own values: on the right-hand side.
    let rhs: Vec<Gf> = domain
        .iter()
        .map(|&c| {
            let c = c as usize;
            area[c] * z0[c]
                + source[c]
                + sum(adj[c]
                    .iter()
                    .filter(|&&(d, _)| local[d as usize] == u32::MAX)
                    .map(|&(d, w)| w * z[d as usize]))
        })
        .collect();
    let apply = |x: &[Gf]| -> Vec<Gf> {
        crate::par::map(n, threads, |k| {
            let c = domain[k] as usize;
            let mut y = diag[k] * x[k];
            for &(d, w) in &adj[c] {
                let l = local[d as usize];
                if l != u32::MAX {
                    y -= w * x[l as usize];
                }
            }
            y
        })
    };
    let dot = |a: &[Gf], b: &[Gf]| sum(a.iter().zip(b).map(|(&x, &y)| x * y));
    let tolerance = Gf::from_f64(SHELF_CG_TOLERANCE);
    let mut x: Vec<Gf> = domain.iter().map(|&c| z[c as usize]).collect();
    let ax = apply(&x);
    let mut res: Vec<Gf> = rhs.iter().zip(&ax).map(|(&b, &a)| b - a).collect();
    let mut pre: Vec<Gf> = res.iter().zip(&diag).map(|(&r, &d)| r / d).collect();
    let mut dir = pre.clone();
    let mut rz = dot(&res, &pre);
    let norm_b = larger(dot(&rhs, &rhs).sqrt(), Gf::ONE);
    let mut steps = 0u32;
    let mut converged = dot(&res, &res).sqrt() <= tolerance * norm_b;
    while !converged && (steps < SHELF_CG_BOUND) {
        steps += 1;
        let q = apply(&dir);
        let alpha = rz / dot(&dir, &q);
        for k in 0..n {
            x[k] += alpha * dir[k];
            res[k] -= alpha * q[k];
        }
        converged = dot(&res, &res).sqrt() <= tolerance * norm_b;
        for k in 0..n {
            pre[k] = res[k] / diag[k];
        }
        let rz_next = dot(&res, &pre);
        let beta = rz_next / rz;
        rz = rz_next;
        for k in 0..n {
            dir[k] = pre[k] + beta * dir[k];
        }
    }
    for (k, &c) in domain.iter().enumerate() {
        z[c as usize] = x[k];
    }
    (steps, converged)
}

/// One delta fan to lay: its volume (m³), its main river's mouth, its graded slope, and its block's rivers' summed discharge
/// and load (m³/yr; readings only).
#[derive(Clone, Copy, Debug)]
struct Fan {
    volume: Gf,
    mouth: u32,
    slope: Gf,
    q: Gf,
    q_s: Gf,
}

/// The delta fans' scratch over the solve: a visit stamp per node, and each node's distance from the fan's mouth (whole metres,
/// the lattice's own chord; the bench kept it as a 32-bit float, the same number under 2²⁴ m) under the fan's own stamp.
struct FanScratch {
    seen: Vec<u32>,
    tick: u32,
    dist_at: Vec<u32>,
    dist: Vec<u32>,
    fan_tick: u32,
    #[cfg(test)]
    queue: Vec<u32>,
    /// The flood's nodes waiting by their threshold ([`fan_plan`]).
    heap: BinaryHeap<Reverse<(u64, u32)>>,
    /// Each node's eight neighbours, read once for the run ([`lay_fans`]); `None` reads the lattice at each step.
    nbrs: Option<Arc<Vec<[u32; 8]>>>,
    /// Each node's unit direction, read once for the run: a fan's chords from its mouth without the two bends a chord
    /// takes ([`fan_plan`]); `None` reads the lattice's chord.
    dirs: Option<Arc<Vec<[Gi; 3]>>>,
}

impl FanScratch {
    fn of(n: usize) -> FanScratch {
        FanScratch {
            seen: vec![0; n],
            tick: 0,
            dist_at: vec![0; n],
            dist: vec![0; n],
            fan_tick: 0,
            #[cfg(test)]
            queue: Vec::new(),
            heap: BinaryHeap::new(),
            nbrs: None,
            dirs: None,
        }
    }
}

/// The fill under a fan's surface `apex − slope·d` (sixteenths; `slope` in sixteenths a metre, `d` the distance from the
/// mouth `p`) where that surface stands over the sea's level `sea` (the delta plain; beyond its shoreline the delta front is
/// the sea's own law): the nodes joined to the mouth through nodes standing under it, the rock that fills them to it
/// (sixteenths·m²) and the farthest (m). With `out`, each joined node and its surface.
#[cfg(test)]
#[allow(
    clippy::too_many_arguments,
    reason = "the fan's ground, lattice, areas, mouth, slope, apex, sea and scratch"
)]
fn fan_fill(
    z: &[AtomicI32],
    lattice: &MacroLattice,
    area: &[u64],
    p: u32,
    slope: Gf,
    apex: Gf,
    sea: Gf,
    s: &mut FanScratch,
    mut out: Option<&mut Vec<(u32, Gf)>>,
) -> (Gf, Gf) {
    let z = |i: u32| Gf::from_i32(z[i as usize].load(Memory::Relaxed));
    // A mouth over the sea is the fan's source, never filled ([`fan_plan`]'s rule).
    let over = z(p) > sea;
    if (!over && (z(p) >= apex)) | (apex <= sea) {
        return (Gf::ZERO, Gf::ZERO);
    }
    s.tick = s.tick.wrapping_add(1);
    if s.tick == 0 {
        s.seen.fill(0);
        s.tick = 1;
    }
    let (tick, fan_tick) = (s.tick, s.fan_tick);
    let dist = |x: u32, s: &mut FanScratch| -> Gf {
        let i = x as usize;
        if s.dist_at[i] != fan_tick {
            s.dist_at[i] = fan_tick;
            s.dist[i] = lattice.chord_m(p, x);
        }
        Gf::from_i64(i64::from(s.dist[i]))
    };
    let mut queue = std::mem::take(&mut s.queue);
    queue.clear();
    s.seen[p as usize] = tick;
    queue.push(p);
    let (mut volume, mut reach) = (Gf::ZERO, Gf::ZERO);
    let mut k = 0;
    while k < queue.len() {
        let x = queue[k];
        k += 1;
        let d = dist(x, s);
        let t = apex - slope * d;
        if !(over && (x == p)) {
            volume += (t - z(x)) * of_u64(area[x as usize].max(1));
            reach = larger(reach, d);
            if let Some(o) = out.as_mut() {
                o.push((x, t));
            }
        }
        let ring = s
            .nbrs
            .as_ref()
            .map_or_else(|| lattice.neighbours(x), |t| t[x as usize]);
        for nb in ring {
            if (nb == NO_NODE) || (s.seen[nb as usize] == tick) {
                continue;
            }
            let t = apex - slope * dist(nb, s);
            if (z(nb) < t) & (t > sea) {
                s.seen[nb as usize] = tick;
                queue.push(nb);
            }
        }
    }
    s.queue = queue;
    (volume, reach)
}

/// ★ THE DELTA'S TOP FROM ONE MOUTH (ruling B249 item 5): `volume` (sixteenths·m²) laid as a fan whose surface `A − S·d`
/// falls from its apex `A` at the river's graded slope `S` with the distance `d` from the mouth `p`, wherever that surface
/// stands over the sea's level `sea` (sixteenths), over every node joined to the mouth through nodes standing under it —
/// land and sea alike — the apex the one height that lays the volume. Returns the rock laid (sixteenths·m²), the fan's reach
/// (m) and its apex over the sea (m). The solve lays its fans through [`lay_fans`]; this one-fan form is the tests'.
#[cfg(test)]
#[allow(
    clippy::too_many_arguments,
    reason = "the fan's ground, lattice, areas, mouth, slope, volume, sea and scratch"
)]
fn fan(
    z: &mut [i32],
    lattice: &MacroLattice,
    area: &[u64],
    p: u32,
    slope: Gf,
    volume: Gf,
    sea: Gf,
    s: &mut FanScratch,
) -> (Gf, Gf, Gf) {
    let ground = cells_of(z);
    let plan = fan_plan(&ground, lattice, area, p, slope, volume, sea, s, None);
    for &(x, dz) in &plan.writes {
        z[x as usize] += dz;
    }
    (plan.put, plan.reach, plan.apex)
}

/// The ground as cells the fans' planners read while the fans are laid ([`lay_fans`]).
fn cells_of(z: &[i32]) -> Vec<AtomicI32> {
    z.iter().map(|&v| AtomicI32::new(v)).collect()
}

/// ★ ONE FAN PLANNED ON A GIVEN GROUND (the parallel graded front, 2026-11-14): each node's rise (sixteenths) without laying
/// it, with the rock laid (sixteenths·m²), the reach (m) and the apex over the sea (m). A plan whose read nodes and their
/// neighbours no other fan changed lays exactly what the one-thread loop lays on today's ground.
struct FanPlan {
    writes: Vec<(u32, i32)>,
    put: Gf,
    reach: Gf,
    apex: Gf,
}

/// ★ THE FAN BY ITS FLOOD (2026-11-14): the apex that lays the volume, in one sweep over the fan. A node joins the fan at its
/// THRESHOLD — the lowest apex whose surface `A − S·d` stands over the node's ground and over the sea's level on every node
/// of some path from the mouth: along a path the highest `max(z + S·d, sea + S·d)`, the least over the paths, taken by a
/// priority flood (the nodes in threshold order; Planchon & Darboux 2002's order on the fan's own surface). Between two
/// thresholds the fill under the surface is linear in the apex, `A·Σa − S·Σd·a − Σz·a` over the nodes joined; at a threshold
/// it jumps by the joining nodes' whole depth. The nodes are taken until the fill reaches the volume: inside a linear stretch
/// the apex solves it exactly; at a jump the apex is the threshold, the nodes joined under it are the fan's, and the rest
/// fills the nearest joining node from its floor (the delta's front advancing) — what the search by halving converges to
/// ([`fan_plan_by_bisection`], the tests' reference). Where even the least fan (the mouth's own node to the sea's level)
/// holds more than the volume, the volume fills that node under the sea. ★ A MOUTH OVER THE SEA (2026-11-15; `graded_front.md`
/// §10.4) is the fan's source, never one of its filled nodes: the flood starts from its ring at their own thresholds, the
/// least apex the sea's level. With `read`, every node whose ground the plan read besides their neighbours.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "the fan's ground, lattice, areas, mouth, slope, volume, sea, scratch and read nodes; one flood"
)]
fn fan_plan(
    ground: &[AtomicI32],
    lattice: &MacroLattice,
    area: &[u64],
    p: u32,
    slope: Gf,
    volume: Gf,
    sea: Gf,
    s: &mut FanScratch,
    read: Option<&mut Vec<u32>>,
) -> FanPlan {
    let steps = Gf::from_i32(Z_STEPS_PER_M);
    let slope = slope * steps;
    s.fan_tick = s.fan_tick.wrapping_add(1);
    if s.fan_tick == 0 {
        s.dist_at.fill(0);
        s.fan_tick = 1;
    }
    s.tick = s.tick.wrapping_add(1);
    if s.tick == 0 {
        s.seen.fill(0);
        s.tick = 1;
    }
    let (tick, fan_tick) = (s.tick, s.fan_tick);
    let at = |i: u32| ground[i as usize].load(Memory::Relaxed);
    let a = |i: u32| of_u64(area[i as usize].max(1));
    let mouth = s.dirs.as_ref().map(|t| t[p as usize]);
    let dist = |x: u32, s: &mut FanScratch| -> Gf {
        let i = x as usize;
        if s.dist_at[i] != fan_tick {
            s.dist_at[i] = fan_tick;
            let chord = match (mouth, s.dirs.as_ref()) {
                (Some(m), Some(t)) => lattice.chord_between_directions(m, t[i]),
                _ => lattice.chord_m(p, x),
            };
            s.dist[i] = chord;
        }
        Gf::from_i64(i64::from(s.dist[i]))
    };
    let zp = Gf::from_i32(at(p));
    let over = zp > sea;
    // The least fan: the mouth's node alone filled to the sea's level (none over the sea).
    let least = positive(sea - zp) * a(p);
    if least >= volume {
        let dz = floor_i32(volume / a(p));
        if let Some(read) = read {
            read.push(p);
        }
        return FanPlan {
            writes: vec![(p, dz)],
            put: Gf::from_i32(dz) * a(p),
            reach: Gf::ZERO,
            apex: Gf::from_i32(at(p) + dz) / steps - sea / steps,
        };
    }
    let mut heap = std::mem::take(&mut s.heap);
    heap.clear();
    s.seen[p as usize] = tick;
    if over {
        let ring = s
            .nbrs
            .as_ref()
            .map_or_else(|| lattice.neighbours(p), |t| t[p as usize]);
        for nb in ring {
            if (nb == NO_NODE) || (s.seen[nb as usize] == tick) {
                continue;
            }
            s.seen[nb as usize] = tick;
            let d = dist(nb, s);
            let threshold = larger(Gf::from_i32(at(nb)) + slope * d, sea + slope * d);
            heap.push(Reverse((total_key(threshold), nb)));
        }
    } else {
        heap.push(Reverse((total_key(larger(zp, sea)), p)));
    }
    let (mut sum_a, mut sum_da, mut sum_za) = (Gf::ZERO, Gf::ZERO, Gf::ZERO);
    let mut joined: Vec<u32> = Vec::new();
    let mut level: Vec<u32> = Vec::new();
    let mut joining: Vec<u32> = Vec::new();
    let apex = loop {
        let Some(&Reverse((key, _))) = heap.peek() else {
            break (volume + slope * sum_da + sum_za) / sum_a;
        };
        let k = key_value(key);
        // The fill just under this threshold, by the nodes joined so far: the volume reached inside the stretch before it.
        let under = if joined.is_empty() {
            Gf::ZERO
        } else {
            k * sum_a - slope * sum_da - sum_za
        };
        if !joined.is_empty() && (under >= volume) {
            break (volume + slope * sum_da + sum_za) / sum_a;
        }
        // Every node joining at this threshold: the one taken and those its taking reaches at the same apex.
        level.clear();
        while let Some(&Reverse((next, x))) = heap.peek() {
            if next != key {
                break;
            }
            heap.pop();
            level.push(x);
            let ring = s
                .nbrs
                .as_ref()
                .map_or_else(|| lattice.neighbours(x), |t| t[x as usize]);
            for nb in ring {
                if (nb == NO_NODE) || (s.seen[nb as usize] == tick) {
                    continue;
                }
                s.seen[nb as usize] = tick;
                let d = dist(nb, s);
                let threshold =
                    larger(larger(k, Gf::from_i32(at(nb)) + slope * d), sea + slope * d);
                heap.push(Reverse((total_key(threshold), nb)));
            }
        }
        let mut jump = Gf::ZERO;
        for &x in &level {
            let d = dist(x, s);
            jump += (k - slope * d - Gf::from_i32(at(x))) * a(x);
        }
        if under + jump >= volume {
            joining.extend_from_slice(&level);
            break k;
        }
        for &x in &level {
            let d = dist(x, s);
            sum_a += a(x);
            sum_da += d * a(x);
            sum_za += Gf::from_i32(at(x)) * a(x);
            joined.push(x);
        }
    };
    s.heap = heap;
    let (mut filled, mut reach) = (Gf::ZERO, Gf::ZERO);
    let mut put = Gf::ZERO;
    let mut writes = Vec::with_capacity(joined.len() + 1);
    for &x in &joined {
        let d = dist(x, s);
        let t = apex - slope * d;
        filled += (t - Gf::from_i32(at(x))) * a(x);
        reach = larger(reach, d);
        let dz = floor_i32(t - Gf::from_i32(at(x)));
        if dz >= 1 {
            writes.push((x, dz));
            put += Gf::from_i32(dz) * a(x);
        }
    }
    // The front: the nearest node joining at the threshold, filled from its floor with the rest, never over the surface.
    if let Some(x) = joining
        .iter()
        .copied()
        .min_by_key(|&x| (lattice.chord_m(p, x), x))
    {
        let t = apex - slope * dist(x, s);
        let dz = floor_i32(smaller((volume - filled) / a(x), t - Gf::from_i32(at(x))));
        if dz >= 1 {
            writes.push((x, dz));
            put += Gf::from_i32(dz) * a(x);
        }
    }
    if let Some(read) = read {
        // A mouth over the sea is read too: its height chose the plan's start.
        if over {
            read.push(p);
        }
        read.extend_from_slice(&joined);
        read.extend_from_slice(&joining);
    }
    FanPlan {
        writes,
        put,
        reach,
        apex: (apex - sea) / steps,
    }
}

/// The search by halving the flood replaced: the doubling then fifty halvings of the apex, each a whole fill ([`fan_fill`]),
/// the front the nearest node between the two last fills. The tests' reference for [`fan_plan`].
#[cfg(test)]
#[allow(
    clippy::too_many_arguments,
    reason = "the fan's ground, lattice, areas, mouth, slope, volume, sea and scratch"
)]
fn fan_plan_by_bisection(
    ground: &[AtomicI32],
    lattice: &MacroLattice,
    area: &[u64],
    p: u32,
    slope: Gf,
    volume: Gf,
    sea: Gf,
    s: &mut FanScratch,
) -> FanPlan {
    let steps = Gf::from_i32(Z_STEPS_PER_M);
    let slope = slope * steps;
    s.fan_tick = s.fan_tick.wrapping_add(1);
    if s.fan_tick == 0 {
        s.dist_at.fill(0);
        s.fan_tick = 1;
    }
    let at = |i: u32| ground[i as usize].load(Memory::Relaxed);
    let a = |i: u32| of_u64(area[i as usize].max(1));
    // The least apex the sea's level: a mouth under it is filled to it first; one over it is the fan's source only.
    let low = sea;
    let least = positive(sea - Gf::from_i32(at(p))) * a(p);
    if least >= volume {
        let dz = floor_i32(volume / a(p));
        return FanPlan {
            writes: vec![(p, dz)],
            put: Gf::from_i32(dz) * a(p),
            reach: Gf::ZERO,
            apex: Gf::from_i32(at(p) + dz) / steps - sea / steps,
        };
    }
    let (mut lo, mut rise) = (low, Gf::ONE);
    let mut hi = low + rise;
    while fan_fill(ground, lattice, area, p, slope, hi, sea, s, None).0 < volume {
        lo = hi;
        rise *= Gf::TWO;
        hi = low + rise;
    }
    for _ in 0..50 {
        let mid = Gf::HALF * (lo + hi);
        if fan_fill(ground, lattice, area, p, slope, mid, sea, s, None).0 < volume {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let mut cells = Vec::new();
    let (filled, reach) = fan_fill(
        ground,
        lattice,
        area,
        p,
        slope,
        lo,
        sea,
        s,
        Some(&mut cells),
    );
    let mut next = Vec::new();
    fan_fill(ground, lattice, area, p, slope, hi, sea, s, Some(&mut next));
    let mut held: Vec<u32> = cells.iter().map(|&(x, _)| x).collect();
    held.sort_unstable();
    let front = next
        .iter()
        .filter(|(x, _)| held.binary_search(x).is_err())
        .min_by_key(|&&(x, _)| (lattice.chord_m(p, x), x))
        .copied();
    let mut put = Gf::ZERO;
    let mut writes = Vec::with_capacity(cells.len() + 1);
    for (x, t) in cells {
        let dz = floor_i32(t - Gf::from_i32(at(x)));
        if dz >= 1 {
            writes.push((x, dz));
            put += Gf::from_i32(dz) * a(x);
        }
    }
    if let Some((x, t)) = front {
        let dz = floor_i32(smaller((volume - filled) / a(x), t - Gf::from_i32(at(x))));
        if dz >= 1 {
            writes.push((x, dz));
            put += Gf::from_i32(dz) * a(x);
        }
    }
    FanPlan {
        writes,
        put,
        reach,
        apex: (lo - sea) / steps,
    }
}

/// A plan as a planner hands it to the laying role: the fan's order, the plan, the nodes it read and how many fans were laid
/// when it started.
type Planned = (usize, FanPlan, Vec<u32>, usize);

/// The laying role's own: its scratch, each fan's rock laid, reach and apex in order, and the plans made again.
type Laying<'a> = (&'a mut FanScratch, Vec<(Gf, Gf, Gf)>, u64);

/// The laying role's count of fans laid, released to every planner when the role ends however it ends (a laying role that
/// stopped early would otherwise leave a planner waiting for a count that never comes).
struct Release<'a> {
    laid: &'a (Mutex<usize>, Condvar),
    all: usize,
}

impl Drop for Release<'_> {
    fn drop(&mut self) {
        *lock(&self.laid.0) = self.all;
        self.laid.1.notify_all();
    }
}

/// ★ THE FANS ON EVERY CORE, THE SAME BYTES (the owner, 2026-11-14: "Please use all cores"): the fans laid in their order
/// (largest first) by one role while `threads` planners plan the next ones ahead, each on the ground as it stands when it
/// starts — the fans laid by then (`seen`) and maybe parts of later ones. A plan is laid as planned unless a fan laid after
/// its `seen` raised a node it read or a neighbour of one ([`fan_stale`]); then it is planned again by the laying role on
/// today's ground. Every fan so lays exactly what the one-thread loop lays (a plan that read only nodes no later fan touched
/// read the ground the one-thread loop reads). The planners run at most `2·threads` fans ahead of the last laid (a plan far
/// ahead is more often stale), waiting on the laid count's condition, never on a clock. The roles run on the solve's own
/// threads ([`crate::par::per_range`], so they take the host's start step). Returns each fan's rock laid, reach and apex in
/// the fans' order, and how many were planned again.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "the ground, lattice, areas, the fans, sea, scratches, neighbours and threads; the laying role and the planners"
)]
fn lay_fans(
    z: &mut [i32],
    lattice: &MacroLattice,
    area: &[u64],
    fans: &[Fan],
    sea: Gf,
    scratch: &mut FanScratch,
    workers: &mut Vec<FanScratch>,
    nbrs: Option<Arc<Vec<[u32; 8]>>>,
    dirs: Option<Arc<Vec<[Gi; 3]>>>,
    threads: usize,
) -> (Vec<(Gf, Gf, Gf)>, u64) {
    let steps = Gf::from_i32(Z_STEPS_PER_M);
    let n = lattice.node_count();
    let threads = threads.max(1);
    let ground = cells_of(z);
    scratch.nbrs.clone_from(&nbrs);
    scratch.dirs.clone_from(&dirs);
    let lay = |plan: &FanPlan, k: usize, written: &mut [u32]| {
        for &(x, dz) in &plan.writes {
            let cell = &ground[x as usize];
            cell.store(cell.load(Memory::Relaxed) + dz, Memory::Relaxed);
            written[x as usize] = k as u32 + 1;
        }
    };
    let (out, replanned) = if threads == 1 {
        let mut written = vec![0u32; n];
        let mut out = Vec::with_capacity(fans.len());
        for (k, f) in fans.iter().enumerate() {
            let plan = fan_plan(
                &ground,
                lattice,
                area,
                f.mouth,
                f.slope,
                f.volume * steps,
                sea,
                scratch,
                None,
            );
            lay(&plan, k, &mut written);
            out.push((plan.put, plan.reach, plan.apex));
        }
        (out, 0u64)
    } else {
        while workers.len() < threads {
            workers.push(FanScratch::of(n));
        }
        for w in workers.iter_mut() {
            w.nbrs.clone_from(&nbrs);
            w.dirs.clone_from(&dirs);
        }
        let next = AtomicUsize::new(0);
        let laid: (Mutex<usize>, Condvar) = (Mutex::new(0), Condvar::new());
        let ahead = 2 * threads;
        let (tx, rx) = mpsc::channel::<Planned>();
        // Each planner owns its sender, so the laying role's receive fails (and says so) if every planner is gone.
        let senders: Vec<Mutex<Option<mpsc::Sender<Planned>>>> =
            (0..threads).map(|_| Mutex::new(Some(tx.clone()))).collect();
        drop(tx);
        let receiver = Mutex::new(Some(rx));
        let planners: Vec<Mutex<&mut FanScratch>> =
            workers.iter_mut().take(threads).map(Mutex::new).collect();
        let layer: Mutex<Laying<'_>> = Mutex::new((scratch, Vec::with_capacity(fans.len()), 0));
        let roles = threads + 1;
        crate::par::per_range(roles, roles, |r| {
            if r.start == 0 {
                // The laying role.
                let Some(rx) = lock(&receiver).take() else {
                    return;
                };
                let _release = Release {
                    laid: &laid,
                    all: fans.len(),
                };
                let mut guard = lock(&layer);
                let (scratch, out, replanned) = &mut *guard;
                let mut written = vec![0u32; n];
                let mut early: Vec<Option<(FanPlan, Vec<u32>, usize)>> =
                    (0..fans.len()).map(|_| None).collect();
                for (k, f) in fans.iter().enumerate() {
                    while early[k].is_none() {
                        let (j, plan, read, seen) = rx.recv().expect("every fan is planned");
                        early[j] = Some((plan, read, seen));
                    }
                    let (plan, read, seen) = early[k].take().expect("this fan's plan");
                    let plan = if fan_stale(&read, seen, &written, lattice, nbrs.as_deref()) {
                        *replanned += 1;
                        fan_plan(
                            &ground,
                            lattice,
                            area,
                            f.mouth,
                            f.slope,
                            f.volume * steps,
                            sea,
                            scratch,
                            None,
                        )
                    } else {
                        plan
                    };
                    lay(&plan, k, &mut written);
                    *lock(&laid.0) = k + 1;
                    laid.1.notify_all();
                    out.push((plan.put, plan.reach, plan.apex));
                }
            } else {
                // A planner.
                let Some(tx) = lock(&senders[r.start - 1]).take() else {
                    return;
                };
                let mut scr = lock(&planners[r.start - 1]);
                loop {
                    let k = next.fetch_add(1, Memory::Relaxed);
                    let Some(f) = fans.get(k) else {
                        break;
                    };
                    let seen = *laid
                        .1
                        .wait_while(lock(&laid.0), |l| k >= *l + ahead)
                        .unwrap_or_else(PoisonError::into_inner);
                    let mut read = Vec::new();
                    let plan = fan_plan(
                        &ground,
                        lattice,
                        area,
                        f.mouth,
                        f.slope,
                        f.volume * steps,
                        sea,
                        &mut scr,
                        Some(&mut read),
                    );
                    if tx.send((k, plan, read, seen)).is_err() {
                        break;
                    }
                }
            }
        });
        let (_, out, replanned) = layer.into_inner().unwrap_or_else(PoisonError::into_inner);
        (out, replanned)
    };
    for (d, cell) in z.iter_mut().zip(&ground) {
        *d = cell.load(Memory::Relaxed);
    }
    (out, replanned)
}

/// Whether a fan's plan, made after `seen` fans were laid, must be planned again: a fan laid after them (`written`: each
/// node's last raising fan's order + 1) raised a node the plan read or a neighbour of one, which the fill checks.
fn fan_stale(
    read: &[u32],
    seen: usize,
    written: &[u32],
    lattice: &MacroLattice,
    nbrs: Option<&Vec<[u32; 8]>>,
) -> bool {
    let after = |x: u32| (x != NO_NODE) && (written[x as usize] as usize > seen);
    read.iter().any(|&x| {
        after(x)
            || nbrs
                .map_or_else(|| lattice.neighbours(x), |t| t[x as usize])
                .iter()
                .any(|&q| after(q))
    })
}

/// A mutex's guard, a poisoned one's too (a planner's panic is the scope's, never a second panic here).
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// One season's sea (m, s) grown by the 10 m wind `u10` (m/s) over the fetch `fetch_m` under gravity `g`: the CEM's
/// fetch-limited growth (USACE 2002 eq. II-2-36, `u* = U₁₀·√C_D`, `C_D = 0.001·(1.1 + 0.035·U₁₀)` after Resio et al. 2002),
/// never past Pierson & Moskowitz 1964's fully developed sea (`H = 0.21·U₁₉.₅²/g`, `ω_p = 0.877·g/U₁₉.₅`, the 10 m wind lifted
/// to 19.5 m by the neutral log law on the same drag). Returns also the fetch at which the growth meets the fully developed
/// sea in both height and period (m): where the walk upwind ends.
fn wave_of(u10: Gf, fetch_m: Gf, g: Gf) -> (Gf, Gf, Gf) {
    if (u10 <= Gf::ZERO) | (g <= Gf::ZERO) {
        return (Gf::ZERO, Gf::ZERO, Gf::ZERO);
    }
    let tau = Gf::from_f64(std::f64::consts::TAU);
    let cd = Gf::from_f64(0.001) * (Gf::from_f64(1.1) + Gf::from_f64(0.035) * u10);
    let ustar2 = u10 * u10 * cd;
    let u195 = u10 * (Gf::ONE + LN_1_95 * cd.sqrt() / Gf::from_f64(VON_KARMAN));
    let h_pm = Gf::from_f64(0.21) * u195 * u195 / g;
    let t_pm = tau * u195 / (Gf::from_f64(0.877) * g);
    // The fetch where the CEM's height and its period each reach the fully developed ones; the later ends the growth.
    let x_h = square(h_pm * g / (Gf::from_f64(4.13e-2) * ustar2)) * ustar2 / g;
    let x_t = cube(t_pm * g / (Gf::from_f64(0.651) * ustar2.sqrt())) * ustar2 / g;
    let x_full = larger(x_h, x_t);
    let x = g * smaller(fetch_m, x_full) / ustar2;
    let h = Gf::from_f64(4.13e-2) * ustar2 / g * x.sqrt();
    let t = Gf::from_f64(0.651) * ustar2.sqrt() / g * cbrt_fenced(x);
    (smaller(h, h_pm), smaller(t, t_pm), x_full)
}

/// The wave-supported gravity flow's diffusivity (m²/yr) under one sea of height `h_w` (m) and period `t` (s) at the depth
/// `depth` (m): Friedrichs & Wright 2004's `Ri_c²·u_b³/(c_d·s·g)`, `u_b = π·H/(T·sinh kh)` by linear waves (`ω² = g·k·tanh kh`,
/// solved by Newton from the shallow-water root), `H` broken at McCowan's `0.78·h`; `s` the laid rock's submerged specific
/// gravity in sea water.
fn wave_d(h_w: Gf, t: Gf, depth: Gf, g: Gf) -> Gf {
    if (h_w <= Gf::ZERO) | (t <= Gf::ZERO) | (depth <= Gf::ZERO) {
        return Gf::ZERO;
    }
    let omega = Gf::from_f64(std::f64::consts::TAU) / t;
    let mut k = omega / (g * depth).sqrt();
    let stop = Gf::from_f64(1.0e-12);
    for _ in 0..40 {
        let th = tanh_fenced(k * depth);
        let f = g * k * th - omega * omega;
        let df = g * th + g * k * depth * (Gf::ONE - th * th);
        let step = f / df;
        k -= step;
        if step.abs() <= stop * k {
            break;
        }
    }
    let kh = k * depth;
    if kh > Gf::from_i64(40) {
        return Gf::ZERO;
    }
    let height = smaller(h_w, Gf::from_f64(WAVE_BREAKING) * depth);
    let ub = Gf::from_f64(std::f64::consts::PI) * height / (t * sinh_fenced(kh));
    let water = Gf::from_f64(WATER_DENSITY_KGM3);
    let s = (Gf::from_f64(SEDIMENT_DENSITY_KGM3) - water) / water;
    let ri = Gf::from_f64(WAVE_RI_C);
    ri * ri * cube(ub) / (Gf::from_f64(WAVE_BED_DRAG) * s * g) * Gf::from_f64(YEAR_S)
}

/// The time mean of [`wave_d`] over a block's sixteen seasons' seas.
fn wave_mean_d(seas: &[(Gf, Gf); 16], depth: Gf, g: Gf) -> Gf {
    sum(seas.iter().map(|&(h, t)| wave_d(h, t, depth, g))) / Gf::from_i64(16)
}

/// The coarse block under a direction (the drawn lattice's own lookup: the face, the inverse bend and the index, as the seed
/// leaf finds a cell, at the lattice's own edge).
fn node_under(lattice: &MacroLattice, dir: [Gf; 3]) -> u32 {
    let d = dir.map(Gf::to_f64);
    let face = vd_seed::bend::face_of(d);
    let (t, s) = vd_seed::bend::face_coords(face, d);
    lattice.index(
        face,
        vd_seed::ladder::index_of(vd_seed::bend::unbend(t), lattice.edge),
        vd_seed::ladder::index_of(vd_seed::bend::unbend(s), lattice.edge),
    )
}

// ★ THE FENCED HELPERS: the bench's floating operations written with the ones IEEE-754 fixes on every target.

/// A sum in its order from `−0.0`, as the standard library's `Sum` for `f64` folds it (the same bits).
fn sum(values: impl Iterator<Item = Gf>) -> Gf {
    values.fold(Gf::from_f64(-0.0), |a, b| a + b)
}

/// Whether a number is a NaN (the one value unordered with itself).
fn is_nan(x: Gf) -> bool {
    x.partial_cmp(&x).is_none()
}

/// `f64::max` written as its comparison: the larger of two, a NaN giving way to the other.
fn larger(a: Gf, b: Gf) -> Gf {
    if is_nan(a) || (a < b) { b } else { a }
}

/// `f64::min` written as its comparison: the smaller of two, a NaN giving way to the other.
fn smaller(a: Gf, b: Gf) -> Gf {
    if is_nan(a) || (b < a) { b } else { a }
}

/// `x.max(0.0)`.
fn positive(x: Gf) -> Gf {
    larger(x, Gf::ZERO)
}

/// A number as the total order's key (`f64::total_cmp`'s order in the bits of a `u64`: the flood's heap orders by it).
fn total_key(x: Gf) -> u64 {
    let b = x.to_bits();
    if b >> 63 == 1 { !b } else { b | (1 << 63) }
}

/// The number of a [`total_key`].
fn key_value(key: u64) -> Gf {
    if key >> 63 == 1 {
        Gf::from_bits(key & !(1 << 63))
    } else {
        Gf::from_bits(!key)
    }
}

/// `f64::total_cmp`.
fn total_cmp(a: Gf, b: Gf) -> Ordering {
    total_key(a).cmp(&total_key(b))
}

/// `x.floor() as i32`: the floor, saturating at the integer range's ends (a NaN is nought), as the cast defines.
fn floor_i32(x: Gf) -> i32 {
    x.to_i64_floor()
        .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}

/// ★ `f64::round` UNDER THE FENCE: half away from zero, by the truncation and the exact fraction `x − trunc x` (no `x + ½`,
/// which rounds 0.49999999999999994 up and the odd integers past 2⁵² to the even).
fn round_half_away(x: Gf) -> Gf {
    let t = x.trunc();
    let f = x - t;
    if f >= Gf::HALF {
        t + Gf::ONE
    } else if f <= -Gf::HALF {
        t - Gf::ONE
    } else {
        t
    }
}

/// `x.round() as i32`.
fn round_i32(x: Gf) -> i32 {
    floor_i32(round_half_away(x))
}

/// A 64-bit whole number as IEEE-754 rounds it (the bench's `as f64`).
fn of_u64(v: u64) -> Gf {
    Gf::from_f64(v as f64)
}

/// A 128-bit volume as IEEE-754 rounds it (the bench's `as f64`).
fn of_u128(v: u128) -> Gf {
    Gf::from_f64(v as f64)
}

/// A volume as whole sixteenths·m² (the bench's `as u128`: truncated, saturating, a NaN nought).
fn to_u128(x: Gf) -> u128 {
    x.to_f64() as u128
}

/// `x.powi(2)`: one product, the bits `powi` gives.
fn square(x: Gf) -> Gf {
    x * x
}

/// `x.powi(3)`: `x·(x·x)`, the two products `powi` takes by its squarings (the same bits).
fn cube(x: Gf) -> Gf {
    x * (x * x)
}

/// ★ `eˣ − 1` UNDER THE FENCE (`tanh` and `sinh` read it): under `ln2/2` in size its Taylor series to `x¹⁵/15!` in Horner form
/// (the first term left out, `0.347¹⁵/16!`, is under `10⁻¹⁹` of `x`), with no cancellation; past it [`Gf::exp_fine`] less one.
fn expm1_fenced(x: Gf) -> Gf {
    const INV_FACT: [f64; 15] = [
        1.0,
        1.0 / 2.0,
        1.0 / 6.0,
        1.0 / 24.0,
        1.0 / 120.0,
        1.0 / 720.0,
        1.0 / 5_040.0,
        1.0 / 40_320.0,
        1.0 / 362_880.0,
        1.0 / 3_628_800.0,
        1.0 / 39_916_800.0,
        1.0 / 479_001_600.0,
        1.0 / 6_227_020_800.0,
        1.0 / 87_178_291_200.0,
        1.0 / 1_307_674_368_000.0,
    ];
    if x.abs() < Gf::from_f64(std::f64::consts::LN_2 / 2.0) {
        let mut p = Gf::from_f64(INV_FACT[14]);
        for c in INV_FACT[..14].iter().rev() {
            p = Gf::from_f64(*c) + x * p;
        }
        x * p
    } else {
        x.exp_fine() - Gf::ONE
    }
}

/// ★ `tanh x` UNDER THE FENCE: `−m/(2 + m)` with `m = e^(−2|x|) − 1` ([`expm1_fenced`]), the sign of `x` (odd).
fn tanh_fenced(x: Gf) -> Gf {
    let m = expm1_fenced(Gf::from_i64(-2) * x.abs());
    let t = -m / (Gf::TWO + m);
    if x < Gf::ZERO { -t } else { t }
}

/// ★ `sinh x` UNDER THE FENCE: `(m + m/(m + 1))/2` with `m = e^|x| − 1` ([`expm1_fenced`]) — `eˣ − e⁻ˣ` with no cancellation —,
/// the sign of `x` (odd).
fn sinh_fenced(x: Gf) -> Gf {
    let m = expm1_fenced(x.abs());
    let s = (m + m / (m + Gf::ONE)) * Gf::HALF;
    if x < Gf::ZERO { -s } else { s }
}

/// ★ THE CUBE ROOT UNDER THE FENCE: `exp(ln|x|/3)` ([`Gf::ln_fine`], [`Gf::exp_fine`]) refined by two Newton steps on
/// `y³ = |x|`, the sign of `x`; nought (of its sign) at nought.
fn cbrt_fenced(x: Gf) -> Gf {
    if x == Gf::ZERO {
        return x;
    }
    let a = x.abs();
    let three = Gf::from_i64(3);
    let mut y = (a.ln_fine() / three).exp_fine();
    for _ in 0..2 {
        y -= (y * y * y - a) / (three * y * y);
    }
    if x < Gf::ZERO { -y } else { y }
}

/// An angle reduced to `[0, 2π)` by its whole turns.
fn whole_turns_off(a: Gf) -> Gf {
    let turn = Gf::from_f64(std::f64::consts::TAU);
    a - turn * (a / turn).floor()
}

/// ★ THE SINE AT ANY ANGLE UNDER THE FENCE: the angle reduced to `[0, 2π)` by its whole turns and folded into `[−π/2, π/2]`
/// (`sin r = sin(π − r) = sin(r − 2π)`), where [`crate::accommodation::sin_series`] (odd, so either sign) is exact to the
/// word: its first term left out at `π/2` is under `10⁻¹⁶` (at `π` it is `10⁻¹³`, which the fold avoids).
fn sin_fenced(a: Gf) -> Gf {
    let r = whole_turns_off(a);
    let pi = Gf::from_f64(std::f64::consts::PI);
    let quarter = Gf::from_f64(std::f64::consts::FRAC_PI_2);
    if r <= quarter {
        sin_series(r)
    } else if r <= Gf::from_i64(3) * quarter {
        sin_series(pi - r)
    } else {
        sin_series(r - Gf::from_f64(std::f64::consts::TAU))
    }
}

/// ★ THE COSINE AT ANY ANGLE UNDER THE FENCE: the angle reduced to `[0, 2π)` and read as a sine in `[−π/2, π/2]`
/// (`cos r = sin(π/2 − r) = sin(r − 3π/2)`).
fn cos_fenced(a: Gf) -> Gf {
    let r = whole_turns_off(a);
    let quarter = Gf::from_f64(std::f64::consts::FRAC_PI_2);
    if r <= Gf::from_f64(std::f64::consts::PI) {
        sin_series(quarter - r)
    } else {
        sin_series(r - Gf::from_i64(3) * quarter)
    }
}

/// `a.hypot(b)` as the root of the sum of the squares (the winds are metres a second: no overflow to guard).
fn hypot_fenced(a: Gf, b: Gf) -> Gf {
    (a * a + b * b).sqrt()
}

/// The 3-vector's products in glam's own order (the bench's `DVec3`): the cross product, the dot product, the length, the
/// scaled and summed vectors, and the normalised one (`v · (1/|v|)`).
fn cross(a: [Gf; 3], b: [Gf; 3]) -> [Gf; 3] {
    [
        a[1] * b[2] - b[1] * a[2],
        a[2] * b[0] - b[2] * a[0],
        a[0] * b[1] - b[0] * a[1],
    ]
}

fn dot3(a: [Gf; 3], b: [Gf; 3]) -> Gf {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn length(a: [Gf; 3]) -> Gf {
    dot3(a, a).sqrt()
}

fn scale(a: [Gf; 3], s: Gf) -> [Gf; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn add(a: [Gf; 3], b: [Gf; 3]) -> [Gf; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn normalize(a: [Gf; 3]) -> [Gf; 3] {
    scale(a, Gf::ONE / length(a))
}

#[cfg(test)]
mod tests {
    //! ★ A TEST MAY READ THE HOST'S FUNCTIONS (ruling F7's rule is about the SHIPPED path): the fenced forms are measured
    //! against the host's own `ln`, `sin`, `cbrt`, `min` and `max`, and a fixture states an exact quotient.
    #![allow(
        clippy::disallowed_methods,
        clippy::integer_division,
        reason = "a test measures the fenced functions against the host's; never the law's path"
    )]
    use super::*;
    use crate::home::{home_moon, home_moon_land_words};

    fn gf(v: f64) -> Gf {
        Gf::from_f64(v)
    }

    fn near(a: f64, b: f64, rel: f64) -> bool {
        (a - b).abs() <= rel * b.abs().max(1.0e-300)
    }

    /// ★ EVERY WRITTEN-OUT FUNCTION AGAINST THE HOST'S (a test may read the host's; the law never does): `eˣ − 1`, `tanh`,
    /// `sinh` and the cube root within 10⁻¹² of the host's relative to the answer over the ranges the waves read; the sine
    /// and cosine within 10⁻¹² relative where the answer is not near nought and 10⁻¹⁴ absolute where it is; the root of the
    /// sum of squares as `hypot`; the squares and cubes as `powi`, bit for bit; `ln 1.95` the host's own bits.
    #[test]
    fn the_fenced_functions_hold_against_the_hosts() {
        assert_eq!(LN_1_95.to_bits(), 1.95f64.ln().to_bits());
        let mut x = -3.0f64;
        while x <= 3.0 {
            let want = x.exp_m1();
            let got = expm1_fenced(gf(x)).to_f64();
            assert!(
                near(got, want, 1.0e-12) || want == 0.0,
                "expm1 {x}: {got} {want}"
            );
            x += 0.0137;
        }
        for x in [
            1.0e-12, 1.0e-6, 1.0e-3, 0.02, 0.3466, 0.35, 1.0, 3.7, 12.0, 20.0, 40.0, 400.0,
        ] {
            for s in [1.0, -1.0] {
                let x = s * x;
                let (t, h) = (tanh_fenced(gf(x)).to_f64(), sinh_fenced(gf(x)).to_f64());
                assert!(near(t, x.tanh(), 1.0e-12), "tanh {x}: {t} {}", x.tanh());
                if x.abs() <= 40.0 {
                    assert!(near(h, x.sinh(), 1.0e-12), "sinh {x}: {h} {}", x.sinh());
                }
            }
        }
        for x in [
            1.0e-9, 0.001, 0.5, 1.0, 2.0, 7.0, 27.0, 1.0e3, 3.3e5, 1.0e9, 4.4e14, -8.0,
        ] {
            let got = cbrt_fenced(gf(x)).to_f64();
            assert!(near(got, x.cbrt(), 1.0e-12), "cbrt {x}: {got} {}", x.cbrt());
        }
        assert_eq!(cbrt_fenced(Gf::ZERO).to_bits(), 0);
        // Over the fetch walk's angles (a great circle's step over the radius, past a whole turn on a small moon).
        let mut a = 0.0f64;
        while a < 30.0 {
            for (got, want) in [
                (sin_fenced(gf(a)).to_f64(), a.sin()),
                (cos_fenced(gf(a)).to_f64(), a.cos()),
            ] {
                assert!(
                    if want.abs() > 1.0e-3 {
                        near(got, want, 1.0e-12)
                    } else {
                        (got - want).abs() < 1.0e-14
                    },
                    "angle {a}: {got} against {want}"
                );
            }
            a += 0.00731;
        }
        for (e, n) in [(3.0, 4.0), (-2.5, 0.1), (0.0, -7.25), (11.3, 2.2)] {
            let got = hypot_fenced(gf(e), gf(n)).to_f64();
            assert!(near(got, f64::hypot(e, n), 1.0e-15), "hypot {e} {n}");
        }
        for x in [0.3, -1.7, 12.345, 1.0e-7, 3.3e9] {
            assert_eq!(square(gf(x)).to_bits(), x.powi(2).to_bits());
            assert_eq!(cube(gf(x)).to_bits(), x.powi(3).to_bits());
        }
        // The graded slope: a positive finite number's power, nought for nought, an infinity and a NaN.
        let e = Gf::ONE / gf(JOINT_N);
        assert!(near(
            graded_slope(gf(3.0e-7), e).to_f64(),
            3.0e-7f64.powf(1.0 / JOINT_N),
            1.0e-12
        ));
        assert_eq!(graded_slope(Gf::ZERO, e), Gf::ZERO);
        assert_eq!(graded_slope(gf(f64::INFINITY), e), Gf::ZERO);
        assert_eq!(graded_slope(gf(f64::NAN), e), Gf::ZERO);
        // The sink's share: `1 − e^(−x)` by the fine exponential within 10⁻¹² of the host's.
        for x in [1.0e-4, 0.01, 0.3, 2.0] {
            let got = (Gf::ONE - (-gf(x)).exp_fine()).to_f64();
            assert!(near(got, 1.0 - (-x).exp(), 1.0e-12), "sink {x}");
        }
    }

    /// ★ THE ROUNDINGS ARE THE HOST'S CASTS: half away from zero as `f64::round` (with its two edges where `x + ½` fails),
    /// saturating as `as i32`; the floor as `floor() as i32`; the comparisons as `f64::max`/`min` (a NaN giving way); the total
    /// order's key as `total_cmp`; the sums from `−0.0`.
    #[test]
    fn the_roundings_and_comparisons_are_the_hosts() {
        let cases = [
            0.0,
            -0.0,
            0.5,
            -0.5,
            1.5,
            -1.5,
            2.5,
            -2.5,
            0.499_999_999_999_999_94,
            -0.499_999_999_999_999_94,
            4_503_599_627_370_497.0,
            -4_503_599_627_370_497.0,
            7.3,
            -7.7,
            3.0e9,
            -3.0e9,
            1.0e300,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        for x in cases {
            let r = round_half_away(gf(x)).to_f64();
            assert!(
                (r.to_bits() == x.round().to_bits()) || (r.is_nan() && x.is_nan()),
                "round {x}: {r} against {}",
                x.round()
            );
            assert_eq!(round_i32(gf(x)), x.round() as i32, "round as i32 {x}");
            assert_eq!(floor_i32(gf(x)), x.floor() as i32, "floor as i32 {x}");
            for y in [1.0, -2.0, f64::NAN, 0.25] {
                let (l, s) = (
                    larger(gf(x), gf(y)).to_f64(),
                    smaller(gf(x), gf(y)).to_f64(),
                );
                if x != 0.0 || y != 0.0 {
                    assert!(
                        (l == x.max(y)) || (l.is_nan() && x.max(y).is_nan()),
                        "max {x} {y}"
                    );
                    assert!(
                        (s == x.min(y)) || (s.is_nan() && x.min(y).is_nan()),
                        "min {x} {y}"
                    );
                }
            }
            for y in cases {
                assert_eq!(
                    total_cmp(gf(x), gf(y)),
                    x.total_cmp(&y),
                    "total order {x} {y}"
                );
            }
            assert_eq!(key_value(total_key(gf(x))).to_bits(), x.to_bits());
        }
        let v = [0.1, 0.2, 0.3, -7.0, 1.0e-17];
        assert_eq!(
            sum(v.iter().map(|&x| gf(x))).to_bits(),
            v.iter().sum::<f64>().to_bits()
        );
        assert_eq!(sum(std::iter::empty()).to_bits(), (-0.0f64).to_bits());
        assert_eq!(to_u128(gf(3.9e20)), 3.9e20 as u128);
        assert_eq!(of_u128(u128::MAX).to_f64(), u128::MAX as f64);
    }

    /// A synthetic shelf step: `m` blocks on a ring with long-range ties, the weights and the right-hand side from a hash, some
    /// blocks outside the domain holding their own values.
    #[allow(clippy::type_complexity, reason = "the five inputs of one step")]
    fn synthetic_step(m: usize) -> (Vec<u32>, Vec<Vec<(u32, Gf)>>, Vec<Gf>, Vec<Gf>, Vec<Gf>) {
        let hash = |i: u64| (crate::accommodation::mix64(i) >> 11) as f64 / (1u64 << 53) as f64;
        let mut adj: Vec<Vec<(u32, Gf)>> = vec![Vec::new(); m];
        let mut tie = |a: usize, b: usize, w: f64| {
            adj[a].push((b as u32, gf(w)));
            adj[b].push((a as u32, gf(w)));
        };
        for c in 0..m {
            tie(c, (c + 1) % m, 1.0e9 * (0.5 + hash(c as u64)));
            if c % 7 == 0 {
                tie(c, (c + 37) % m, 3.0e8 * hash(1_000 + c as u64));
            }
        }
        let area: Vec<Gf> = (0..m)
            .map(|c| gf(1.0e9 * (1.0 + hash(2_000 + c as u64))))
            .collect();
        let z0: Vec<Gf> = (0..m)
            .map(|c| gf(-200.0 * hash(3_000 + c as u64)))
            .collect();
        let source: Vec<Gf> = (0..m)
            .map(|c| {
                gf(if c % 11 == 0 {
                    4.0e10 * hash(4_000 + c as u64)
                } else {
                    0.0
                })
            })
            .collect();
        let domain: Vec<u32> = (0..m as u32).filter(|c| c % 13 != 5).collect();
        (domain, adj, area, z0, source)
    }

    /// ★ THE CONJUGATE GRADIENTS GIVE THE SAME BYTES ON ANY NUMBER OF CORES (B64): one step solved on 1, 2 and 7 threads
    /// gives the same solution bit for bit and the same count of steps, and the solution balances the step.
    #[test]
    fn the_conjugate_gradients_give_the_same_bytes_on_any_cores() {
        let m = 1_500;
        let (domain, adj, area, z0, source) = synthetic_step(m);
        let solve = |threads: usize| {
            let mut z: Vec<Gf> = (0..m).map(|c| z0[c] * gf(0.5)).collect();
            let (steps, converged) = shelf_cg(&domain, &adj, &area, &z0, &source, &mut z, threads);
            (
                z.iter().map(|v| v.to_bits()).collect::<Vec<u64>>(),
                steps,
                converged,
                z,
            )
        };
        let (one, steps_one, converged, z) = solve(1);
        assert!(converged);
        assert!(steps_one > 2, "{steps_one}");
        for threads in [2, 7] {
            let (bits, steps, ok, _) = solve(threads);
            assert_eq!(bits, one, "the same solution on {threads} threads");
            assert_eq!((steps, ok), (steps_one, converged));
        }
        // The balance `a·z + Σκ(z − z_j) = a·z₀ + s` at every block of the domain.
        for &c in &domain {
            let c = c as usize;
            let lhs = area[c] * z[c] + sum(adj[c].iter().map(|&(d, w)| w * (z[c] - z[d as usize])));
            let rhs = area[c] * z0[c] + source[c];
            assert!(
                (lhs - rhs).abs().to_f64() <= 1.0e-6 * (rhs.abs().to_f64() + 1.0e12),
                "{c}"
            );
        }
        assert_eq!(
            shelf_cg(&[], &adj, &area, &z0, &source, &mut vec![Gf::ZERO; m], 3),
            (0, true)
        );
    }

    /// ★ THE STORM WAVES' LAWS (B250 item 2): at 10 m/s over a long fetch the sea is Pierson & Moskowitz's fully developed
    /// one (H ≈ 2.3–2.5 m, T ≈ 7.5 s, the study's table); a short fetch grows less; the wave diffusivity falls with depth to
    /// nothing in deep water, and in the surf it is the broken wave's.
    #[test]
    fn the_storm_waves_follow_their_laws() {
        let g = gf(9.81);
        let (h, t, x_full) = wave_of(gf(10.0), gf(1.0e7), g);
        assert!((2.2..2.6).contains(&h.to_f64()), "{h:?}");
        assert!((7.2..7.9).contains(&t.to_f64()), "{t:?}");
        assert!((1.0e5..1.0e6).contains(&x_full.to_f64()), "{x_full:?}");
        let (h20, _, _) = wave_of(gf(10.0), gf(20_000.0), g);
        assert!(h20 < gf(0.5) * h, "{h20:?}");
        let d: Vec<f64> = [5.0, 20.0, 50.0, 100.0, 1_000.0]
            .iter()
            .map(|&depth| wave_d(h, t, gf(depth), g).to_f64())
            .collect();
        assert!(d[1] > d[2] && d[2] > d[3], "{d:?}");
        assert!(d[4] < 1.0e-6, "{d:?}");
        assert!(d[0] > 0.0);
        assert_eq!(wave_d(h, t, Gf::ZERO, g), Gf::ZERO);
        // The bench's own numbers (host transcendentals) within 10⁻¹⁰.
        let host = {
            let (u10, gg) = (10.0f64, 9.81f64);
            let cd = 0.001 * (1.1 + 0.035 * u10);
            let ustar2 = u10 * u10 * cd;
            let u195 = u10 * (1.0 + 1.95f64.ln() * cd.sqrt() / VON_KARMAN);
            let t_pm = std::f64::consts::TAU * u195 / (0.877 * gg);
            let x = gg * 20_000.0 / ustar2;
            (0.651 * ustar2.sqrt() / gg * x.cbrt()).min(t_pm)
        };
        assert!(near(
            wave_of(gf(10.0), gf(20_000.0), g).1.to_f64(),
            host,
            1.0e-12
        ));
        let seas = [(h, t); 16];
        assert!(wave_base_of(&seas, g) > gf(5.0));
    }

    /// A fan for the tests: `volume` m³ at `slope` from `mouth`.
    fn fan_of(volume: f64, mouth: u32, slope: f64) -> Fan {
        Fan {
            volume: gf(volume),
            mouth,
            slope: gf(slope),
            q: Gf::ZERO,
            q_s: Gf::ZERO,
        }
    }

    /// ★ THE FANS ON EVERY CORE LAY THE SAME BYTES (2026-11-14): overlapping fans (mouths six nodes apart, several from
    /// one mouth, some too small to fill their mouth's node) on rough ground laid on one thread, on two, four and seven
    /// planners with and without the tables give the same ground and the same rock, reach and apex for every fan, bit for
    /// bit, whichever plans the planners' timing left stale.
    #[test]
    fn the_fans_on_every_core_lay_the_same_bytes() {
        let moon = home_moon();
        let lattice = moon.macro_lattice().expect("a lattice");
        let n = lattice.node_count();
        let area: Vec<u64> = (0..n as u32).map(|i| lattice.area_m2(i)).collect();
        let ground: Vec<i32> = (0..n as u64)
            .map(|i| -800 + ((i.wrapping_mul(2_654_435_761) >> 7) % 4_001) as i32 - 2_000)
            .collect();
        let mut fans = Vec::new();
        for a in 0..6 {
            for b in 0..6 {
                let p = lattice.index(vd_seed::bend::Face::PosZ, 40 + 6 * a, 40 + 6 * b);
                for (k, volume) in [3.0e11, 4.0e10, 1.0e6].into_iter().enumerate() {
                    let slope = 1.0e-4 * (1 + ((a + b) as usize + k) % 9) as f64;
                    fans.push(fan_of(volume / f64::from(1 + a), p, slope));
                }
            }
        }
        let table = Arc::new(
            (0..n as u32)
                .map(|i| lattice.neighbours(i))
                .collect::<Vec<_>>(),
        );
        let dirs = Arc::new(
            (0..n as u32)
                .map(|i| lattice.direction(i))
                .collect::<Vec<_>>(),
        );
        type Dirs = Option<Arc<Vec<[Gi; 3]>>>;
        let lay = |threads: usize, nbrs: Option<Arc<Vec<[u32; 8]>>>, dirs: Dirs| {
            let mut z = ground.clone();
            let (mut s, mut w) = (FanScratch::of(n), Vec::new());
            let (laid, again) = lay_fans(
                &mut z,
                &lattice,
                &area,
                &fans,
                Gf::ZERO,
                &mut s,
                &mut w,
                nbrs,
                dirs,
                threads,
            );
            let bits: Vec<[u64; 3]> = laid
                .iter()
                .map(|&(a, b, c)| [a.to_bits(), b.to_bits(), c.to_bits()])
                .collect();
            (z, bits, again)
        };
        let (one, bits_one, again_one) = lay(1, None, None);
        assert_eq!(again_one, 0);
        assert!(one != ground, "the fans laid rock");
        for (threads, nbrs, dirs) in [
            (1, None, Some(dirs.clone())),
            (2, Some(table.clone()), Some(dirs.clone())),
            (4, Some(table.clone()), Some(dirs.clone())),
            (7, None, None),
        ] {
            let (z, bits, _) = lay(threads, nbrs, dirs);
            assert!(z == one, "the same ground on {threads} planners");
            assert_eq!(bits, bits_one, "the same fans on {threads} planners");
        }
    }

    /// ★ THE FLOOD LAYS WHAT THE HALVING LAYS (2026-11-14): on rough ground half over the sea and on a flat sea floor, fans
    /// of 10⁶ to 3·10¹¹ m³ at slopes 2·10⁻⁴ to 10⁻³ from mouths on land and under the sea give by the flood the same rises
    /// node by node, the same rock and reach, and an apex within a millimetre of the search by halving's.
    #[test]
    fn the_flood_lays_what_the_halving_lays() {
        let moon = home_moon();
        let lattice = moon.macro_lattice().expect("a lattice");
        let n = lattice.node_count();
        let area: Vec<u64> = (0..n as u32).map(|i| lattice.area_m2(i)).collect();
        let steps = gf(f64::from(Z_STEPS_PER_M));
        let rough: Vec<i32> = (0..n as u64)
            .map(|i| -800 + ((i.wrapping_mul(2_654_435_761) >> 7) % 4_001) as i32 - 2_000)
            .collect();
        let flat = vec![-50 * Z_STEPS_PER_M; n];
        let mut s = FanScratch::of(n);
        let mut cases = 0;
        for ground in [cells_of(&rough), cells_of(&flat)] {
            for (k, volume) in [3.0e11, 4.0e10, 2.0e9, 1.0e6].into_iter().enumerate() {
                for slope in [2.0e-4, 1.0e-3] {
                    let p = lattice.index(vd_seed::bend::Face::PosZ, 40 + 7 * k as i32, 44);
                    let (slope, volume) = (gf(slope), gf(volume) * steps);
                    let flood = fan_plan(
                        &ground,
                        &lattice,
                        &area,
                        p,
                        slope,
                        volume,
                        Gf::ZERO,
                        &mut s,
                        None,
                    );
                    let halving = fan_plan_by_bisection(
                        &ground,
                        &lattice,
                        &area,
                        p,
                        slope,
                        volume,
                        Gf::ZERO,
                        &mut s,
                    );
                    let mut a = flood.writes.clone();
                    let mut b = halving.writes.clone();
                    a.sort_unstable();
                    b.sort_unstable();
                    assert_eq!(a, b, "fan {k} at slope {slope:?}: the same rises");
                    assert!((flood.put - halving.put).abs() < Gf::ONE);
                    assert_eq!(flood.reach.to_bits(), halving.reach.to_bits());
                    assert!((flood.apex - halving.apex).abs() < gf(1.0e-3));
                    cases += 1;
                }
            }
        }
        assert_eq!(cases, 16);
    }

    /// A plan is stale exactly when a fan laid after the ones it saw raised a node it read or a neighbour of one.
    #[test]
    fn a_fan_plan_is_stale_only_where_a_later_fan_touched_its_ground() {
        let moon = home_moon();
        let lattice = moon.macro_lattice().expect("a lattice");
        let n = lattice.node_count();
        let p = lattice.index(vd_seed::bend::Face::PosZ, 40, 40);
        let ring = lattice.neighbours(p);
        let far = lattice.index(vd_seed::bend::Face::PosZ, 60, 60);
        let mut written = vec![0u32; n];
        written[ring[0] as usize] = 4;
        assert!(fan_stale(&[p], 3, &written, &lattice, None));
        assert!(!fan_stale(&[p], 4, &written, &lattice, None));
        let table: Vec<[u32; 8]> = (0..n as u32).map(|i| lattice.neighbours(i)).collect();
        written[p as usize] = 6;
        assert!(fan_stale(&[p], 5, &written, &lattice, Some(&table)));
        assert!(!fan_stale(&[far], 0, &written, &lattice, Some(&table)));
    }

    /// ★ A MOUTH OVER THE SEA (2026-11-15; `graded_front.md` §10.4): a fan whose mouth node stands 2 km over a flat sea floor
    /// lays its volume in the sea round the mouth — the mouth's node untouched, the apex a fan's, the flood reading the fan
    /// and its ring, not the body — and the flood lays what the halving lays.
    #[test]
    fn a_fan_from_a_mouth_over_the_sea_lays_its_rock_in_front_of_it() {
        let moon = home_moon();
        let lattice = moon.macro_lattice().expect("a lattice");
        let n = lattice.node_count();
        let area: Vec<u64> = (0..n as u32).map(|i| lattice.area_m2(i)).collect();
        let steps = gf(f64::from(Z_STEPS_PER_M));
        let p = lattice.index(vd_seed::bend::Face::PosZ, 40, 44);
        let mut flat = vec![-50 * Z_STEPS_PER_M; n];
        flat[p as usize] = 2_000 * Z_STEPS_PER_M;
        let ground = cells_of(&flat);
        let biggest = area.iter().copied().max().expect("nodes") as f64;
        let mut s = FanScratch::of(n);
        for volume in [2.0e9, 4.0e10, 3.0e11] {
            let v = gf(volume) * steps;
            let mut read = Vec::new();
            let plan = fan_plan(
                &ground,
                &lattice,
                &area,
                p,
                gf(2.0e-4),
                v,
                Gf::ZERO,
                &mut s,
                Some(&mut read),
            );
            assert!(!plan.writes.is_empty());
            assert!(plan.writes.iter().all(|&(x, _)| x != p));
            assert!(plan.put <= v);
            assert!((v - plan.put).to_f64() < (plan.writes.len() as f64 + 1.0) * biggest);
            assert!(
                (0.0..100.0).contains(&plan.apex.to_f64()),
                "{:?}",
                plan.apex
            );
            assert!(read.len() < n / 10, "{}", read.len());
            let halving =
                fan_plan_by_bisection(&ground, &lattice, &area, p, gf(2.0e-4), v, Gf::ZERO, &mut s);
            let mut a = plan.writes.clone();
            let mut b = halving.writes.clone();
            a.sort_unstable();
            b.sort_unstable();
            assert_eq!(a, b);
            assert_eq!(plan.reach.to_bits(), halving.reach.to_bits());
            assert!((plan.apex - halving.apex).abs() < gf(1.0e-3));
        }
    }

    /// ★ THE DELTA'S TOP (B249 item 5): a fan from one mouth on a flat sea floor lays its volume to the sixteenth, stands
    /// over the sea inside its shoreline, round about its mouth, and its surface falls at its slope; a fan too small to fill
    /// the mouth's node to the sea fills that node alone under the sea.
    #[test]
    fn the_delta_fan_lays_its_volume_round_its_mouth() {
        let moon = home_moon();
        let lattice = moon.macro_lattice().expect("a lattice");
        let n = lattice.node_count();
        let area: Vec<u64> = (0..n as u32).map(|i| lattice.area_m2(i)).collect();
        let steps = f64::from(Z_STEPS_PER_M);
        let floor = -50 * Z_STEPS_PER_M;
        let p = lattice.index(vd_seed::bend::Face::PosZ, 40, 40);
        let mut s = FanScratch::of(n);
        let mut z = vec![floor; n];
        let volume = 2.0e12 * steps;
        let (put, reach, _) = fan(
            &mut z,
            &lattice,
            &area,
            p,
            gf(1.0e-3),
            gf(volume),
            Gf::ZERO,
            &mut s,
        );
        let (put, reach) = (put.to_f64(), reach.to_f64());
        let raised: Vec<usize> = (0..n).filter(|&i| z[i] > floor).collect();
        let laid: f64 = raised
            .iter()
            .map(|&i| f64::from(z[i] - floor) * area[i] as f64)
            .sum();
        assert!((laid - put).abs() < 1.0, "{laid} against {put}");
        assert!(put <= volume);
        assert!(volume - put < raised.len() as f64 * area[p as usize] as f64 * 1.1);
        let node_m = lattice.node_m();
        let (mut near_m, mut far_m) = (f64::MAX, 0.0f64);
        assert!(raised.iter().filter(|&&i| z[i] <= 0).count() <= 1);
        for &i in raised.iter().filter(|&&i| z[i] > 0) {
            far_m = far_m.max(f64::from(lattice.chord_m(p, i as u32)));
        }
        for i in 0..n {
            if (z[i] == floor)
                && lattice
                    .neighbours(i as u32)
                    .iter()
                    .any(|&j| (j != NO_NODE) && (z[j as usize] > floor))
            {
                near_m = near_m.min(f64::from(lattice.chord_m(p, i as u32)));
            }
        }
        assert!(far_m <= reach + 1.0);
        assert!(far_m - near_m < 1.5 * node_m, "{near_m} to {far_m} m");
        let far_node = *raised
            .iter()
            .max_by_key(|&&i| lattice.chord_m(p, i as u32))
            .expect("a fan");
        let fall = f64::from(z[p as usize] - z[far_node]) / steps;
        let expect = 1.0e-3 * f64::from(lattice.chord_m(p, far_node as u32));
        assert!((fall - expect).abs() < 1.0, "{fall} against {expect}");
        let mut z = vec![floor; n];
        let small = 0.25 * 50.0 * area[p as usize] as f64 * steps;
        let (put, _, _) = fan(
            &mut z,
            &lattice,
            &area,
            p,
            gf(1.0e-3),
            gf(small),
            Gf::ZERO,
            &mut s,
        );
        assert_eq!((0..n).filter(|&i| z[i] != floor).count(), 1);
        assert!(z[p as usize] < 0);
        assert!((small - put.to_f64()).abs() <= area[p as usize] as f64);
    }

    /// ★ THE WHOLE PASS GIVES THE SAME BYTES ON ANY NUMBER OF CORES (B64): on the wet moon's initial land, a book of rock at
    /// coastal mouths with their water, three passes with the topset and the sink on 1, 2 and 7 threads give the same ground,
    /// loads, cover base, carry and readings bit for bit; rock was laid, some of it as fans.
    #[test]
    fn the_shelf_lays_the_same_bytes_on_any_cores() {
        let moon = home_moon();
        let lattice = moon.macro_lattice().expect("a lattice");
        let words = crate::land::LandWords {
            water_km3: 3_000_000,
            ..home_moon_land_words()
        };
        let land = crate::land::initial_land(&moon, &lattice, &words);
        let start = MacroSolve::from_land(&moon, &land).expect("a state");
        let n = start.node_count();
        // The coastal mouths: sea nodes beside land, every ninth, with rock and water.
        let mouths: Vec<u32> = (0..n as u32)
            .filter(|&i| {
                start.ocean[i as usize]
                    && lattice
                        .neighbours(i)
                        .iter()
                        .any(|&j| (j != NO_NODE) && !start.ocean[j as usize])
            })
            .step_by(9)
            .collect();
        assert!(mouths.len() > 10, "{} mouths", mouths.len());
        let run = |threads: usize| {
            let mut state = start.clone();
            let mut sh = Shelf::of(
                &lattice,
                gf(1.1e7),
                &land,
                300_000_000,
                &state.z,
                ShelfLaws::default(),
            )
            .expect("a shelf");
            let mut fans = 0;
            for pass in 0..3u128 {
                // Every tenth mouth a great river (5·10¹² m³ a pass, enough to fill its block to the sea), the rest 10¹⁰ m³;
                // the water booked over the pass, ~10⁹ m³ a year.
                for (k, &p) in mouths.iter().enumerate() {
                    let m3: u128 = if k % 10 == 0 {
                        5_000_000_000_000
                    } else {
                        10_000_000_000
                    };
                    let e = sh.book.entry(p).or_insert((0, Gf::ZERO));
                    e.0 += m3 * (16 + (k as u128 + pass) % 7);
                    e.1 += gf(1.1e16 * (1.0 + (k % 3) as f64));
                }
                let log = sh.pass(&mut state, gf(1.1e7), threads);
                fans += log.fans.len();
                sh.topset(&mut state);
                sh.sink(&mut state, gf(1.1e7));
            }
            let r = sh.readings;
            (
                state.z,
                state.pending,
                sh.base().to_vec(),
                sh.carry().to_bits(),
                r,
                fans,
            )
        };
        let one = run(1);
        assert!(one.4.laid > Gf::ZERO, "rock was laid");
        assert!(one.5 > 0, "fans were laid");
        assert!(one.4.sunk > Gf::ZERO, "the sink took rock");
        for threads in [2, 7] {
            let other = run(threads);
            assert!(other.0 == one.0, "the same ground on {threads} threads");
            assert!(other.1 == one.1, "the same loads on {threads} threads");
            assert!(other.2 == one.2, "the same cover base on {threads} threads");
            assert_eq!(other.3, one.3, "the same carry on {threads} threads");
            assert_eq!(other.4, one.4, "the same readings on {threads} threads");
        }
    }

    /// ★ THE STORM WAVES' CLIMATE AND A PASS WITH IT GIVE THE SAME BYTES ON ANY NUMBER OF CORES (B64): on the wet moon, sixteen
    /// seasons of synthetic winds (6–10 m/s, turning by the cell) read into each sea block's seas on 1, 2 and 7 threads give
    /// the same heights and periods bit for bit and the same readings; every sea block has a sea, none over the fully
    /// developed one; and a pass with the waves' gain lays the same ground on every count.
    #[test]
    fn the_wave_climate_is_the_same_on_any_cores() {
        let moon = home_moon();
        let lattice = moon.macro_lattice().expect("a lattice");
        let words = crate::land::LandWords {
            water_km3: 3_000_000,
            ..home_moon_land_words()
        };
        let land = crate::land::initial_land(&moon, &lattice, &words);
        let start = MacroSolve::from_land(&moon, &land).expect("a state");
        let mut seasons = SeasonState::new(&lattice, 2);
        let cells = ClimateGrid::new(lattice.radius_m(), CLIMATE_ROWS).len();
        seasons.last_season_winds = (0..16usize)
            .map(|s| crate::seasons::chain::SeasonWinds {
                cell_east: (0..cells).map(|c| gf(6.0 + ((c + s) % 5) as f64)).collect(),
                cell_north: (0..cells)
                    .map(|c| gf(((c * 7 + s) % 9) as f64 - 4.0))
                    .collect(),
                dep_east: vec![gf(0.5); cells],
                dep_north: vec![Gf::ZERO; cells],
                ..Default::default()
            })
            .collect();
        let g = crate::home::HOME_MOON_GRAVITY_MM_S2;
        let mouths: Vec<u32> = (0..start.node_count() as u32)
            .filter(|&i| {
                start.ocean[i as usize]
                    && lattice
                        .neighbours(i)
                        .iter()
                        .any(|&j| (j != NO_NODE) && !start.ocean[j as usize])
            })
            .step_by(7)
            .collect();
        let run = |threads: usize| {
            let mut state = start.clone();
            let mut sh = Shelf::of(
                &lattice,
                gf(1.1e7),
                &land,
                300_000_000,
                &state.z,
                ShelfLaws::default(),
            )
            .expect("a shelf");
            let read = sh
                .wave_climate(&state, &seasons, g, lattice.radius_m(), threads)
                .expect("the waves read");
            let seas: Vec<u64> = sh
                .waves
                .as_ref()
                .expect("the seas")
                .iter()
                .flat_map(|b| b.iter().flat_map(|&(h, t)| [h.to_bits(), t.to_bits()]))
                .collect();
            for (k, &p) in mouths.iter().enumerate() {
                let m3: u128 = if k % 6 == 0 {
                    2_000_000_000_000
                } else {
                    30_000_000_000
                };
                sh.book.insert(p, (m3 * 16, gf(1.1e16)));
            }
            sh.pass(&mut state, gf(1.1e7), threads);
            sh.topset(&mut state);
            (read, seas, state.z, sh.readings)
        };
        let one = run(1);
        assert!(one.0.sea_blocks > 10, "{:?}", one.0);
        assert!(one.0.highest_sea_m > Gf::ZERO);
        // Pierson & Moskowitz's sea at the fastest wind here (10.5 m/s with the departure) bounds every season's.
        let (h_full, _, _) = wave_of(hypot_fenced(gf(10.5), gf(4.0)), gf(1.0e9), gf(0.33));
        assert!(one.0.highest_sea_m <= h_full, "{:?} {h_full:?}", one.0);
        assert!(one.3.laid > Gf::ZERO);
        for threads in [2, 7] {
            let other = run(threads);
            assert_eq!(
                other.0, one.0,
                "the same wave readings on {threads} threads"
            );
            assert!(other.1 == one.1, "the same seas on {threads} threads");
            assert!(other.2 == one.2, "the same ground on {threads} threads");
            assert_eq!(
                other.3, one.3,
                "the same shelf readings on {threads} threads"
            );
        }
    }
}
