//! ★ THE ONE COPY OF THE MACRO SOLVE FOR THE BENCHES (rulings B37, B38; RE-BASED ON PHASE 2 of the ground step, rulings
//! B52–B53): a line-for-line copy of `vd_terrain::solve::solve_full` in which a bench may take ONE ruled law out at a
//! time — IN THE COPY ONLY. Nothing in the game reads this module: the game's solve is `vd_terrain::solve::solve_full`,
//! untouched (the owner, 2026-10-01: no test seams in the game; ruling B38: one bench, the binding rules unbroken).
//! THE CONTROL: with the default [`Laws`] — every law as the game runs it — the copy rebuilds the game's solve bit for
//! bit (the unit test `the_control_is_the_games_own_solve` on the home moon; the belts' bench's `phase2` case against
//! the release gate's pinned home artifact), or nothing a switch prints can be trusted.
//!
//! The copy calls the game's own law functions — the belts ([`vd_terrain::belts::belts`]), the joint law's sweep, the
//! stepped ice, the exact rebound, the landscape's time, the water's own paths, the peak law — so a switch can only take
//! a law OUT, back to the form the game had before it; the bench's own forms of the laws (runs 9–30,
//! `docs/investigation/2026-10-02/phase0_belts_bench.txt`) and the washboard bench's routing variants (rulings B10–B12)
//! ran on the pre-phase-2 erosion and are retired with it (DEFERRED D-TERRAIN-10: the variants return on the joint law
//! when R2 measures D∞, ruling B12).
//!
//! **Example.** The belts' bench solves the home planet in the copy twice — once as the game does, once with the water's
//! own paths taken out — and reads how many of the plateau's rivers end in closed basins each time. Neither run changes
//! a byte of the world the game solves.

use vd_terrain::BodyDefinition;

/// ★ A CANDIDATE UNDER MEASUREMENT, NOT A RULED LAW (2026-10-13, ruling B94 step 2; the macro study's defect 1,
/// `docs/investigation/2026-10-11/macro_rain_rise_study.md`): the rain belt's factor renormalised so its area mean is one —
/// the belt then only moves the supply between latitudes and never removes it. Each band of the circulation is uniform in
/// the sine of the latitude, so the factor's area mean is `sinking + (rising − sinking)·8/15` (0.575) on any body. The
/// bench sets it (`belts_bench … +rain`); off, the copy is the game's. The rain is scaled after the game's climate, the
/// runoff and the aridity follow it; the ice's line does not (a probe, stated).
pub static RAIN_RENORMALISED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// ★ THE COVER'S BASE AS A MARKER — A MEASUREMENT, NOT A LAW OF THE GAME (ruling B222; the sources
/// `docs/investigation/2026-11-10/cover_and_basement_sources.md` §2.7, §3, §5.1): the base of the sedimentary cover is a surface
/// fixed in the rock. It starts at the first ground less an inherited cover, rides every ROCK step (the uplift, the rebound)
/// and never a SURFACE step (the sweeps' cut and deposit, the talus, the ice, the craters, the peak law); where a surface step
/// lays rock on ground standing under the base (the basement bare), the base there becomes the ground it was laid on (a new
/// unconformity). The copy tracks one base for each inherited cover named here, in metres (empty: none tracked). It never
/// changes the ground, so the copy stays the game's whatever it holds.
pub static COVER_BASES_M: std::sync::Mutex<Vec<i32>> = std::sync::Mutex::new(Vec::new());

/// The tracked bases ([`COVER_BASES_M`]) and the ground at their last step.
struct CoverBases {
    covers_m: Vec<i32>,
    bases: Vec<Vec<i32>>,
    mark: Vec<i32>,
    /// The nodes a surface step re-based (rock laid on bare basement), summed over the solve, per cover.
    rebased: Vec<u64>,
    /// The first ground, and the rock's own rise since (every rock step summed), sixteenths: the exhumation is the rise less
    /// the ground's own change (the fold bench's internal zone reads it).
    start: Vec<i32>,
    risen: Vec<i32>,
    /// The tectonic part of the rise (the uplift steps alone, no rebound), sixteenths: the crust's thickening reads it.
    uplifted: Vec<i32>,
}

impl CoverBases {
    fn start(z: &[i32]) -> CoverBases {
        let covers_m = COVER_BASES_M.lock().map(|c| c.clone()).unwrap_or_default();
        let bases = covers_m
            .iter()
            .map(|&c| z.iter().map(|&h| h - c * Z_STEPS_PER_M).collect())
            .collect();
        let mark = if covers_m.is_empty() {
            Vec::new()
        } else {
            z.to_vec()
        };
        let rebased = vec![0; covers_m.len()];
        let start = mark.clone();
        let risen = vec![0; mark.len()];
        let uplifted = vec![0; mark.len()];
        CoverBases {
            covers_m,
            bases,
            mark,
            rebased,
            start,
            risen,
            uplifted,
        }
    }

    /// The ground moved by the surface since the last step: rock laid on bare basement re-bases the cover there.
    fn surface(&mut self, z: &[i32]) {
        if self.covers_m.is_empty() {
            return;
        }
        for (b, count) in self.bases.iter_mut().zip(self.rebased.iter_mut()) {
            for ((b, &m), &h) in b.iter_mut().zip(&self.mark).zip(z) {
                if (h > m) & (m < *b) {
                    *b = m;
                    *count += 1;
                }
            }
        }
        self.mark.copy_from_slice(z);
    }

    /// The rock moved since the last step (an uplift, `tectonic`, or a rebound): the base rides with it.
    fn rock(&mut self, z: &[i32], tectonic: bool) {
        if self.covers_m.is_empty() {
            return;
        }
        if tectonic {
            for ((u, &m), &h) in self.uplifted.iter_mut().zip(&self.mark).zip(z) {
                *u += h - m;
            }
        }
        for b in &mut self.bases {
            for ((b, &m), &h) in b.iter_mut().zip(&self.mark).zip(z) {
                *b += h - m;
            }
        }
        for ((r, &m), &h) in self.risen.iter_mut().zip(&self.mark).zip(z) {
            *r += h - m;
        }
        self.mark.copy_from_slice(z);
    }
}

/// ★ WHERE THE GROUND JUMPS (S0's faults, 2026-11-12; a bench reading on stderr, `VD_BENCH_SPIKES=1`, never part of the
/// solve): after each stage of a pass, the nodes that rose over a kilometre since the stage before, and the most — printed
/// where one rose over four kilometres (the walls the peak law spreads at the relief cap begin as such a rise).
struct Spikes {
    on: bool,
    z: Vec<i32>,
    /// ★ THE STAGES' CLOCK (`VD_BENCH_TIMES`, ruling B253: every calculation on all cores, so first find where the time
    /// goes): the wall time from the last stage's reading to this one's, summed by stage name; the spikes' own scan is
    /// left out.
    clock: Option<(std::time::Instant, Vec<(&'static str, f64)>)>,
}

impl Spikes {
    fn of(z: &[i32]) -> Spikes {
        let on = std::env::var("VD_BENCH_SPIKES").is_ok();
        Spikes {
            on,
            z: if on { z.to_vec() } else { Vec::new() },
            clock: std::env::var("VD_BENCH_TIMES")
                .is_ok()
                .then(|| (std::time::Instant::now(), Vec::new())),
        }
    }

    /// The stages' sums so far, in the order each stage first ran: `name s`.
    fn stage_times(&self) -> String {
        self.clock.as_ref().map_or_else(String::new, |(_, stages)| {
            stages
                .iter()
                .map(|(name, s)| format!("{name} {s:.0} s"))
                .collect::<Vec<_>>()
                .join(", ")
        })
    }

    fn see(&mut self, pass: usize, stage: &'static str, state: &MacroSolve) {
        if let Some((since, stages)) = self.clock.as_mut() {
            let s = since.elapsed().as_secs_f64();
            match stages.iter_mut().find(|(name, _)| *name == stage) {
                Some((_, sum)) => *sum += s,
                None => stages.push((stage, s)),
            }
        }
        self.scan(pass, stage, state);
        if let Some((since, _)) = self.clock.as_mut() {
            *since = std::time::Instant::now();
        }
    }

    fn scan(&mut self, pass: usize, stage: &str, state: &MacroSolve) {
        if !self.on {
            return;
        }
        let (mut most, mut at, mut over) = (0i32, 0usize, 0usize);
        for (i, (&was, &now)) in self.z.iter().zip(&state.z).enumerate() {
            let d = now - was;
            over += usize::from(d > 1_000 * Z_STEPS_PER_M);
            if d > most {
                most = d;
                at = i;
            }
        }
        if most > 4_000 * Z_STEPS_PER_M {
            eprintln!(
                "SPIKE pass {pass} {stage}: {over} nodes rose over 1 km; the most node {at}, {} m, to {} m over the sea (ocean {})",
                most / Z_STEPS_PER_M,
                (state.z[at] - state.sea_z) / Z_STEPS_PER_M,
                state.ocean[at]
            );
        }
        self.z.copy_from_slice(&state.z);
    }
}

/// ★ THE STRATIGRAPHIC COLUMN — A MEASUREMENT, NOT A LAW OF THE GAME (ruling B232 Q1–Q2; the world-move design
/// `docs/investigation/2026-11-11/world_move_outcrop_design.md` §2.2, slice S0): the cover's base marker grown into the
/// column. Per node the cover's base `B` (sixteenths from the ladder radius; zero inherited cover, B232 Q2: it starts at the
/// first ground) and the PRESERVED PACKAGES, oldest first: each the rock one law laid in one pass at that node, with its
/// thickness, the pass that laid it, its setting (the law that laid it), the coarse member's share by that setting's law,
/// and the fold bit. Every ROCK step (the belts' uplift, the sag, the margins, the foredeep, the rebound) moves `B`, and
/// with it the whole column — the packages are stored as thicknesses over `B`, so a rock step never touches them. A
/// SURFACE step down cuts the column from its top (a package emptied is gone: Kolmogorov's preserved increments); below
/// the last package the cut is basement and `B` stays where the cover was (over the ground). A surface step up lays a
/// package, or grows the top one when it is the same pass's and the same setting (its share then the two's mean by
/// thickness — the strict rule, a new package per share byte, is counted: [`Column::merged_other_share`]); rock laid on
/// bare basement re-bases `B` to the ground it was laid on (a new unconformity). THE SEA FLOOR'S SINK thins the marine
/// packages in proportion (the floor recycled takes its whole column: Parsons' area–age law read per node). The fold bit is
/// set on every package standing at a belt node when its belt's window opens (`belts.start_yr`). On only when the bench
/// asks; it never changes the ground, so the copy stays the game's whatever it holds.
pub static COLUMN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The settings a package records (three bits): the law that laid it.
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

/// ★ THE PACKAGE IS A FORMATION OF ONE DEPOSITIONAL SYSTEM (S0's faults 2 and 3, 2026-11-12;
/// `docs/investigation/2026-11-12/s0_column_faults.md` §2–§3). S0 began a package at every pass a law laid rock in — 6.4 a
/// node, most of them a few metres of the same sea floor's mud laid pass after pass — and keyed each by the node's own
/// setting, so the river, the lake and the closed basin, the shelf and the deep sea of one pass were different packages
/// node by node, and their contacts ran on the lattice. A package is now a FORMATION: the conformable succession one
/// depositional system laid — on LAND (the sweep: the rivers' deposit, the lakes' and the closed bodies' fills,
/// [`LAW_LAND`]), in the SEA (law 4 and anything laid under the connected sea, [`LAW_MARINE`]), the craters' ejecta, the
/// talus and the peak law's debris, the ice's till. It grows while the same system lays on it; a new formation begins where
/// another system lays, where the fold bit differs, and over an UNCONFORMITY — rock laid after a cut took a whole package
/// away (an erosion surface into older rock; a cut that stays inside the top formation is a scour within it, Kolmogorov's
/// preserved increments). Inside a formation the setting is not a class but the law's own FIELDS, carried as the
/// thickness-weighted mean of what was laid: the coarse member's share (the channel belt's sand on land, the shoreface's
/// sand by Hallermeier's closure over the depth in the sea) and the evaporite's share (a closed body whose air's demand
/// passes its rain). The outcrop rule interpolates both with the drawn ground's kernel, so a river's sand, a lake's mud, an
/// evaporite pan, the shelf's sand and the deep sea's mud meet where the fields cross, never on a node's edge (B233).
pub const LAW_LAND: u8 = SETTING_RIVER;
pub const LAW_MARINE: u8 = SETTING_SHELF;
/// The column file's mark for the formations' form ([`Column::to_bytes`]).
pub const COLUMN_FORMATIONS_MAGIC: u32 = u32::from_le_bytes(*b"COL2");

/// ★ THE SHOREFACE'S CLOSURE DEPTH on Earth's open coasts, metres — a NAMED EARTH CALIBRATION, MARKED (Hallermeier 1981's
/// `d_l = 2.28·H_e − 68.5·H_e²/(g·T_e²)` at H_e ≈ 4 m, T_e ≈ 10 s, from memory [M]): the shelf package's sand share is one
/// above it and falls as `d_c/depth` below it (a stated bench form); where its byte reaches nought (about 510 closure depths)
/// the package is the deep sea's. A wave's height scales as `U²/g`, so the depth goes as Earth's gravity over the body's; the
/// body's own wind (the climate's wind speed, not in the copy's climate) is OWED.
pub const CLOSURE_DEPTH_EARTH_M: f64 = 8.0;

/// One preserved package of the column ([`COLUMN`]): a formation ([`LAW_LAND`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Package {
    /// Its thickness, sixteenths of a metre (over the package under it, or over `B`).
    pub thick: i32,
    /// The last pass that laid rock in it, and the first.
    pub age: u16,
    pub first: u16,
    /// The depositional system ([`SETTING_MASK`]: [`LAW_LAND`], [`LAW_MARINE`], [`SETTING_EJECTA`], [`SETTING_TALUS`],
    /// [`SETTING_TILL`]) and the fold bit ([`PACKAGE_FOLDED`]).
    pub setting: u8,
    /// The coarse member's share, `0..=255` (the channel belt's or the shoreface's sand), and the evaporite's.
    pub share: u8,
    pub evap: u8,
}

/// The law that laid a surface step's rock, with what its setting's rule reads.
enum Lay<'a> {
    /// A crater's rim and blanket.
    Ejecta,
    /// The talus and the peak law's debris.
    Talus,
    /// The ice.
    Till,
    /// The sweep: the rivers' deposit on open land, the lakes' and the closed bodies' fills.
    Sweep {
        basins: Option<&'a vd_terrain::solve::Basins>,
        climate: &'a vd_terrain::climate::Climate,
        gravity_mm_s2: u32,
    },
    /// Law 4 on the sea floor.
    Shelf { gravity_mm_s2: u32 },
    /// Law 4's delta tops over the sea's level (B249 item 5): the rivers' delta plain.
    Topset { gravity_mm_s2: u32 },
}

/// The column's state over the solve ([`COLUMN`]).
#[derive(Clone, Debug)]
pub struct Column {
    /// The cover's base, sixteenths from the ladder radius.
    pub base: Vec<i32>,
    /// Each node's packages, oldest first.
    pub stack: Vec<Vec<Package>>,
    mark: Vec<i32>,
    /// Each node's top laid since a cut took a whole package away (an unconformity under the next lay: a new formation).
    exposed: Vec<bool>,
    /// Lays that began a new formation over an unconformity (counted).
    pub unconformities: u64,
    /// The rock laid by setting (m³), the cover the surface steps cut (m³), the sink's take from the column (m³).
    pub laid_m3: [f64; 8],
    pub cut_m3: f64,
    pub sunk_m3: f64,
    /// Re-basings (rock laid on bare basement under the old base), merges inside one pass and setting whose share byte
    /// differed, and the belt nodes folded (once each window).
    pub rebased: u64,
    pub merged_other_share: u64,
    pub folded_nodes: u64,
    /// Packages joined to the one over them at a pass's end, thinner than [`COLUMN_JOIN_UNDER`].
    pub joined: u64,
    /// ★ R1 (ruling B239 item 4; `docs/investigation/2026-11-11/sea_level_history_sources.md` §9), a reading beside the
    /// column: each pass's end year, the sea's level (m over the ladder radius), the land's share of the globe and the land's
    /// shares within 50 / 100 / 200 / 400 m over the running sea; and every [`SEA_SAMPLE_STRIDE`]th node's height over the
    /// sea each pass (whole metres, clamped to i16), to read at the end the bare platforms' height over the sea through the
    /// history.
    pub sea_passes: Vec<[f64; 7]>,
    pub sea_sample: Vec<i16>,
}

/// The nodes R1's history samples: every this many by index.
pub const SEA_SAMPLE_STRIDE: usize = 16;

/// ★ THE COLUMN'S RESOLUTION, sixteenths: a package thinner than half a metre joins the package over it at each pass's end
/// (the sum over `B` kept exactly) — the record's own rounding to whole metres joins such a package the same way, and the
/// sea floor's sink thins every old package by a share a pass, which integer sixteenths would keep forever as dust.
pub const COLUMN_JOIN_UNDER: i32 = 8;

impl Column {
    fn start(z: &[i32]) -> Option<Column> {
        COLUMN
            .load(std::sync::atomic::Ordering::Relaxed)
            .then(|| Column {
                base: z.to_vec(),
                stack: vec![Vec::new(); z.len()],
                mark: z.to_vec(),
                exposed: vec![false; z.len()],
                unconformities: 0,
                laid_m3: [0.0; 8],
                cut_m3: 0.0,
                sunk_m3: 0.0,
                rebased: 0,
                merged_other_share: 0,
                folded_nodes: 0,
                joined: 0,
                sea_passes: Vec::new(),
                sea_sample: Vec::new(),
            })
    }

    /// The rock moved since the last step: `B` rides it, and the packages over it.
    fn rock(&mut self, z: &[i32]) {
        for ((b, m), &h) in self.base.iter_mut().zip(self.mark.iter_mut()).zip(z) {
            *b += h - *m;
            *m = h;
        }
    }

    /// The depositional system and its fields of the rock `lay` laid at node `i` (the ground before `before`, after
    /// `state.z[i]`): `(system, sand share, evaporite share)` ([`LAW_LAND`]).
    fn setting_of(lay: &Lay<'_>, state: &MacroSolve, i: usize, before: i32) -> (u8, u8, u8) {
        // The sea floor's rock by the depth it was laid at (the ground's own field, never the crust's plate-bisector
        // edges): the shoreface's sand share, falling to the deep sea's pelagic mud.
        let shelf = |gravity_mm_s2: u32| -> (u8, u8, u8) {
            let closure = CLOSURE_DEPTH_EARTH_M * 9_807.0 / f64::from(gravity_mm_s2.max(1));
            let depth = f64::from(state.sea_z - state.z[i]) / f64::from(Z_STEPS_PER_M);
            let share = ((closure / depth.max(closure)).clamp(0.0, 1.0) * 255.0).round() as u8;
            (LAW_MARINE, share, 0)
        };
        // The channel belt's share of the node: Leopold & Maddock's width at the node's discharge (gravity-scaled as the
        // width law), widened to Leopold & Wolman's meander belt of 2.7 widths.
        let belt = |gravity_mm_s2: u32| -> (u8, u8, u8) {
            let q_m3_s = state.discharge[i] as f64 / 1_000.0 / YEAR_S;
            let width_m = 3.9 * q_m3_s.sqrt() * f64::from(gravity_mm_s2) / 9_807.0;
            let belt = 2.7 * width_m / (state.area[i].max(1) as f64).sqrt();
            (LAW_LAND, (belt.clamp(0.0, 1.0) * 255.0).round() as u8, 0)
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
                    // A closed body hands nothing on: evaporite where the air's demand passes the rain (B232; the design §2.2).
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
    fn surface(&mut self, state: &MacroSolve, pass: usize, lay: &Lay<'_>) {
        let age = pass as u16;
        for i in 0..state.z.len() {
            let (before, now) = (self.mark[i], state.z[i]);
            if now == before {
                continue;
            }
            self.mark[i] = now;
            let a = state.area[i].max(1) as f64 / f64::from(Z_STEPS_PER_M);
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
                    self.cut_m3 += f64::from(t) * a;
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
            self.laid_m3[usize::from(setting)] += f64::from(d) * a;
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
    /// proportion (the shelf's sink reads the cover that stands, [`Shelf::base`]), any rest from the top.
    fn sink(&mut self, state: &MacroSolve) {
        let marine = |_: &Package| true;
        for i in 0..state.z.len() {
            let (before, now) = (self.mark[i], state.z[i]);
            if now == before {
                continue;
            }
            self.mark[i] = now;
            let a = state.area[i].max(1) as f64 / f64::from(Z_STEPS_PER_M);
            let stack = &mut self.stack[i];
            let mut take = i64::from(before - now);
            assert!(take > 0, "the sink only takes");
            self.sunk_m3 += take as f64 * a;
            let held: i64 = stack
                .iter()
                .filter(|p| marine(p))
                .map(|p| i64::from(p.thick))
                .sum();
            if held > 0 {
                let want = take.min(held);
                let mut given = 0i64;
                for p in stack.iter_mut().filter(|p| marine(p)) {
                    let r = i64::from(p.thick) * want / held;
                    p.thick -= r as i32;
                    given += r;
                }
                let mut left = want - given;
                for p in stack.iter_mut().rev().filter(|p| marine(p)) {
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

    /// R1's reading at a pass's end ([`Column::sea_passes`]).
    fn sea_reading(&mut self, state: &MacroSolve, t1: u64) {
        let steps = f64::from(Z_STEPS_PER_M);
        let (mut all, mut land) = (0.0f64, 0.0f64);
        let mut within = [0.0f64; 4];
        for (i, &z) in state.z.iter().enumerate() {
            let a = state.area[i] as f64;
            all += a;
            if !state.ocean[i] && (z > state.sea_z) {
                land += a;
                let over = f64::from(z - state.sea_z) / steps;
                for (w, band) in within.iter_mut().zip([50.0, 100.0, 200.0, 400.0]) {
                    if over <= band {
                        *w += a;
                    }
                }
            }
        }
        let per = |x: f64| if land > 0.0 { x / land } else { 0.0 };
        self.sea_passes.push([
            t1 as f64,
            f64::from(state.sea_z) / steps,
            land / all.max(1.0),
            per(within[0]),
            per(within[1]),
            per(within[2]),
            per(within[3]),
        ]);
        for i in (0..state.z.len()).step_by(SEA_SAMPLE_STRIDE) {
            let over = (state.z[i] - state.sea_z) / Z_STEPS_PER_M;
            self.sea_sample
                .push(over.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16);
        }
    }

    /// The pass's end: each package under [`COLUMN_JOIN_UNDER`] joins the one over it (the top package stays).
    fn consolidate(&mut self) {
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
    fn fold(&mut self, belts: &Belts, t0: u64, t1: u64) {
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

    /// The column as one file: the mark [`COLUMN_FORMATIONS_MAGIC`], `n` (u32), each node's `B` (i32 sixteenths), each
    /// node's package count (u32), then every package oldest first, node by node: its thickness (i32 sixteenths), last pass
    /// (u16), setting byte and share (u8 each); then, in the same order, every package's first pass (u16) and evaporite share
    /// (u8). (S0's file had no mark and no second block.)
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

/// ★ THE ACCOMMODATION LAWS UNDER MEASUREMENT — CANDIDATES THE BENCH ADDS, NOT LAWS OF THE GAME (ruling B223; the sources
/// `docs/investigation/2026-11-10/cover_and_basement_sources.md` §2.1–§2.4, §2.7): the solve only REMOVES rock, so the cover
/// survives only in closed hollows; on the Earth the ground also SINKS and fills. One bit a law, benched one at a time; zero is
/// the game's solve. [`ACCOMMODATION_SAG`] is the first.
pub static ACCOMMODATION: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// ★ LAW 1, THE THERMAL SAG AFTER THE RAISE (McKenzie 1978, as restated in full by Angevine, Heller & Paola 1990 ch. 4 and
/// Royden, Sclater & Von Herzen 1980; the cratonic basins and platforms by Allen & Armitage 2012 and Xie & Heller 2009): a plate's
/// last raise (the reworking law, [`raise_times`]) stretches its lithosphere by `β`; the crust's thinning sinks it at once (the
/// syn-rift term `S_i`) and the lithosphere's cooling sinks it after (`S_t`, time constant `τ = a²/(π²κ)`). Both are written
/// AIR-LOADED (the water's density out: the solve's sea is no load, and the rebound loads whatever fills the hole):
/// `S_i = a(1 − 1/β)[(ρm − ρc)(tc/a)(1 − αT₁tc/(2a)) − αT₁ρm/2] / [ρm(1 − αT₁)]`,
/// `S_t(t) = (4aαT₁/π²)(β/π)sin(π/β)(1 − e^(−t/τ))`. A plate the law never raised (its raise the body's own age — every plate of
/// a stagnant lid) never stretched: no sag. The sag scales with the node's crust share (the ocean floor's own cooling is its
/// depth law already). It moves the ROCK (the cover's base rides it) and loads nothing itself.
pub const ACCOMMODATION_SAG: u32 = 1;

/// ★ LAW 2, THE RIFTED MARGIN'S THERMAL SAG (McKenzie 1978 on the margin's own stretch; Sleep 1971's Atlantic shelf, Royden,
/// Sclater & Von Herzen 1980): a continent's edge where no boundary moves the ground (no belt, trench, arc, ridge or rift: the
/// ocean opened there long ago) is a rifted margin whose crust the land already thins by its crust share — the syn-rift sag is in
/// the land's Airy height. Its post-rift cooling is not: the stretch is the crust's own thinning, `β = t_c / t(S)` with
/// `t(S) = t_o + (t_c − t_o)·S` the land's own column, and the margin sinks `S·S_t(β)` after its plate's raise (weighted by the
/// share as law 1, so it fades to nothing at the ocean, whose floor keeps its own depth law, and in the interior, where `β` is
/// one). Additive to law 1 where both are on.
pub const ACCOMMODATION_MARGIN: u32 = 2;

/// The sag's named Earth calibrations (Angevine, Heller & Paola 1990, their constants for McKenzie 1978): the lithosphere's
/// thickness `a` (scaled, as the crust's, by the body's relief cap over Earth's), the volume expansion `α`, the asthenosphere's
/// temperature `T₁`, the thermal diffusivity `κ`. The densities are the game's own ([`vd_terrain::land`]).
pub const SAG_PLATE_M: f64 = 125_000.0;
pub const SAG_EXPANSION_PER_K: f64 = 3.28e-5;
pub const SAG_MANTLE_K: f64 = 1_333.0;
pub const SAG_DIFFUSIVITY_M2_S: f64 = 8.0e-7;

/// ★ THE STRETCH `β`, A NAMED SCATTER (an unrecoverable history, ruling T9): the cratonic basins' fitted stretch runs to 1.5
/// (Xie & Heller 2009: β 1.1–1.5; Allen & Armitage 2012: 1.05–1.2 in the Hudson Bay, under 1.6 in West Siberia), the shields
/// none — `β` uniform on `[1, SAG_BETA_MAX]` over the body, smooth at the basins' own size: the zero-isopach areas run from
/// 10⁵ to 3.5 × 10⁶ km² (Allen & Armitage 2012), whose geometric mean (5.9 × 10⁵ km²) is a disc 868 km across — the field's
/// cell ([`SAG_BASIN_M`]).
pub const SAG_BETA_MAX: f64 = 1.5;
pub const SAG_BASIN_M: f64 = 868_000.0;

/// One year in seconds (the Julian year).
const YEAR_S: f64 = 31_557_600.0;

/// The sag of each node over the solve ([`ACCOMMODATION_SAG`]): its stretch and its stretch time, and what it has sunk so far.
struct Sag {
    /// The node's air-loaded syn-rift sag and its final thermal sag, metres, already times its crust share (zero: none).
    rift_m: Vec<f64>,
    thermal_m: Vec<f64>,
    /// The node's stretch time, years from the solve's start.
    at_yr: Vec<u64>,
    tau_yr: f64,
    /// What each node has sunk so far, sixteenths (negative).
    applied: Vec<i32>,
    /// The stretch at each node (the map's reading).
    beta: Vec<f64>,
}

/// A 64-bit mix (SplitMix64's finaliser).
fn mix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Smooth value noise in `[0, 1)` at a point measured in cells (trilinear over the eight corners, the quintic fade).
fn value_noise(seed: u64, p: vd_core::glam::DVec3) -> f64 {
    // ★ Gradient noise (Perlin 2002's improved form: a hashed edge direction at each lattice corner, the quintic fade):
    // the value noise first drawn here showed the lattice's squares in the stretch field (a bench defect, 2026-11-10).
    use vd_core::glam::DVec3;
    const DIRECTIONS: [[f64; 3]; 12] = [
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
        [1.0, -1.0, 0.0],
        [-1.0, -1.0, 0.0],
        [1.0, 0.0, 1.0],
        [-1.0, 0.0, 1.0],
        [1.0, 0.0, -1.0],
        [-1.0, 0.0, -1.0],
        [0.0, 1.0, 1.0],
        [0.0, -1.0, 1.0],
        [0.0, 1.0, -1.0],
        [0.0, -1.0, -1.0],
    ];
    let base = p.floor();
    let f = p - base;
    let fade = |t: f64| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    let (u, v, w) = (fade(f.x), fade(f.y), fade(f.z));
    let corner = |dx: i64, dy: i64, dz: i64| {
        let mut h = mix64(seed);
        for c in [base.x as i64 + dx, base.y as i64 + dy, base.z as i64 + dz] {
            h = mix64(h ^ c as u64);
        }
        let g = DIRECTIONS[(h % 12) as usize];
        DVec3::new(g[0], g[1], g[2]).dot(f - DVec3::new(dx as f64, dy as f64, dz as f64))
    };
    let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
    let x00 = lerp(corner(0, 0, 0), corner(1, 0, 0), u);
    let x10 = lerp(corner(0, 1, 0), corner(1, 1, 0), u);
    let x01 = lerp(corner(0, 0, 1), corner(1, 0, 1), u);
    let x11 = lerp(corner(0, 1, 1), corner(1, 1, 1), u);
    lerp(lerp(x00, x10, v), lerp(x01, x11, v), w)
}

impl Sag {
    fn of(
        body: &BodyDefinition,
        lattice: &vd_terrain::macro_lattice::MacroLattice,
        land: &vd_terrain::land::Land,
        raise_yr: &[u64],
        age_yr: u64,
    ) -> Option<Sag> {
        use vd_terrain::land::{
            CONTINENTAL_CRUST_DENSITY_KGM3, EARTH_CONTINENTAL_CRUST_M, EARTH_RELIEF_CAP_M,
            MANTLE_DENSITY_KGM3,
        };
        let laws = ACCOMMODATION.load(std::sync::atomic::Ordering::Relaxed);
        if laws & (ACCOMMODATION_SAG | ACCOMMODATION_MARGIN) == 0 {
            return None;
        }
        let n = lattice.node_count();
        let cap_ratio = vd_terrain::land::relief_cap_m(body) / EARTH_RELIEF_CAP_M;
        let a = SAG_PLATE_M * cap_ratio;
        let at1 = SAG_EXPANSION_PER_K * SAG_MANTLE_K;
        let (rm, rc) = (MANTLE_DENSITY_KGM3, CONTINENTAL_CRUST_DENSITY_KGM3);
        let pi = std::f64::consts::PI;
        let tau_yr = a * a / (pi * pi * SAG_DIFFUSIVITY_M2_S) / YEAR_S;
        let e0 = 4.0 * a * at1 / (pi * pi);
        // The stretch field: the noise at the basins' cell, ranked to a uniform share over the body's nodes.
        let radius = body.radius_m();
        let seed = mix64(body.seed() ^ 0x5A61_6753_4167_0001);
        let mut beta = vec![1.0; n];
        if laws & ACCOMMODATION_SAG != 0 {
            let raw: Vec<f64> = (0..n as u32)
                .map(|k| {
                    value_noise(
                        seed,
                        crate::earth::dir_of(lattice, k) * (radius / SAG_BASIN_M),
                    )
                })
                .collect();
            let mut order: Vec<u32> = (0..n as u32).collect();
            order.sort_by(|&x, &y| raw[x as usize].total_cmp(&raw[y as usize]).then(x.cmp(&y)));
            for (rank, &k) in order.iter().enumerate() {
                beta[k as usize] = 1.0 + (SAG_BETA_MAX - 1.0) * (rank as f64 + 0.5) / n as f64;
            }
        }
        let t_o = vd_terrain::land::EARTH_OCEANIC_CRUST_M * cap_ratio;
        let freeboard = land.freeboard_factor.to_f64();
        let mut rift_m = vec![0.0; n];
        let mut thermal_m = vec![0.0; n];
        let mut at_yr = vec![0u64; n];
        for k in 0..n {
            let p = usize::from(land.plate[k]);
            if raise_yr[p] >= age_yr {
                beta[k] = 1.0;
                continue;
            }
            let share = f64::from(land.crust[k]) / 255.0;
            let b = beta[k];
            let tc = EARTH_CONTINENTAL_CRUST_M
                * cap_ratio
                * land.plates[p].crust_scatter.to_f64()
                * freeboard;
            let syn = a
                * (1.0 - 1.0 / b)
                * ((rm - rc) * (tc / a) * (1.0 - at1 * tc / (2.0 * a)) - at1 * rm / 2.0)
                / (rm * (1.0 - at1));
            rift_m[k] = share * syn;
            thermal_m[k] = share * e0 * (b / pi) * (pi / b).sin();
            if (laws & ACCOMMODATION_MARGIN != 0) & (land.uplift[k] == 0) & (share < 1.0) {
                let bm = tc / (t_o + (tc - t_o) * share);
                thermal_m[k] += share * e0 * (bm / pi) * (pi / bm).sin();
            }
            at_yr[k] = age_yr - raise_yr[p];
        }
        Some(Sag {
            rift_m,
            thermal_m,
            at_yr,
            tau_yr,
            applied: vec![0; n],
            beta,
        })
    }

    /// Each node's sag at `t`, metres down.
    fn at(&self, t: u64) -> Vec<f64> {
        (0..self.rift_m.len())
            .map(|k| {
                let at = self.at_yr[k];
                if (t <= at) | ((self.rift_m[k] == 0.0) & (self.thermal_m[k] == 0.0)) {
                    return 0.0;
                }
                self.rift_m[k]
                    + self.thermal_m[k] * (1.0 - (-((t - at) as f64) / self.tau_yr).exp())
            })
            .collect()
    }

    /// The pass `[t0, t1)`: each node sinks to its sag at `t1` (whole sixteenths, the remainder carried by the running total).
    fn step(&mut self, z: &mut [i32], t1: u64) {
        for (k, (h, applied)) in z.iter_mut().zip(self.applied.iter_mut()).enumerate() {
            let at = self.at_yr[k];
            if (t1 <= at) | ((self.rift_m[k] == 0.0) & (self.thermal_m[k] == 0.0)) {
                continue;
            }
            let t = (t1 - at) as f64;
            let sag_m = self.rift_m[k] + self.thermal_m[k] * (1.0 - (-t / self.tau_yr).exp());
            let target = -(sag_m * f64::from(Z_STEPS_PER_M)).round() as i32;
            *h += target - *applied;
            *applied = target;
        }
    }
}

/// ★ LAW 3, THE FOREDEEP: THE BELT'S WEIGHT BENDS THE PLATE BEFORE IT (Garfunkel & Greiling 2002 after Hetényi and Nadai; the
/// point load on a thin elastic plate over a fluid, Brotchie & Silvester 1969, Turcotte & Schubert 2014 §3): each pass the wedge's
/// rise is a load `P = ρc·g·ΔV` on its plate, which deflects every point at distance `r` by
/// `w(r) = −P·α²/(2πD)·kei(r/α)`, `α = (D/(ρm·g))^(1/4)` (the hole AIR-filled: whatever fills it loads the plate through the
/// solve's own rebound), `D = E·Te³/(12(1 − ν²))` from the body's elastic thickness; the deflection reaches zero near 3.9α and
/// rises in a low bulge beyond. THE LOAD BENDS ONLY THE PLATE IT STANDS ON: a plate's edge is a break (the trench, a ridge, a
/// suture), so the kernel is walked inside the loaded plate alone and scaled so that plate takes the load's whole volume
/// (`ρc/ρm` of it) — at a straight edge the scale is two, the broken plate's gain over the continuous one (Turcotte & Schubert
/// §3.18: `w₀ = V₀α³/(4D)` against `V₀α³/(8D)`). The belt's own nodes keep the surface its law gives them; the deflection moves
/// the ground no boundary moves (the foreland, the plains, the open ocean floor), so the trench, arcs, ridges and rifts keep
/// their profiles. The wedge's material that would fill its own deflection is not counted (a stated simplification: the load
/// is the surface rise).
pub const ACCOMMODATION_FOREDEEP: u32 = 4;

/// ★ RULING B224 Q8 (a), THE FREEBOARD AFTER THE SAG — bench only, with [`ACCOMMODATION_SAG`]: the freeboard law (Wise 1974)
/// is measured on Earth's COOLED continents, so it balances the first land as it will stand at the present, after the sag
/// the solve then applies over the history: the land copy's freeboard reads [`PRESENT_SAG_M`], the sag is read again on
/// the land it gives (its crust thickness follows the factor), twice.
pub const ACCOMMODATION_FREEBOARD_AFTER_SAG: u32 = 32;

/// The sag each node will have reached at the present, metres down, which the land copy's freeboard law reads (empty: none).
pub static PRESENT_SAG_M: std::sync::Mutex<Vec<f64>> = std::sync::Mutex::new(Vec::new());

/// The kernel's reach in flexural parameters: `|kei|` at 12 is under 0.01 % of `kei(0)`, and the deflection inside it holds the
/// load's whole volume to 0.1 % (the unit test; at 8 it missed 0.7 %).
const FOREDEEP_REACH_ALPHAS: f64 = 12.0;

/// Kelvin's function `kei x` by its ascending series (Abramowitz & Stegun 1964, 9.9.12 with ν = 0); exact to the doubles' precision
/// over the kernel's reach.
fn kei(x: f64) -> f64 {
    if x < 1.0e-12 {
        return -std::f64::consts::FRAC_PI_4;
    }
    let q = x * x / 4.0;
    let q2 = q * q;
    let (mut ber, mut bei, mut tail) = (0.0, 0.0, 0.0);
    let (mut t_ber, mut t_bei) = (1.0, q);
    // ψ(2k + 2) at k = 0: 1 − γ.
    let mut psi = 1.0 - 0.577_215_664_901_532_9;
    for k in 0..60 {
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        ber += sign * t_ber;
        bei += sign * t_bei;
        tail += sign * psi * t_bei;
        let kk = f64::from(k);
        t_ber *= q2 / ((2.0 * kk + 1.0) * (2.0 * kk + 2.0)).powi(2);
        t_bei *= q2 / ((2.0 * kk + 2.0) * (2.0 * kk + 3.0)).powi(2);
        psi += 1.0 / (2.0 * kk + 2.0) + 1.0 / (2.0 * kk + 3.0);
        if (t_ber.abs() < 1.0e-20) & (t_bei.abs() < 1.0e-20) {
            break;
        }
    }
    -(x / 2.0).ln() * bei - std::f64::consts::FRAC_PI_4 * ber + tail
}

/// The foredeep's state over the solve ([`ACCOMMODATION_FOREDEEP`]).
struct Foredeep {
    coarse: vd_terrain::macro_lattice::MacroLattice,
    /// Each node's block on the coarse level, and the coarse nodes' directions.
    parent: Vec<u32>,
    coarse_dir: Vec<vd_core::glam::DVec3>,
    radius_m: f64,
    alpha_m: f64,
    /// `ρc·g·α²/(2πD)`: the deflection per cubic metre of load per unit of `−kei`.
    per_m3: f64,
    /// Each node's plate: the load bends the plate it stands on.
    plate: Vec<u8>,
    /// Each coarse block's plates and the area each holds in it, m².
    coarse_plates: Vec<Vec<(u8, f64)>>,
    /// Each loaded (block, plate)'s reach: the plate's coarse blocks within the kernel's reach, walked through the plate, with
    /// their `−kei(r/α)` scaled by the plate's gain (built on first load).
    reach: std::collections::BTreeMap<(u32, u8), Vec<(u32, f64)>>,
    /// The deflection so far at each coarse block, metres down, per loaded plate.
    w_c: std::collections::BTreeMap<u8, Vec<f64>>,
    /// The nodes the deflection moves, and what each has moved so far (sixteenths, down negative).
    open: Vec<bool>,
    applied: Vec<i32>,
    /// The readings: each reach's gain, the load's volume (m³) and the loads no plate could take.
    gains: Vec<f64>,
    load_m3: f64,
    lost_m3: f64,
}

impl Foredeep {
    fn of(
        body: &BodyDefinition,
        lattice: &vd_terrain::macro_lattice::MacroLattice,
        land: &vd_terrain::land::Land,
        belts: &Belts,
        words: &SolveWords,
    ) -> Option<Foredeep> {
        use vd_terrain::land::{
            CONTINENTAL_CRUST_DENSITY_KGM3, MANTLE_DENSITY_KGM3, POISSON_RATIO, YOUNG_MODULUS_PA,
        };
        if ACCOMMODATION.load(std::sync::atomic::Ordering::Relaxed) & ACCOMMODATION_FOREDEEP == 0 {
            return None;
        }
        let g = f64::from(body.facts().gravity_mm_s2) / 1_000.0;
        let te = f64::from(words.elastic_thickness_m);
        let d = YOUNG_MODULUS_PA * te * te * te / (12.0 * (1.0 - POISSON_RATIO * POISSON_RATIO));
        let alpha_m = (d / (MANTLE_DENSITY_KGM3 * g)).sqrt().sqrt();
        // The coarse level whose node is nearest half the flexural parameter.
        let mut k = 0u32;
        let mut best = f64::MAX;
        let mut level = 0u32;
        while let Some(c) = lattice.coarser(level) {
            let off = (c.node_m() - alpha_m / 2.0).abs();
            if off < best {
                best = off;
                k = level;
            }
            level += 1;
        }
        let coarse = lattice.coarser(k)?;
        let n = lattice.node_count();
        let parent: Vec<u32> = (0..n as u32)
            .map(|node| {
                let (face, i, j) = lattice.split(node);
                coarse.index(face, i >> k, j >> k)
            })
            .collect();
        let coarse_dir: Vec<vd_core::glam::DVec3> = (0..coarse.node_count() as u32)
            .map(|c| crate::earth::dir_of(&coarse, c))
            .collect();
        let mut coarse_plates: Vec<Vec<(u8, f64)>> = vec![Vec::new(); coarse.node_count()];
        for node in 0..n {
            let here = &mut coarse_plates[parent[node] as usize];
            let p = land.plate[node];
            let a = lattice.area_m2(node as u32) as f64;
            match here.iter_mut().find(|(q, _)| *q == p) {
                Some((_, sum)) => *sum += a,
                None => here.push((p, a)),
            }
        }
        let open: Vec<bool> = (0..n)
            .map(|i| (land.uplift[i] == 0) & (belts.total[i] <= 0))
            .collect();
        eprintln!(
            "  the foredeep: α {:.1} km (Te {:.0} km), the kernel on the coarse level of {:.1} km, {} coarse blocks",
            alpha_m / 1_000.0,
            te / 1_000.0,
            coarse.node_m() / 1_000.0,
            coarse.node_count()
        );
        Some(Foredeep {
            coarse,
            parent,
            coarse_dir,
            radius_m: body.radius_m(),
            alpha_m,
            per_m3: CONTINENTAL_CRUST_DENSITY_KGM3 * g * alpha_m * alpha_m
                / (2.0 * std::f64::consts::PI * d),
            plate: land.plate.clone(),
            coarse_plates,
            reach: std::collections::BTreeMap::new(),
            w_c: std::collections::BTreeMap::new(),
            open,
            applied: vec![0; n],
            gains: Vec::new(),
            load_m3: 0.0,
            lost_m3: 0.0,
        })
    }

    /// The area plate `p` holds in coarse block `c`, m² (none where it holds nothing).
    fn area_on(&self, c: u32, p: u8) -> Option<f64> {
        self.coarse_plates[c as usize]
            .iter()
            .find(|(q, _)| *q == p)
            .map(|&(_, a)| a)
    }

    /// Plate `p`'s coarse blocks within the kernel's reach of `b`, walked through the plate over the coarse lattice's seam
    /// table, with their `−kei(r/α)` scaled so the plate takes the whole volume (`∫ −kei(r/α) dA = 2πα²` over the open plane),
    /// and that scale. Empty where the plate's part of the kernel holds no positive volume.
    fn reach_of(&self, b: u32, p: u8) -> (Vec<(u32, f64)>, f64) {
        use vd_terrain::macro_lattice::NO_NODE;
        let reach_m = FOREDEEP_REACH_ALPHAS * self.alpha_m;
        let mut seen = std::collections::BTreeSet::from([b]);
        let mut front = vec![b];
        let mut out = Vec::new();
        let mut held = 0.0;
        while !front.is_empty() {
            let mut next = Vec::new();
            for c in front {
                let r = (self.coarse_dir[c as usize] - self.coarse_dir[b as usize]).length()
                    * self.radius_m;
                let Some(area) = self.area_on(c, p) else {
                    continue;
                };
                if r > reach_m {
                    continue;
                }
                let kernel = -kei(r / self.alpha_m);
                held += kernel * area;
                out.push((c, kernel));
                for nb in self.coarse.neighbours(c) {
                    if (nb != NO_NODE) && seen.insert(nb) {
                        next.push(nb);
                    }
                }
            }
            front = next;
        }
        if held <= 0.0 {
            return (Vec::new(), 0.0);
        }
        let gain = 2.0 * std::f64::consts::PI * self.alpha_m * self.alpha_m / held;
        for o in &mut out {
            o.1 *= gain;
        }
        (out, gain)
    }

    /// The pass `[t0, t1)`: the wedge's rise loads its blocks on its own plate, the plate's coarse deflection grows, and every
    /// open node sinks (or rises on the bulge) to its plate's share of the coarse field read smoothly over its block's ring.
    fn step(
        &mut self,
        z: &mut [i32],
        lattice: &vd_terrain::macro_lattice::MacroLattice,
        belts: &Belts,
        t0: u64,
        t1: u64,
    ) {
        use vd_terrain::macro_lattice::NO_NODE;
        let mut load: std::collections::BTreeMap<(u32, u8), f64> =
            std::collections::BTreeMap::new();
        for w in &belts.wedge {
            let step = vd_terrain::belts::wedge_step(w, t0, t1);
            if step != 0 {
                let v = step as f64 / f64::from(Z_STEPS_PER_M) * lattice.area_m2(w.node) as f64;
                let key = (self.parent[w.node as usize], self.plate[w.node as usize]);
                *load.entry(key).or_insert(0.0) += v;
            }
        }
        if load.is_empty() {
            return;
        }
        let cn = self.coarse.node_count();
        let mut touched: std::collections::BTreeMap<u8, Vec<bool>> =
            std::collections::BTreeMap::new();
        for ((b, p), v) in load {
            if !self.reach.contains_key(&(b, p)) {
                let (r, gain) = self.reach_of(b, p);
                self.gains.push(gain);
                self.reach.insert((b, p), r);
            }
            let reach = &self.reach[&(b, p)];
            self.load_m3 += v;
            if reach.is_empty() {
                self.lost_m3 += v;
                continue;
            }
            let w = self.w_c.entry(p).or_insert_with(|| vec![0.0; cn]);
            let t = touched.entry(p).or_insert_with(|| vec![false; cn]);
            for &(c, kernel) in reach {
                w[c as usize] += v * self.per_m3 * kernel;
                t[c as usize] = true;
            }
        }
        let spacing = self.coarse.node_m();
        let mut applied = std::mem::take(&mut self.applied);
        for (node, (h, applied)) in z.iter_mut().zip(applied.iter_mut()).enumerate() {
            if !self.open[node] {
                continue;
            }
            let p = self.plate[node];
            let Some(t) = touched.get(&p) else {
                continue;
            };
            let w = &self.w_c[&p];
            let pc = self.parent[node];
            let ring = self.coarse.neighbours(pc);
            if !t[pc as usize] && ring.iter().all(|&c| (c == NO_NODE) || !t[c as usize]) {
                continue;
            }
            let here = crate::earth::dir_of(lattice, node as u32);
            let (mut sum, mut weight) = (0.0, 0.0);
            for c in std::iter::once(pc).chain(ring.into_iter().filter(|&c| c != NO_NODE)) {
                if self.area_on(c, p).is_none() {
                    continue;
                }
                let d = (self.coarse_dir[c as usize] - here).length() * self.radius_m;
                let tent = (1.0 - d / (1.5 * spacing)).max(0.0);
                sum += tent * w[c as usize];
                weight += tent;
            }
            if weight <= 0.0 {
                continue;
            }
            let target = -(sum / weight * f64::from(Z_STEPS_PER_M)).round() as i32;
            *h += target - *applied;
            *applied = target;
        }
        self.applied = applied;
    }

    /// The readings at the solve's end: the load, what the plates took, what the open ground moved, and the plates' gains.
    fn report(&self, lattice: &vd_terrain::macro_lattice::MacroLattice) {
        use vd_terrain::land::{CONTINENTAL_CRUST_DENSITY_KGM3, MANTLE_DENSITY_KGM3};
        let (mut down, mut up) = (0.0, 0.0);
        for (node, &a) in self.applied.iter().enumerate() {
            let v = f64::from(a) / f64::from(Z_STEPS_PER_M) * lattice.area_m2(node as u32) as f64;
            if a < 0 {
                down -= v;
            } else {
                up += v;
            }
        }
        let mut g = self.gains.clone();
        g.sort_by(f64::total_cmp);
        let q = |f: f64| {
            if g.is_empty() {
                f64::NAN
            } else {
                g[((g.len() - 1) as f64 * f).round() as usize]
            }
        };
        eprintln!(
            "  the foredeep: the belts' load {:.3e} km³ (no plate took {:.3e}); the plates' share ρc/ρm {:.3e} km³; the open \
             ground sank {:.3e} km³ and rose {:.3e} km³ on the bulges; the plates' gains over {} reaches 10th/50th/90th/max \
             {:.2} / {:.2} / {:.2} / {:.2}",
            self.load_m3 / 1.0e9,
            self.lost_m3 / 1.0e9,
            (self.load_m3 - self.lost_m3) * CONTINENTAL_CRUST_DENSITY_KGM3
                / MANTLE_DENSITY_KGM3
                / 1.0e9,
            down / 1.0e9,
            up / 1.0e9,
            g.len(),
            q(0.1),
            q(0.5),
            q(0.9),
            q(1.0)
        );
    }
}

/// ★ RULING B224 Q9, THE RIVERS' DEPOSIT — A CANDIDATE THE BENCH ADDS, NOT A LAW OF THE GAME
/// (`docs/investigation/2026-11-10/river_deposit_sources.md`): the rivers drop the rock they cannot carry. Davy & Lague 2009's
/// erosion–deposition (the bed gains `D = V·Qs/Q`, `V` a settling rate, `Qs` the rock the water carries) in Hergarten 2020's
/// rescaled form (his eq. 34: the cut times `1 + V·A/Q`, so ground that rises evenly wears exactly as the joint law's
/// calibration says, and rock is laid only where the uplift is uneven), on each node's OUTFLOW (Shobe et al. 2017 eq. 30–31: a
/// node never lays more rock than reaches it). Implicit on the sweep's own tree, outlets first, the node's height `x` over its
/// receiver's base solving `x − x₀′ + c′·(x/L)^n = 0` with `x₀′ = x₀ + V·W/(Q + V·a)`, `c′ = c·(Q + V·A)/(Q + V·a)` (`W` the
/// rock reaching it from its donors over the sweep, `a` its area, `A` its drainage area); the donors' rock coupled by Yuan et
/// al. 2019's Gauss–Seidel iterations, each tree until no node's height changes. Only DRY nodes lay rock (no lake water, not the
/// connected ocean): the rock reaching a lake or the sea goes on by the game's own walk (the lakes' room, the closed bodies,
/// `to_sea`), which receives the NET rock at each dry chain's exit. The landscape's time scales the deposit as it scales the cut
/// (a stated choice). Laid rock is as hard as its region's own (B224 Q9, no law exists) and loads the plate at the named
/// sediment density (B224 Q6) — in the air on land, less fresh water's in the lakes the walk fills.
pub const ACCOMMODATION_DEPOSIT: u32 = 8;

/// The settling rate `V = 1/ζ`, m/yr: Guerit et al. 2019's median ζ, 17 yr/m, over 68 natural catchment–fan systems read at
/// `n = 2` (NAMED; not yet recomputed at the joint law's `n = 2.2` — their Table DR2 unread).
pub const DEPOSIT_V_M_YR: f64 = 1.0 / 17.0;

/// The laid rock's density, kg/m³ (ruling B224 Q6: the middle of 2 300–2 500, named), and fresh water's.
pub const SEDIMENT_DENSITY_KGM3: f64 = 2_400.0;
pub const FRESH_WATER_DENSITY_KGM3: f64 = 1_000.0;

/// The iterations a tree may take before the bench stops it and counts it unsettled — a numerical bound read as a finding
/// (an unsettled tree is reported), never a law.
const DEPOSIT_ITERATIONS_BOUND: u32 = 64;

/// One node's state as the deposit's sweep holds it (the game's sweep cell with its area).
#[derive(Clone, Copy)]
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
    frac: f32,
}

impl DepositCell {
    /// The game's base level ([`vd_terrain::solve`]'s `base_level`): a lake at its flood level, the connected ocean at the
    /// sea's level, every other node at its ground — never under the ground.
    fn base(&self, sea_z: i32) -> i32 {
        let level = if self.pit > 0 {
            self.z_flood
        } else if self.ocean {
            sea_z
        } else {
            vd_terrain::solve::DRY
        };
        self.z.max(level)
    }

    fn dry(&self) -> bool {
        !self.ocean & (self.pit == 0)
    }
}

/// The deposit's readings over the solve.
#[derive(Clone, Copy, Default)]
struct DepositReadings {
    sweeps: u64,
    trees: u64,
    iterations: u64,
    max_iterations: u32,
    unsettled: u64,
    cycled: u64,
    /// Volumes, sixteenths·m²: cut from dry nodes, laid on dry nodes, handed to the walk at the dry chains' exits.
    cut: i128,
    laid: i128,
    exits: i128,
    /// The walk's lake fills (sixteenths, summed over nodes) whose load the named density lightened.
    lake_fill: i64,
    /// The rock to the sea the mouths' trace found down the trees, and the walk's own total (sixteenths·m²).
    traced: u128,
    to_sea: u128,
    /// ★ B250 item 1 ([`ACCOMMODATION_ROCK_WITH_WATER`]): the rock closed bodies kept over their saddles (sixteenths·m²) and
    /// the bodies that rose over them, summed over the sweeps.
    kept_over: u128,
    bodies_over: u64,
    /// ★ B251 ([`ACCOMMODATION_BASIN_INTEGRATION`]): the closed bodies full of rock to their spill after the walk, summed over
    /// the sweeps, and the water they passed on (mm·m²/yr summed over the sweeps).
    integrated_bodies: u64,
    integrated_water: u128,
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
    dt_yr: f64,
    k_lp: f64,
    basement: f64,
    n_exp: Gf,
    tolerance: Gf,
    v_m_yr: f64,
    /// The laid rock's load over the basement's, on land (`ρs/ρc`).
    air_load: f64,
}

/// One core's trees swept with the deposit ([`ACCOMMODATION_DEPOSIT`]).
#[allow(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "one sweep: the cells, the iterations, the exits, in their order, on the bench's own carries"
)]
fn deposit_group(
    st: &MacroSolve,
    list: &[u32],
    skip: usize,
    local: &[u32],
    active: Option<&[u32]>,
    law: &DepositStep,
    carry: &[i128],
    frac: &[f32],
) -> DepositGroup {
    use vd_terrain::macro_lattice::NO_NODE;
    use vd_terrain::solve::ACTIVE_FULL;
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
            }
        })
        .collect();
    let len = orig.len();
    // Each node's drainage area (its own included) and its tree, over the group's receivers, outlets first for the tree and
    // leaves first for the area.
    let mut up_area: Vec<f64> = orig.iter().map(|c| c.area as f64).collect();
    for k in (skip..len).rev() {
        let r = orig[k].receiver;
        if (r != NO_NODE) && (r as usize >= skip) {
            up_area[r as usize] += up_area[k];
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
    let mut report = SweepReport::default();
    let mut readings = DepositReadings::default();
    let steps = f64::from(Z_STEPS_PER_M);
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
            if cell.pit > 0 {
                let level = base.max(cell.z);
                cell.z_flood = level;
                cell.pit = (i64::from(level) - i64::from(cell.z)) as u32;
                if cell.pit > 0 {
                    continue;
                }
            }
            if cell.active == 0 {
                continue;
            }
            let share = f64::from(cell.active) / f64::from(ACTIVE_FULL);
            let q = cell.discharge as f64 / 1_000.0;
            let rock = f64::from(cell.erodibility_q8) / law.basement;
            let c = law.dt_yr * share * law.k_lp * rock * q;
            let length = Gf::from_i64(i64::from(cell.chord.max(1)));
            let (x0, cp) = if cell.ocean {
                // The connected ocean's nodes cut as the game's, and lay nothing (the sea's own law is law 4's).
                (f64::from(cell.z - base) / steps, c)
            } else {
                let v = law.v_m_yr * share;
                let a = cell.area as f64;
                let denom = q + v * a;
                let w_m3 = w_in[k] as f64 / steps;
                (
                    f64::from(cell.z - base) / steps + v * w_m3 / denom,
                    c * (q + v * up_area[k]) / denom,
                )
            };
            if cell.ocean && (x0 <= 0.0) {
                continue;
            }
            let x = if (x0 <= 0.0) | (cp <= 0.0) {
                x0
            } else {
                vd_terrain::solve::joint_root(
                    Gf::from_f64(x0),
                    Gf::from_f64(cp),
                    length,
                    law.n_exp,
                    law.tolerance,
                )
                .to_f64()
            };
            let exact = f64::from(base) + x * steps + f64::from(cell.frac);
            let z_new = exact.floor() as i32;
            cell.frac = (exact - f64::from(z_new)) as f32;
            let cut = cell.z - z_new;
            if cut > 0 {
                cell.z -= cut;
                cell.removed = cell.removed.saturating_add(cut as u32);
                cell.pending = cell.pending.saturating_add(cut);
                // The walk's source: the ocean's cut as the game's; a dry node hands its rock on through `W`.
                cell.cut = if cell.ocean { cut as u32 } else { 0 };
            } else if cut < 0 {
                cell.z -= cut;
                cell.pending += (f64::from(cut) * law.air_load).round() as i32;
                cell.cut = 0;
            } else {
                cell.cut = 0;
            }
        }
        // The rock's way down the dry chains, leaves first: each dry node passes on what reached it and what it cut, less
        // what it laid; at a chain's end (a lake, the sea, a read-only root) the rest is the walk's.
        let mut next = vec![0i128; len];
        for k in (skip..len).rev() {
            if settled[tree[k] as usize] || !cells[k].dry() {
                continue;
            }
            let out = next[k] + i128::from(orig[k].z - cells[k].z) * i128::from(orig[k].area);
            let r = cells[k].receiver;
            if (r != NO_NODE) && (r as usize >= skip) && cells[r as usize].dry() {
                next[r as usize] += out;
            }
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
        if !c.dry() {
            continue;
        }
        let out = flux[k] + dz;
        let r = c.receiver;
        if (r != NO_NODE) && (r as usize >= skip) && cells[r as usize].dry() {
            flux[r as usize] += out;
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

/// [`MacroSolve::sweep_grouped`] with the rivers' deposit ([`ACCOMMODATION_DEPOSIT`]): the same capture, the same deal and
/// gather, the deposit's sweep in place of the joint law's, the game's own walk on the net rock, and the lakes' fills
/// loading the plate at the named sediment density less fresh water's.
#[allow(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "the game's sweep's own steps in their order, with the bench's own books"
)]
fn sweep_depositing(
    state: &mut MacroSolve,
    dt_yr: Gf,
    active: Option<&[u32]>,
    basins: Option<&vd_terrain::solve::Basins>,
    groups: &vd_terrain::solve::BasinGroups,
    carry: &mut [i128],
    frac: &mut [f32],
    readings: &mut DepositReadings,
    mouths: Option<&mut std::collections::BTreeMap<u32, (u128, f64)>>,
) -> SweepReport {
    use vd_terrain::land::CONTINENTAL_CRUST_DENSITY_KGM3;
    use vd_terrain::macro_lattice::NO_NODE;
    let mut report = SweepReport::default();
    let law = DepositStep {
        dt_yr: dt_yr.to_f64(),
        k_lp: vd_terrain::solve::JOINT_K_LP,
        basement: f64::from(vd_terrain::strata::Province::CrystallineBasement.erodibility_q8()),
        n_exp: Gf::from_f64(vd_terrain::solve::JOINT_N),
        tolerance: Gf::from_f64(vd_terrain::solve::JOINT_TOLERANCE_M),
        v_m_yr: DEPOSIT_V_M_YR,
        air_load: SEDIMENT_DENSITY_KGM3 / CONTINENTAL_CRUST_DENSITY_KGM3,
    };
    state.cut_now.iter_mut().for_each(|c| *c = 0);
    if let Some(b) = basins {
        report.drained = state.drain_to_saddles(b);
    }
    let threads = state.cores.threads();
    let st: &MacroSolve = state;
    let carry_in: &[i128] = carry;
    let frac_in: &[f32] = frac;
    let swept = vd_terrain::par::per_range(groups.lists.len(), threads, |r| {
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
        .map(|(&l, &c)| l.saturating_sub(c))
        .collect();
    let before = state.z.clone();
    let keep = ACCOMMODATION.load(std::sync::atomic::Ordering::Relaxed)
        & ACCOMMODATION_ROCK_WITH_WATER
        != 0;
    let deposit = match basins {
        Some(b) if keep => deposit_keeping(state, b, groups, readings),
        Some(b) => state.deposit_basins_grouped(b, groups),
        None => {
            let (filled, total_fill) = state.deposit();
            vd_terrain::solve::DepositReport {
                filled,
                total_fill,
                ..vd_terrain::solve::DepositReport::default()
            }
        }
    };
    // ★ B251: the bodies the walk filled to their spill pass their water on with their rock.
    if let Some(b) = basins
        && ACCOMMODATION.load(std::sync::atomic::Ordering::Relaxed)
            & ACCOMMODATION_BASIN_INTEGRATION
            != 0
    {
        let (count, water) = integrate_full_bodies(state, b);
        readings.integrated_bodies += u64::from(count);
        readings.integrated_water += water;
        if std::env::var_os("VD_BENCH_SPIKES").is_some() && count > 0 {
            eprintln!(
                "INTEGRATE: {count} closed bodies full of rock to their spill pass their water on, {:.3e} km³/yr",
                water as f64 / 1.0e12
            );
        }
    }
    // The lakes' fills: laid under fresh water, they load the plate at the sediment's density less the water's (B224 Q6);
    // the walk took a whole step of basement's load off each, so the difference is handed back.
    let lake_load =
        (SEDIMENT_DENSITY_KGM3 - FRESH_WATER_DENSITY_KGM3) / CONTINENTAL_CRUST_DENSITY_KGM3;
    for (i, (&now, &was)) in state.z.iter().zip(&before).enumerate() {
        let dz = now - was;
        if dz > 0 {
            state.pending[i] += dz - (f64::from(dz) * lake_load).round() as i32;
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
        book_mouths(
            state,
            &before,
            deposit.to_sea,
            book,
            readings,
            dt_yr.to_f64(),
        );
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

/// One core's share of [`deposit_keeping`]'s walk: the nodes it raised, the rock it booked to each closed body, its sums.
#[derive(Default)]
struct KeepPart {
    raised: Vec<(u32, i32)>,
    held: Vec<(u32, u128)>,
    filled: usize,
    total_fill: u64,
    to_sea: u128,
    dropped: u128,
}

/// One node of [`deposit_keeping`]'s walk, the game's own step (`MacroSolve::walk_step`): the lake room it holds filled from
/// the rock reaching it, and at a tree's end the rest booked to its closed body, the sea, or as dropped. Returns the rest.
fn keep_step(
    st: &MacroSolve,
    i: usize,
    mut volume: u128,
    basins: &vd_terrain::solve::Basins,
    part: &mut KeepPart,
) -> u128 {
    use vd_terrain::macro_lattice::NO_NODE;
    let area = u128::from(st.area[i].max(1));
    let room = u128::from(st.pit[i]) * area;
    let dz = (volume.min(room) / area) as i32;
    if dz > 0 {
        volume -= u128::from(dz as u32) * area;
        part.raised.push((i as u32, dz));
        part.filled += 1;
        part.total_fill += dz as u64;
    }
    if st.receiver[i] == NO_NODE {
        if basins.slot[i] != u32::MAX {
            part.held.push((basins.slot[i], volume));
        } else if st.ocean[i] {
            part.to_sea += volume;
        } else {
            part.dropped += volume;
        }
    }
    volume
}

/// One closed body filled from its floor with `volume` to `level`'s bound (the game's `fill_body` with [`level_fill`]):
/// returns the rock laid and whether the level reached the bound.
fn keep_fill(
    state: &mut MacroSolve,
    nodes: &mut [u32],
    volume: u128,
    bound: i32,
    out: &mut KeepPart,
) -> (u128, bool) {
    nodes.sort_unstable_by_key(|&v| (state.z[v as usize], v));
    let heights: Vec<(i32, u64)> = nodes
        .iter()
        .map(|&v| (state.z[v as usize], state.area[v as usize].max(1)))
        .collect();
    let level = vd_terrain::solve::level_fill(&heights, volume, bound);
    let mut paid = 0u128;
    for &v in nodes.iter() {
        let i = v as usize;
        if state.z[i] >= level {
            break;
        }
        let dz = level - state.z[i];
        state.z[i] += dz;
        state.pit[i] = state.pit[i].saturating_sub(dz as u32);
        state.pending[i] = state.pending[i].saturating_sub(dz);
        paid += u128::from(dz as u32) * u128::from(state.area[i].max(1));
        out.filled += 1;
        out.total_fill += dz as u64;
    }
    (paid, level == bound)
}

/// ★ B250 item 1 ([`ACCOMMODATION_ROCK_WITH_WATER`]): the game's walk down the trees on the solve's cores
/// (`MacroSolve::deposit_basins_grouped`), the same steps in the same order, but a closed body full of rock at its spill
/// (its spill as it stands now, the game's `spill_now`) keeps the rest: the body's level fill goes on over the saddle on its
/// own nodes. No rock passes over a saddle; the walk's report reads no over-spill.
fn deposit_keeping(
    state: &mut MacroSolve,
    basins: &vd_terrain::solve::Basins,
    groups: &vd_terrain::solve::BasinGroups,
    readings: &mut DepositReadings,
) -> vd_terrain::solve::DepositReport {
    use vd_terrain::macro_lattice::NO_NODE;
    let nb = basins.bodies.len();
    let threads = state.cores.threads();
    let st: &MacroSolve = state;
    let trees = vd_terrain::par::per_range(groups.lists.len(), threads, |r| {
        r.map(|g| {
            let (list, skip) = (&groups.lists[g], groups.skip[g]);
            let mut flux = vec![0u128; list.len()];
            let mut part = KeepPart::default();
            for k in (skip..list.len()).rev() {
                let i = list[k] as usize;
                let cut = u128::from(st.cut_now[i]) * u128::from(st.area[i].max(1));
                let f = keep_step(st, i, flux[k] + cut, basins, &mut part);
                let r = st.receiver[i];
                if r != NO_NODE {
                    flux[groups.local[r as usize] as usize] += f;
                }
            }
            part
        })
        .collect::<Vec<_>>()
    });
    let lone = vd_terrain::par::per_range(st.node_count(), threads, |r| {
        let mut part = KeepPart::default();
        for i in r {
            if (st.cut_now[i] == 0) | (groups.local[i] != NO_NODE) | (st.receiver[i] != NO_NODE) {
                continue;
            }
            let cut = u128::from(st.cut_now[i]) * u128::from(st.area[i].max(1));
            keep_step(st, i, cut, basins, &mut part);
        }
        part
    });
    let mut held = vec![0u128; nb];
    let mut out = KeepPart::default();
    for part in trees.into_iter().flatten().chain(lone) {
        for (v, dz) in part.raised {
            let i = v as usize;
            state.z[i] += dz;
            state.pit[i] -= dz as u32;
            state.pending[i] = state.pending[i].saturating_sub(dz);
        }
        for (slot, f) in part.held {
            held[slot as usize] += f;
        }
        out.filled += part.filled;
        out.total_fill += part.total_fill;
        out.to_sea += part.to_sea;
        out.dropped += part.dropped;
    }
    // THE BODIES: each fills from its floor to its spill as it stands now, and a body full at its spill keeps the rest over
    // its saddle (no `pass_on`). The bodies are disjoint, so their order changes nothing.
    let mut remainder = 0u128;
    for (b, &volume) in held.iter().enumerate().take(nb) {
        if volume == 0 {
            continue;
        }
        let gate = basins.parent_gate.get(b).copied().unwrap_or(NO_NODE);
        let stored = basins.bodies[b].1;
        let spill = if gate == NO_NODE {
            stored
        } else {
            stored.min(state.z[gate as usize])
        };
        let mut nodes = basins.bodies[b].0.clone();
        let (paid, at_spill) = keep_fill(state, &mut nodes, volume, spill, &mut out);
        let rest = volume - paid;
        if !at_spill | (rest == 0) {
            remainder += rest;
            continue;
        }
        let (over, _) = keep_fill(state, &mut nodes, rest, i32::MAX, &mut out);
        readings.kept_over += over;
        readings.bodies_over += 1;
        remainder += rest - over;
    }
    vd_terrain::solve::DepositReport {
        filled: out.filled,
        total_fill: out.total_fill,
        to_sea: out.to_sea,
        dropped: out.dropped,
        remainder,
        ..vd_terrain::solve::DepositReport::default()
    }
}

/// ★ THE MOUTHS' BOOK (law 4's source, ruling B224): the rock each river hands the sea this sweep. The game's walk sums it
/// into `to_sea`; the bench traces it again down the trees, leaves first — each node's rock from its donors and its own share
/// for the walk, less the lake room the walk filled at it — to the tree's end on the connected ocean. What the trace cannot
/// see (the rest a full closed body passes on over its saddle) is spread over the traced mouths in proportion, so the book
/// holds the walk's total exactly; the traced share is a reading. ★ WITH ITS WATER (B251's third reading, 2026-11-13): each
/// mouth's discharge at this sweep over the sweep's years is booked beside its rock, so the rock is read against the water
/// that carried it — not against the pass's last discharge, after the mouths moved within the pass.
fn book_mouths(
    state: &MacroSolve,
    before: &[i32],
    to_sea: u128,
    book: &mut std::collections::BTreeMap<u32, (u128, f64)>,
    readings: &mut DepositReadings,
    dt_yr: f64,
) {
    use vd_terrain::macro_lattice::NO_NODE;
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
    for &(m, f) in &found {
        let share = f * (to_sea / traced) + f * (to_sea % traced) / traced;
        let entry = book.entry(m).or_insert((0, 0.0));
        entry.0 += share;
        // ★ The water that carried it: the mouth's discharge AT THIS SWEEP over the sweep's years (B251's third reading).
        entry.1 += state.discharge[m as usize] as f64 / 1_000.0 * dt_yr;
        given += share;
        if f > largest.1 {
            largest = (m, f);
        }
    }
    book.entry(largest.0).or_insert((0, 0.0)).0 += to_sea - given;
}

/// ★ LAW 4, THE SHELF (ruling B224 Q4–Q7; `docs/investigation/2026-11-10/shelf_deposit_sources.md` §2.1, §4.3) — A CANDIDATE THE
/// BENCH ADDS, NOT A LAW OF THE GAME: the rock the rivers hand the sea spreads over the sea floor by slope-driven diffusion,
/// `∂z/∂t = ∇·(D∇z) + q_mouth/A` (Kenyon & Turcotte 1985; Jordan & Flemings 1991), WITHOUT WAVES (Q5: `D` the delta front's
/// `D_g` alone). Only the rock laid on the sea floor moves: the bare basement does not diffuse, so a node's outflow runs
/// only while the node holds laid rock — the set of covered blocks found by repeating the solve until it settles. Solved
/// IMPLICITLY once a pass (backward Euler; the front equilibrates within a pass) by conjugate gradients on the coarse level
/// that resolves the law's reach in a pass, `√(D·Δt)`, by eight blocks; each block's change is laid on its 8 km sea nodes
/// toward the smooth floor between the blocks' centres (S0's fault 3) or taken from its cover in proportion. The sea's level
/// bounds the fill: by S0's ring fill (the default; S0's fault 1b, `docs/investigation/2026-11-12/s0_column_faults.md`
/// §1.3) or by the graded front ([`ACCOMMODATION_GRADED_FRONT`]). Laid under the sea, the rock loads the plate at the named
/// sediment density less sea water's (Q6); the running sea rises over what it displaces (Q7, measured). The rock is kept:
/// what the sixteenths cannot hold is carried to the next pass's largest source.
pub const ACCOMMODATION_SHELF: u32 = 16;

/// ★ RULING B225 Q10 (a), THE SEA FLOOR'S SINK — A CANDIDATE THE BENCH ADDS, NOT A LAW OF THE GAME
/// (`docs/investigation/2026-11-11/sea_floor_sink_sources.md`): the rock law 4 laid on OCEANIC crust goes down with its floor
/// as the plates renew it, at Parsons' steady rate (Parsons 1982; the destruction uniform over ages, Becker et al. 2009;
/// the deep sea's exponential record, Peters & Husson 2017): once a pass `s ← s·exp(−k·φ_oc·Δt)`, `k = 3/t_m` (the mean
/// remaining life of floor chosen by area in the steady triangle of ages, `t_m/3`), `t_m` the plates' own turnover (the
/// belts' law, no new constant), `φ_oc` the node's oceanic share; rock on continental crust is kept. The removed rock goes
/// to the mantle (booked), unloading the plate at the sediment's density less sea water's; the share accreted at the trench
/// is none first (the study's Q2). Needs [`ACCOMMODATION_SHELF`].
pub const ACCOMMODATION_SINK: u32 = 64;

/// ★ RULING B249 item 5, THE GRADED FRONT — A CANDIDATE THE BENCH ADDS, NOT A LAW OF THE GAME
/// (`docs/investigation/2026-11-13/graded_front.md` §1): in place of S0's ring fill (the rock a block cannot hold under the
/// sea moved ring by ring to the nearest room and filled to the sea's level), law 4's implicit step is solved with the sea's
/// level as its obstacle (held blocks at the sea, the front graded by the same diffusion), the blocks coupled by their wet
/// cross-section, a held block's mean at the sea with its nodes on the smooth surface through it, and the rock past the sea
/// laid as the rivers' delta tops — a fan from each held block's main river at its rivers' graded slope. MEASURED on the
/// home planet: from pass 176 a few mouths receive rock their water cannot carry, and their fans stand tens of kilometres
/// high (§1.4); S0's ring fill stays the default until the owner rules. Needs [`ACCOMMODATION_SHELF`].
pub const ACCOMMODATION_GRADED_FRONT: u32 = 128;

/// ★ RULING B250 item 1, A CLOSED BODY'S ROCK GOES ONLY WHERE ITS WATER GOES — A CANDIDATE THE BENCH ADDS, NOT A LAW OF THE
/// GAME (`docs/investigation/2026-11-13/graded_front.md` §7): the game's walk ([`MacroSolve::deposit_basins_grouped`]) with
/// one change. A closed body (the budget's: a hollow whose inflow stays under what its water hands the air, so its water
/// never crosses its saddle) that stands full of rock at its spill KEEPS the rest: its level fill rises over the saddle on
/// its own nodes, and no rock is passed on over the saddle (the game passes it "the way its water would go if it spilled",
/// `pass_on`, to mouths whose water never carried it). Rock is conserved; the next routing reads the raised floor, and a
/// body filled over its saddle drains like any ground. Needs [`ACCOMMODATION_DEPOSIT`].
pub const ACCOMMODATION_ROCK_WITH_WATER: u32 = 256;

/// ★ RULING B250 item 2, LAW 4 WITH THE STORM WAVES' DIFFUSIVITY — A CANDIDATE THE BENCH ADDS, NOT A LAW OF THE GAME
/// (B237; `docs/investigation/2026-11-11/storm_waves_sources.md`, `docs/investigation/2026-11-10/shelf_deposit_sources.md`
/// §2.4; `docs/investigation/2026-11-13/graded_front.md` §9): law 4's diffusivity is the delta front's plus the TIME MEAN of
/// Friedrichs & Wright 2004's wave-supported gravity flow over the body's own wave climate,
/// `D(h) = D_g + ⟨Ri_c²·u_b(h)³/(c_d·s·g)⟩`, with `u_b = π·H/(T·sinh kh)` (linear waves, `ω² = g·k·tanh kh`), `H` broken at
/// McCowan's `0.78·h`, and each season's `H`, `T` grown by its own wind over its own fetch (the CEM's fetch-limited laws,
/// USACE 2002 eq. II-2-36) up to Pierson & Moskowitz 1964's fully developed sea. The fetch is walked upwind over the sea's
/// blocks in the body's 3-D frame and ends where the growth meets the fully developed sea (the law's own end). The seasons'
/// sixteen winds are the climate's own (each season fully develops its sea, the study's §2.1); no storm list yet (the home
/// planet is calm by law, B148), no swell, no tides (registered). Read at each climate call; each face's depth the pass's
/// start (the diffusivity lagged a pass). Needs [`ACCOMMODATION_SHELF`].
pub const ACCOMMODATION_SHELF_WAVES: u32 = 512;

/// ★ RULING B251, BASIN INTEGRATION — A CANDIDATE THE BENCH ADDS, NOT A LAW OF THE GAME: a closed body (the budget's: a hollow
/// whose inflow stays under what its lake hands the air) that the walk leaves FULL OF ROCK TO ITS SPILL holds no lake to hand
/// its water to the air, so its water crosses the spill WITH its rock (basin integration by overfilling). The water it
/// gathered — the most discharge over its nodes, its sink's: the pass's own accumulated rain, as every river's in the passes —
/// is added along the way the water takes over its saddle (the saddle's first side, the water's own order), from the
/// side's gate down the receivers to the tree's end: the river below carries the body's water with its load. Where that way
/// ends in another closed body full of rock the water goes on from there; where it ends in one not full it joins that body.
/// Only the pass's discharge moves (the mouths' reading and law 4's rivers read it after the walk); the next routing reads
/// the filled hollow, its floor at its spill, as open ground on its own. The game's walk and budget are untouched. Needs
/// [`ACCOMMODATION_DEPOSIT`] (B251; replaces B250 item 1's keeping walk, refused).
pub const ACCOMMODATION_BASIN_INTEGRATION: u32 = 1024;

/// ★ [`ACCOMMODATION_BASIN_INTEGRATION`]'s last sweep: the discharge's fingerprint after the water it added, and that
/// water by node. A sweep the routing did not follow (the routing rebuilds the discharge only before each later share of
/// the sweeps, B65) takes the last sweep's water back out before it reads the bodies, so each sweep passes its full bodies'
/// water once over the routing's own discharge, never on top of the last sweep's.
static INTEGRATED: std::sync::Mutex<(u64, Vec<u64>)> = std::sync::Mutex::new((0, Vec::new()));

/// The discharge's fingerprint (a rotate-and-multiply fold of every node's value): two vectors that differ anywhere
/// differ here but for a vanishing chance.
fn discharge_print(q: &[u64]) -> u64 {
    q.iter().fold(0x9e37_79b9_7f4a_7c15u64, |h, &d| {
        (h.rotate_left(5) ^ d).wrapping_mul(0x0100_0000_01b3)
    })
}

/// ★ [`ACCOMMODATION_BASIN_INTEGRATION`]: the closed bodies the walk left full of rock pass their water on; returns the
/// count of full bodies and the water passed (mm·m²/yr, the discharge's unit).
fn integrate_full_bodies(
    state: &mut MacroSolve,
    basins: &vd_terrain::solve::Basins,
) -> (u32, u128) {
    use vd_terrain::macro_lattice::NO_NODE;
    use vd_terrain::solve::{OVER_TO_FULL, OVER_TO_SEA};
    let (nb, n) = (basins.bodies.len(), state.node_count());
    // The last sweep's water out, where no routing came between: the routing's own discharge again.
    {
        let last = INTEGRATED.lock().expect("the integration's book");
        if (last.1.len() == n) && (discharge_print(&state.discharge) == last.0) {
            for (d, &e) in state.discharge.iter_mut().zip(&last.1) {
                *d -= e;
            }
        }
    }
    let full: Vec<bool> = basins
        .bodies
        .iter()
        .map(|(nodes, spill)| {
            !nodes.is_empty() && nodes.iter().all(|&v| state.z[v as usize] >= *spill)
        })
        .collect();
    let mut extra = vec![0u64; n];
    let (mut count, mut water) = (0u32, 0u128);
    // Each full body's water runs its own chain once: over its saddle to where its way ends, and on through every full
    // body it ends in, never through a body it has already crossed (two full bodies whose saddles face each other pass
    // it once each way at most, then it stays).
    let mut chain: Vec<usize> = Vec::new();
    for (origin, (nodes, _)) in basins.bodies.iter().enumerate() {
        if !full[origin] {
            continue;
        }
        count += 1;
        // The water that ENDS in the body: the discharge at its own tree ends. A dry ring's water stands in its children
        // (its rivers run into their lakes), so it ends nowhere in the ring and is the children's to pass; the most
        // discharge over the ring's nodes would count that water twice (the second run's defect, found 2026-11-13).
        let q: u64 = nodes
            .iter()
            .filter(|&&v| state.receiver[v as usize] == NO_NODE)
            .map(|&v| state.discharge[v as usize])
            .sum();
        water += u128::from(q);
        if q == 0 {
            continue;
        }
        chain.clear();
        let mut b = origin;
        loop {
            chain.push(b);
            // The water's way over the saddle: its first side (the saddle's own order), any side but a spilling hollow's
            // label (whose gate the walk also follows), else the parent's ring.
            let first = basins.sides.get(b).and_then(|s| s.first()).copied();
            let gate = match first {
                Some((to, g))
                    if (to == OVER_TO_SEA) | (to == OVER_TO_FULL) | ((to as usize) < nb) =>
                {
                    g
                }
                _ => {
                    let p = basins.parent.get(b).copied().unwrap_or(u32::MAX) as usize;
                    if p < nb {
                        // The parent's ring holds it: on only if that ring is full too.
                        if full[p] && !chain.contains(&p) {
                            b = p;
                            continue;
                        }
                        break;
                    }
                    basins.parent_gate.get(b).copied().unwrap_or(NO_NODE)
                }
            };
            if gate == NO_NODE {
                break;
            }
            let mut v = gate as usize;
            let mut next = None;
            for _ in 0..n {
                extra[v] += q;
                let r = state.receiver[v];
                if r != NO_NODE {
                    v = r as usize;
                    continue;
                }
                let s = basins.slot[v] as usize;
                if s < nb && full[s] && !chain.contains(&s) {
                    next = Some(s);
                }
                break;
            }
            match next {
                Some(s) => b = s,
                None => break,
            }
        }
    }
    for (d, e) in state.discharge.iter_mut().zip(&extra) {
        *d += *e;
    }
    *INTEGRATED.lock().expect("the integration's book") =
        (discharge_print(&state.discharge), extra);
    (count, water)
}

/// Friedrichs & Wright 2004's critical Richardson number (the stratified flow's stability, Miles–Howard) and the bed's drag
/// coefficient (Friedrichs 2009's slides, a NAMED Earth calibration).
pub const WAVE_RI_C: f64 = 0.25;
pub const WAVE_BED_DRAG: f64 = 0.003;
/// McCowan 1894's breaking limit, the height over the depth.
pub const WAVE_BREAKING: f64 = 0.78;
/// The von Kármán constant (the neutral log law lifting the 10 m wind to Pierson & Moskowitz's 19.5 m).
const VON_KARMAN: f64 = 0.4;

/// The delta front's diffusivity, m²/yr: Kenyon & Turcotte 1985's fits to the Mississippi, Fraser and Rhine deltas, ~10⁴ as
/// quoted by Flemings & Jordan 1990 (ruling B224 Q4: MARKED second-hand until read at first hand).
pub const SHELF_DIFFUSIVITY_M2_YR: f64 = 1.0e4;

/// Numerical bounds, read as findings (each run past them is counted), never laws: the covered set's rounds and the
/// conjugate gradients' steps; the gradients stop at a relative residual of 10⁻¹⁰.
const SHELF_ROUNDS_BOUND: u32 = 64;
const SHELF_CG_BOUND: u32 = 20_000;
const SHELF_CG_TOLERANCE: f64 = 1.0e-10;

/// The shelf's readings over the solve.
#[derive(Clone, Copy, Default)]
struct ShelfReadings {
    passes: u64,
    /// Rock handed to the sea (m³), laid on the 8 km nodes, taken back from them, laid within 200 m of the sea's level.
    supplied: f64,
    laid: f64,
    taken: f64,
    shallow: f64,
    /// 8 km sea nodes the fill raised over the sea's level (new land), summed over passes.
    new_land: u64,
    /// The covered set's rounds and the gradients' steps: summed and at most; runs past their bounds.
    rounds: u64,
    rounds_max: u32,
    cg_steps: u64,
    cg_max: u32,
    unsettled: u64,
    unconverged: u64,
    /// Rock the solve asked of bare blocks (the covered set unsettled at its bound), m³.
    created: f64,
    /// ★ THE SEA'S LEVEL AS THE STEP'S OBSTACLE (B249 item 5): blocks held at the sea's level, summed over the passes; the
    /// rock past it the held blocks laid as the rivers' delta tops (m³); the fans laid, those whose mouth gave no slope of its
    /// own (the pass's mean slope used), the farthest node a fan reached (m), and the fans' slopes (min, max, and the sum of
    /// slope × volume over the volume, for their mean by rock).
    held_blocks: u64,
    to_tops: f64,
    fans: u64,
    fans_without_mouth: u64,
    fan_reach_max: f64,
    fan_slope_min: f64,
    fan_slope_max: f64,
    fan_slope_sum: f64,
    fan_volume: f64,
    /// The highest fan apex over the sea (m), and the rock of held blocks no river reaches, waiting in their books (m³).
    fan_apex_max: f64,
    /// ★ THE MOUTHS OVER THE SEA (2026-11-15, `graded_front.md` §10.4): the fans whose mouth node stood over the sea's level,
    /// their rock (m³) and the highest such mouth (m over the sea).
    fans_over_sea: u64,
    fan_over_sea_volume: f64,
    fan_mouth_over_sea_max: f64,
    no_river: f64,
    /// The storm waves' last wave base, the median over the sea's blocks (m).
    wave_base_p50: f64,
    /// ★ THE MOUTHS' ROCK AGAINST THEIR WATER (the graded front's finding): the rock handed the sea at mouths whose
    /// rock-to-water ratio by volume (the book's rock over the water booked with it) passes 10⁻³, 10⁻² and 10⁻¹, and at
    /// mouths with no water (m³); and the rock moved down to the sea's new mouths from mouths the coast left (m³).
    load_over: [f64; 4],
    moved_down: f64,
    /// S0's ring fill: rock a block held over the sea's level after the solve, moved on to the nearest room (m³), and what
    /// found none within reach and waited in its mouth's book (m³), summed over the passes.
    spilled: f64,
    held: f64,
    /// Rock the sea floor's sink took to the mantle, m³.
    sunk: f64,
    sea_first: Option<i32>,
    sea_last: i32,
}

/// Law 4's state over the solve ([`ACCOMMODATION_SHELF`]).
struct Shelf {
    coarse: vd_terrain::macro_lattice::MacroLattice,
    parent: Vec<u32>,
    /// Each coarse block's 8 km nodes (`nodes[start[c]..start[c + 1]]`) and its whole area, m².
    start: Vec<u32>,
    nodes: Vec<u32>,
    full: Vec<f64>,
    /// ★ The graded front ([`ACCOMMODATION_GRADED_FRONT`]) in place of S0's ring fill.
    front: bool,
    /// Each block's four edge neighbours, and the pyramid level of the blocks (`2^level` nodes a side).
    edges: Vec<[u32; 4]>,
    level: u32,
    /// ★ THE COVER THAT STANDS (S0's fault 1, 2026-11-12; `docs/investigation/2026-11-12/s0_column_faults.md` §1): the
    /// cover's base per 8 km node (sixteenths from the ladder radius; zero inherited cover, B232 Q2) — it rides every rock
    /// step and re-bases where rock is laid on bare basement, as the column's own `B` — and the ground at the last step. The
    /// rock law 4 may move and the sink may carry down is the cover standing over it, `max(0, z − base)`, whatever law laid
    /// it: the rock the rivers, the talus or the peak law cut away is gone from it. (S0's run kept law 4's OWN record of what
    /// it had laid, never lowered by the other laws' cuts; the sink then carried down rock that was no longer there, digging
    /// pits to −32 km and more, which the fills then filled — the columns hundreds of km thick.)
    base: Vec<i32>,
    mark: Vec<i32>,
    /// The sink ([`ACCOMMODATION_SINK`]): its rate a year (nought: off), each node's oceanic share, and each node's removal
    /// under a sixteenth carried to the next pass.
    sink_per_yr: f64,
    oceanic: Vec<f32>,
    sink_frac: Vec<f32>,
    /// The rock each river mouth handed the sea this pass (sixteenths·m², the deposit's sweep books it) with the water that
    /// carried it (m³: each booking sweep's discharge at the mouth over its years), and the rock carried to the next pass
    /// (sixteenths·m²; negative where a pass laid more than it was given).
    book: std::collections::BTreeMap<u32, (u128, f64)>,
    carry: f64,
    readings: ShelfReadings,
    /// The pass's rock over the sea's level (node, sixteenths), staged by [`Shelf::pass`] for [`Shelf::topset`], and the
    /// delta fans' scratch (made at the first fan).
    staged: Vec<(u32, i32)>,
    scratch: Option<FanScratch>,
    /// The fans' planners' scratches, one a thread, and each node's neighbours ([`lay_fans`]; made at the first fan).
    fan_workers: Vec<FanScratch>,
    fan_nbrs: Option<std::sync::Arc<Vec<[u32; 8]>>>,
    fan_dirs: Option<std::sync::Arc<Vec<[vd_recipe::Gi; 3]>>>,
    /// ★ THE FANS' CLOCK (`VD_BENCH_TIMES`, ruling B253: every calculation on all cores): the fans' wall time summed over the
    /// passes, and of it the laying thread's time waiting for a plan and planning a stale fan again ([`FanClock`]).
    fan_clock: FanClock,
    /// ★ The storm waves ([`ACCOMMODATION_SHELF_WAVES`]): each block's sixteen seasons' height and period (m, s), read at
    /// each climate call, and the body's gravity (m/s²); `None` while the law is off or no climate was read.
    waves: Option<Vec<[(f32, f32); 16]>>,
    wave_on: bool,
    gravity_m_s2: f64,
}

impl Shelf {
    fn of(
        lattice: &vd_terrain::macro_lattice::MacroLattice,
        pass_yr: f64,
        land: &vd_terrain::land::Land,
        t_m_yr: u64,
        z: &[i32],
    ) -> Option<Shelf> {
        let laws = ACCOMMODATION.load(std::sync::atomic::Ordering::Relaxed);
        if laws & ACCOMMODATION_SHELF == 0 {
            return None;
        }
        let sink_per_yr = if (laws & ACCOMMODATION_SINK != 0) & (t_m_yr > 0) {
            3.0 / t_m_yr as f64
        } else {
            0.0
        };
        let oceanic: Vec<f32> = land
            .crust
            .iter()
            .map(|&c| f32::from(255 - c) / 255.0)
            .collect();
        let reach_m = (SHELF_DIFFUSIVITY_M2_YR * pass_yr).sqrt();
        let mut k = 0u32;
        let mut level = 0u32;
        while let Some(c) = lattice.coarser(level) {
            if c.node_m() <= reach_m / 8.0 {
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
        let mut full = vec![0.0; m];
        for (node, &c) in parent.iter().enumerate() {
            count[c as usize + 1] += 1;
            full[c as usize] += lattice.area_m2(node as u32) as f64;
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
        eprintln!(
            "  the shelf: D {:.0} m²/yr, the law's reach in a mean pass {:.0} km, solved on the coarse level of {:.1} km",
            SHELF_DIFFUSIVITY_M2_YR,
            reach_m / 1_000.0,
            coarse.node_m() / 1_000.0
        );
        Some(Shelf {
            coarse,
            parent,
            start,
            nodes,
            full,
            front: laws & ACCOMMODATION_GRADED_FRONT != 0,
            edges,
            level: k,
            base: z.to_vec(),
            mark: z.to_vec(),
            sink_per_yr,
            oceanic,
            sink_frac: vec![0.0; n],
            book: std::collections::BTreeMap::new(),
            carry: 0.0,
            readings: ShelfReadings::default(),
            staged: Vec::new(),
            scratch: None,
            fan_workers: Vec::new(),
            fan_clock: FanClock::default(),
            fan_nbrs: None,
            fan_dirs: None,
            waves: None,
            wave_on: laws & ACCOMMODATION_SHELF_WAVES != 0,
            gravity_m_s2: 0.0,
        })
    }

    /// The pass's shelf: the book spread by the law under the sea's level as its obstacle, laid on the 8 km nodes, and the
    /// rock the sea cannot hold laid as the rivers' delta tops — its part under the sea here, its part over the sea staged for
    /// [`Shelf::topset`] (the column reads the two apart: the delta front is the sea's, the delta plain the rivers').
    #[allow(
        clippy::too_many_lines,
        reason = "one law's pass: the blocks, the rounds, the laying, the delta tops, the readings"
    )]
    fn pass(&mut self, state: &mut MacroSolve, dt_yr: f64, threads: usize) {
        use vd_terrain::land::{CONTINENTAL_CRUST_DENSITY_KGM3, WATER_DENSITY_KGM3};
        use vd_terrain::macro_lattice::NO_NODE;
        let steps = f64::from(Z_STEPS_PER_M);
        let sea = f64::from(state.sea_z) / steps;
        let before = state.z.clone();
        let r = &mut self.readings;
        r.passes += 1;
        r.sea_first.get_or_insert(state.sea_z);
        r.sea_last = state.sea_z;
        let m = self.coarse.node_count();
        // 1. The blocks over the connected ocean: their sea area, mean floor (m over the sea's level) and laid rock (m³).
        let mut area = vec![0.0f64; m];
        let mut z0 = vec![0.0f64; m];
        let mut laid = vec![0.0f64; m];
        for (i, &c) in self.parent.iter().enumerate() {
            if state.ocean[i] {
                let a = state.area[i].max(1) as f64;
                area[c as usize] += a;
                z0[c as usize] += (f64::from(state.z[i]) / steps - sea) * a;
                laid[c as usize] += f64::from((state.z[i] - self.base[i]).max(0)) / steps * a;
            }
        }
        for c in 0..m {
            if area[c] > 0.0 {
                z0[c] /= area[c];
            }
        }
        // 2. The sources: each mouth's book at its block, the carried rock with the largest; each block's mouths, their
        // rock (m³) and the water that carried it (m³/yr over the pass) kept for its delta's top. ★ A MOUTH THE COAST LEFT
        // within the pass (B251's third reading, 2026-11-13): its rock and water follow the river down today's receivers to
        // where it meets the sea now. Kept at the old mouth, they were released passes later beside another water. Where the
        // way meets no sea (a closed body), the book keeps them at the old mouth for a later pass, as before.
        let mut source = vec![0.0f64; m];
        let mut mouths: std::collections::BTreeMap<u32, Vec<(u32, f64, f64)>> =
            std::collections::BTreeMap::new();
        let mut kept = std::collections::BTreeMap::new();
        let mut moved = std::collections::BTreeMap::new();
        let mut moved_down = 0.0f64;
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
                moved_down += v as f64 / steps;
            }
            let e: &mut (u128, f64) = moved.entry(at).or_insert((0, 0.0));
            e.0 += v;
            e.1 += w;
        }
        for (&mouth, &(v, w)) in &moved {
            if state.ocean[mouth as usize] {
                let c = self.parent[mouth as usize];
                source[c as usize] += v as f64 / steps;
                mouths
                    .entry(c)
                    .or_default()
                    .push((mouth, v as f64 / steps, w / dt_yr.max(1.0)));
            } else {
                kept.insert(mouth, (v, w));
            }
        }
        r.moved_down += moved_down;
        self.book = kept;
        let supplied: f64 = source.iter().sum();
        r.supplied += supplied;
        if let Some(big) = (0..m).max_by(|&a, &b| source[a].total_cmp(&source[b]).then(b.cmp(&a)))
            && (source[big] + self.carry / steps > 0.0)
        {
            source[big] += self.carry / steps;
            self.carry = 0.0;
        }
        // 3. The implicit step, `a·z + Σ κ(z − z_j) = a·z₀ + s`, over the blocks whose rock moves (the covered set by
        // rounds), ★ WITH THE SEA'S LEVEL AS ITS OBSTACLE (ruling B249 item 5; `docs/investigation/2026-11-13/
        // graded_front.md`): no block's floor stands over the sea. A block the free solve would raise over it is HELD at the
        // sea's level (a delta's top stands at the sea, Kenyon & Turcotte 1985's boundary) and the solve repeated, so the
        // front beyond it is graded by the same diffusion from the sea's level; a held block whose own balance would take
        // rock out of it is let go (the primal–dual active set of the obstacle problem). What a held block receives over
        // what fills it to the sea and what it passes on to the front, `λ = a·z₀ + s + Σ κ·z_j ≥ 0`, is the rock the sea
        // cannot hold within the law's reach this pass: the rivers' delta top (step 5). (S0's cure (b) moved that rock to
        // the nearest room ring by ring and filled each ring to exactly the sea's level: 1.4 % of the globe flat within a
        // metre of the sea, its coast on the blocks' lattice.)
        let kappa = SHELF_DIFFUSIVITY_M2_YR * dt_yr;
        let base: Vec<f64> = (0..m)
            .map(|c| {
                if area[c] > 0.0 {
                    z0[c] - laid[c] / area[c]
                } else {
                    0.0
                }
            })
            .collect();
        let mut moving: Vec<bool> = (0..m)
            .map(|c| (laid[c] > 0.0) | (source[c] > 0.0))
            .collect();
        let mut z: Vec<f64> = (0..m)
            .map(|c| {
                if area[c] > 0.0 {
                    z0[c] + source[c] / area[c]
                } else {
                    0.0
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
        // (S0's form weighted every edge by the narrower block's wet SHARE: a coast block whose few wet nodes face the open
        // sea passed a tenth of what its wet edge carries, and a pocket joined only at a corner was coupled at all.)
        let side = f64::from(1u32 << self.level);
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
        // two blocks' mean depth at the pass's start), each block's own wave climate read there and the two averaged.
        let gravity = self.gravity_m_s2;
        let wave_gain = |c: usize, d: usize| -> f64 {
            let Some(w) = self.waves.as_ref() else {
                return 1.0;
            };
            let h = -0.5 * (z0[c] + z0[d]);
            if h <= 0.0 {
                return 1.0;
            }
            let dw = 0.5 * (wave_mean_d(&w[c], h, gravity) + wave_mean_d(&w[d], h, gravity));
            1.0 + dw / SHELF_DIFFUSIVITY_M2_YR
        };
        let mut adj: Vec<Vec<(u32, f64)>> = vec![Vec::new(); m];
        let mut rounds = 0u32;
        loop {
            rounds += 1;
            // The edges whose upslope block holds laid rock, each once, weighted by their wet cross-section.
            adj.iter_mut().for_each(Vec::clear);
            for c in 0..m {
                if area[c] <= 0.0 {
                    continue;
                }
                for (k, &d) in self.edges[c].iter().enumerate() {
                    if (d == NO_NODE)
                        || (d as usize <= c)
                        || (area[d as usize] <= 0.0)
                        || (self.front && (cross[c][k] == 0))
                    {
                        continue;
                    }
                    let d = d as usize;
                    let up = if z[c] >= z[d] { c } else { d };
                    if !moving[up] {
                        continue;
                    }
                    let w = if self.front {
                        kappa * f64::from(cross[c][k]) / side
                    } else {
                        kappa * (area[c] / self.full[c]).min(area[d] / self.full[d])
                    } * wave_gain(c, d);
                    adj[c].push((d as u32, w));
                    adj[d].push((c as u32, w));
                }
            }
            let domain: Vec<u32> = (0..m as u32)
                .filter(|&c| !held[c as usize] && !adj[c as usize].is_empty())
                .collect();
            for c in 0..m {
                if area[c] <= 0.0 {
                    continue;
                }
                if held[c] {
                    z[c] = 0.0;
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
                if area[c] <= 0.0 {
                    continue;
                }
                let rock = (z[c] - base[c]) * area[c];
                let tol = 1.0e-3 * area[c];
                if moving[c] & (rock < -tol) {
                    moving[c] = false;
                    stilled[c] = true;
                    changed = true;
                } else if !moving[c] & !stilled[c] & (rock > tol) {
                    moving[c] = true;
                    changed = true;
                }
                if !self.front {
                    continue;
                }
                if !held[c] && (z[c] * area[c] > tol) {
                    held[c] = true;
                    changed = true;
                } else if held[c] {
                    let lambda = area[c] * z0[c]
                        + source[c]
                        + adj[c].iter().map(|&(d, w)| w * z[d as usize]).sum::<f64>();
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
                z[c] = 0.0;
            }
        }
        // Each held block's rock past the sea's level (m³): λ, signed (a held block's last small balance below nought is
        // laid by its own fill, never invented).
        let lambda: Vec<f64> = (0..m)
            .map(|c| {
                if held[c] {
                    area[c] * z0[c]
                        + source[c]
                        + adj[c].iter().map(|&(d, w)| w * z[d as usize]).sum::<f64>()
                } else {
                    0.0
                }
            })
            .collect();
        // A block left under its basement (an edge whose direction turned in the last round) is raised to it, and the rock
        // that takes is owed by the next pass's largest source (the carry), counted.
        for c in 0..m {
            if (area[c] > 0.0) & (z[c] < base[c]) {
                let owed = (base[c] - z[c]) * area[c];
                r.created += owed;
                self.carry -= owed * steps;
                z[c] = base[c];
            }
        }
        // 3b. S0's CURE (b), WHERE THE GRADED FRONT IS OFF — THE SEA'S LEVEL BOUNDS THE SEA FLOOR'S FILL (S0's cap walls,
        // 2026-11-12; `docs/investigation/2026-11-12/s0_column_faults.md` §1.3): marine rock fills the ROOM under the sea's
        // level and what a block cannot hold there goes on to the nearest room through the wet blocks around it (the coarse
        // lattice's eight neighbours), ring by ring, each ring filled in proportion to its room; rock no wet block within reach
        // can hold waits in its mouth's book for the next pass (counted). (It fills rings exactly to the sea: the platforms the
        // graded front was benched to cure.)
        if !self.front {
            let mut stamp = vec![u32::MAX; m];
            let over_sea: Vec<usize> = (0..m).filter(|&c| (area[c] > 0.0) & (z[c] > 0.0)).collect();
            for (k, &c) in over_sea.iter().enumerate() {
                let mut excess = z[c] * area[c];
                z[c] = 0.0;
                r.spilled += excess;
                stamp[c] = k as u32;
                let mut ring = vec![c as u32];
                while (excess > 0.0) & !ring.is_empty() {
                    let mut next: Vec<u32> = Vec::new();
                    for &b in &ring {
                        for nb in self.coarse.neighbours(b) {
                            if (nb != NO_NODE)
                                && (area[nb as usize] > 0.0)
                                && (stamp[nb as usize] != k as u32)
                            {
                                stamp[nb as usize] = k as u32;
                                next.push(nb);
                            }
                        }
                    }
                    let room: f64 = next
                        .iter()
                        .map(|&d| (-z[d as usize]).max(0.0) * area[d as usize])
                        .sum();
                    if room > 0.0 {
                        let f = (excess / room).min(1.0);
                        for &d in &next {
                            let d = d as usize;
                            z[d] += f * (-z[d]).max(0.0);
                        }
                        excess = (excess - room).max(0.0);
                    }
                    ring = next;
                }
                if excess > 0.0 {
                    r.held += excess;
                    if let Some(&mouth) = self.nodes
                        [self.start[c] as usize..self.start[c + 1] as usize]
                        .iter()
                        .find(|&&v| state.ocean[v as usize])
                    {
                        self.book.entry(mouth).or_insert((0, 0.0)).0 += (excess * steps) as u128;
                    }
                }
            }
        }
        // 4. Each block's change on its 8 km sea nodes. ★ THE FLOOR THE LAW LEAVES IS SMOOTH (S0's fault 3, 2026-11-12;
        // `docs/investigation/2026-11-12/s0_column_faults.md` §3): the law's reach in a pass (√(D·Δt), ~350 km) is ten blocks,
        // so under it the floor's shorter waves are gone — the rock fills toward the surface the solved block floors make,
        // read BILINEARLY between the blocks' centres (the rebound's smooth read, ruling B37 item 3), each block shifting that
        // surface by one level so it lays or takes exactly its change. A free block's nodes stand under the sea; a HELD
        // block's mean is the sea's level itself, so its nodes follow the same surface through it — the landward ones over
        // the sea, the seaward ones under it, the shoreline where the shifted surface crosses the sea (B249 item 5: never a
        // block filled flat to the sea's level). (S0 filled each block's floor to a flat level of its own, lowest first: every
        // package stepped on the 32.8 km blocks' straight edges.)
        let k = self.level;
        let half = 1i32 << k;
        let d = 2 * half;
        let slot = |si: i32, sj: i32| {
            let r = ((sj + 1) * 3 + (si + 1)) as usize;
            r - usize::from(r > 4)
        };
        // A node's target floor, sixteenths: the solved floors (m over the sea) of its block and the three next to it on its
        // side, by their bilinear weights; a block with no sea, or none at a cube corner, gives its weight to the node's own.
        let target = |i: usize, c: usize| -> f64 {
            let (_, ii, jj) = state.lattice.split(i as u32);
            let a = 2 * (ii & (half - 1)) + 1 - half;
            let b = 2 * (jj & (half - 1)) + 1 - half;
            let (di, dj) = (a.signum(), b.signum());
            let (a, b) = (f64::from(a.abs()), f64::from(b.abs()));
            let df = f64::from(d);
            let around = self.coarse.neighbours(c as u32);
            let mut w_own = (df - a) * (df - b);
            let mut sum = 0.0;
            for (nb, w) in [
                (around[slot(di, 0)], a * (df - b)),
                (around[slot(0, dj)], (df - a) * b),
                (around[slot(di, dj)], a * b),
            ] {
                if (nb != NO_NODE) && (area[nb as usize] > 0.0) {
                    sum += w * z[nb as usize];
                } else {
                    w_own += w;
                }
            }
            sum += w_own * z[c];
            (sum / (df * df) + sea) * steps
        };
        let mut zn = state.z.clone();
        for c in 0..m {
            if area[c] <= 0.0 {
                continue;
            }
            // A held block lays what fills it to the sea's level in the mean (and a last small negative balance off it).
            let change = ((z[c] - z0[c]) * area[c] + lambda[c].min(0.0)) * steps; // sixteenths·m²
            let cap = !held[c];
            let block: Vec<usize> = self.nodes[self.start[c] as usize..self.start[c + 1] as usize]
                .iter()
                .map(|&v| v as usize)
                .filter(|&i| state.ocean[i])
                .collect();
            let mut done = 0.0;
            if change == 0.0 {
                continue;
            }
            // Each node's floor over its target (sixteenths), its area, the cover standing on it and the room under the sea.
            let over: Vec<(f64, f64, f64, f64)> = block
                .iter()
                .map(|&i| {
                    (
                        f64::from(state.z[i]) - target(i, c),
                        state.area[i].max(1) as f64,
                        f64::from((state.z[i] - self.base[i]).max(0)),
                        f64::from((state.sea_z - state.z[i]).max(0)),
                    )
                })
                .collect();
            let wet: f64 = over.iter().map(|o| o.1).sum();
            let rise = |delta: f64, o: f64, room: f64| -> f64 {
                let up = (delta - o).max(0.0);
                if cap { up.min(room) } else { up }
            };
            // The block's one shift, by halving: the rock it lays (`change > 0`, every node filled to the shifted target —
            // a free block's never over the sea) or takes (each node down to it, never under its cover's base) is its change.
            let moved = |delta: f64| -> f64 {
                over.iter()
                    .map(|&(o, a, h, room)| {
                        if change > 0.0 {
                            rise(delta, o, room) * a
                        } else {
                            (o - delta).max(0.0).min(h) * a
                        }
                    })
                    .sum()
            };
            let want = change.abs();
            let (lo0, hi0) = over.iter().fold((f64::MAX, f64::MIN), |(l, h), o| {
                (l.min(o.0 - o.2), h.max(o.0))
            });
            // Every node of a free block filled to the sea: the most it can lay.
            let full = over.iter().fold(f64::MIN, |h, o| h.max(o.0 + o.3));
            let delta = if (change < 0.0) && (moved(lo0) <= want) {
                lo0
            } else if (change > 0.0) && cap && (moved(full) <= want) {
                full
            } else {
                let (mut lo, mut hi) = if change > 0.0 {
                    let top = hi0 + want / wet + 1.0;
                    (lo0.min(hi0) - 1.0, if cap { full.min(top) } else { top })
                } else {
                    (lo0 - 1.0, hi0 + 1.0)
                };
                for _ in 0..64 {
                    let mid = 0.5 * (lo + hi);
                    let more = if change > 0.0 {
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
                0.5 * (lo + hi)
            };
            for (&i, &(o, a, h, room)) in block.iter().zip(&over) {
                if change > 0.0 {
                    let dz = rise(delta, o, room).floor() as i32;
                    if dz >= 1 {
                        zn[i] += dz;
                        done += f64::from(dz) * a;
                    }
                } else {
                    let take = (o - delta).max(0.0).min(h).floor() as i32;
                    if take > 0 {
                        zn[i] -= take;
                        done -= f64::from(take) * a;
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
        for list in mouths.values() {
            for &(_, v, q) in list {
                let ratio = if q > 0.0 {
                    v / dt_yr.max(1.0) / q
                } else {
                    f64::INFINITY
                };
                for (k, bound) in [1.0e-3, 1.0e-2, 1.0e-1].into_iter().enumerate() {
                    if ratio > bound {
                        r.load_over[k] += v;
                    }
                }
                if q <= 0.0 {
                    r.load_over[3] += v;
                }
            }
        }
        if std::env::var_os("VD_BENCH_SPIKES").is_some() {
            let (mut all, mut over, mut dry) = (0.0f64, [0.0f64; 3], 0.0f64);
            for list in mouths.values() {
                for &(_, v, q) in list {
                    let ratio = if q > 0.0 {
                        v / dt_yr.max(1.0) / q
                    } else {
                        f64::INFINITY
                    };
                    all += v;
                    for (k, bound) in [1.0e-3, 1.0e-2, 1.0e-1].into_iter().enumerate() {
                        if ratio > bound {
                            over[k] += v;
                        }
                    }
                    if q <= 0.0 {
                        dry += v;
                    }
                }
            }
            if all > 0.0 {
                eprintln!(
                    "MOUTHS pass {}: {:.3e} km³ handed the sea; by rock-to-water over 10⁻³ {:.1} %, over 10⁻² {:.1} %, over 10⁻¹ \
                     {:.1} %, at mouths with no discharge {:.1} %",
                    r.passes - 1,
                    all / 1.0e9,
                    100.0 * over[0] / all,
                    100.0 * over[1] / all,
                    100.0 * over[2] / all,
                    100.0 * dry / all
                );
                // ★ WHERE THE HIGH LOADS COME FROM (B251's reading): each mouth's catchment (the area that drains to it down
                // the water's tree, in nodes of the mean area), and the rock over a hundredth of rock to water split by it;
                // the rock-weighted and the water-weighted ratio over every mouth.
                let n = state.node_count();
                let mut up: Vec<f64> = state.area.iter().map(|&a| a.max(1) as f64).collect();
                for &v in &state.order {
                    let r = state.receiver[v as usize];
                    if r != vd_terrain::macro_lattice::NO_NODE {
                        up[r as usize] += up[v as usize];
                    }
                }
                let node_m2 = state.area.iter().map(|&a| a as f64).sum::<f64>() / n as f64;
                let (mut water, mut rock_yr) = (0.0f64, 0.0f64);
                let mut by = [[0.0f64; 2]; 4];
                for list in mouths.values() {
                    for &(mouth, v, q) in list {
                        water += q;
                        rock_yr += v / dt_yr.max(1.0);
                        let nodes = up[mouth as usize] / node_m2;
                        let class = usize::from(nodes >= 10.0)
                            + usize::from(nodes >= 100.0)
                            + usize::from(nodes >= 1_000.0);
                        by[class][0] += v;
                        if (q <= 0.0) || (v / dt_yr.max(1.0) / q > 1.0e-2) {
                            by[class][1] += v;
                        }
                    }
                }
                let high: f64 = by.iter().map(|c| c[1]).sum::<f64>().max(1.0);
                eprintln!(
                    "MOUTHS-BY-CATCHMENT pass {}: the water to the sea {:.3e} km³/yr, the rock {:.3e} km³/yr (the mean ratio \
                     {:.2e}); the rock by its mouth's catchment under 10 / 10–100 / 100–1000 / over 1000 nodes {:.1} / {:.1} / \
                     {:.1} / {:.1} %; of the rock over 10⁻² {:.1} / {:.1} / {:.1} / {:.1} %",
                    r.passes - 1,
                    water / 1.0e9,
                    rock_yr / 1.0e9,
                    rock_yr / water.max(1.0),
                    100.0 * by[0][0] / all,
                    100.0 * by[1][0] / all,
                    100.0 * by[2][0] / all,
                    100.0 * by[3][0] / all,
                    100.0 * by[0][1] / high,
                    100.0 * by[1][1] / high,
                    100.0 * by[2][1] / high,
                    100.0 * by[3][1] / high
                );
            }
        }
        let mut fan_log: Vec<(f64, f64, f64, f64, f64)> = Vec::new();
        if lambda.iter().any(|&l| l > 0.0) {
            let n = state.node_count();
            let mut up: Vec<f64> = state.area.iter().map(|&a| a.max(1) as f64).collect();
            for &v in &state.order {
                let rcv = state.receiver[v as usize];
                if rcv != NO_NODE {
                    up[rcv as usize] += up[v as usize];
                }
            }
            let basement =
                f64::from(vd_terrain::strata::Province::CrystallineBasement.erodibility_q8());
            let mut fans: Vec<(f64, u32, f64, f64, f64)> = Vec::new();
            for c in 0..m {
                let l = lambda[c];
                if l <= 0.0 {
                    continue;
                }
                r.to_tops += l;
                let (mut q, mut a_d) = (0.0f64, 0.0f64);
                let mut main: Option<(f64, u32)> = None;
                for &(mouth, _, qm) in mouths.get(&(c as u32)).into_iter().flatten() {
                    q += qm;
                    a_d += up[mouth as usize];
                    if main.is_none_or(|(b, bm)| (qm > b) | ((qm == b) & (mouth < bm))) {
                        main = Some((qm, mouth));
                    }
                }
                let q_s = source[c] / dt_yr.max(1.0);
                let slope = main.filter(|_| q > 0.0).map(|(_, p)| {
                    let rock = f64::from(state.erodibility_q8[p as usize]) / basement;
                    (DEPOSIT_V_M_YR * q_s
                        / (vd_terrain::solve::JOINT_K_LP * rock * q * (q + DEPOSIT_V_M_YR * a_d)))
                        .powf(1.0 / vd_terrain::solve::JOINT_N)
                });
                match (main, slope) {
                    (Some((_, p)), Some(sl)) if (sl > 0.0) & sl.is_finite() => {
                        fans.push((l, p, sl, q, q_s));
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
                            self.book.entry(at).or_insert((0, 0.0)).0 += (l * steps) as u128;
                        } else {
                            self.carry += l * steps;
                        }
                    }
                }
            }
            fans.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            for &(volume, p, ..) in &fans {
                let over_m = f64::from(zn[p as usize] - state.sea_z) / steps;
                if over_m > 0.0 {
                    r.fans_over_sea += 1;
                    r.fan_over_sea_volume += volume;
                    r.fan_mouth_over_sea_max = r.fan_mouth_over_sea_max.max(over_m);
                }
            }
            let scratch = self.scratch.get_or_insert_with(|| FanScratch::of(n));
            let nbrs = self
                .fan_nbrs
                .get_or_insert_with(|| {
                    std::sync::Arc::new(vd_terrain::par::map(n, threads, |i| {
                        state.lattice.neighbours(i as u32)
                    }))
                })
                .clone();
            let dirs = self
                .fan_dirs
                .get_or_insert_with(|| {
                    std::sync::Arc::new(vd_terrain::par::map(n, threads, |i| {
                        state.lattice.direction(i as u32)
                    }))
                })
                .clone();
            let started = std::time::Instant::now();
            let (laid, replanned, clock) = lay_fans(
                &mut zn,
                &state.lattice,
                &state.area,
                &fans,
                f64::from(state.sea_z),
                scratch,
                &mut self.fan_workers,
                Some(nbrs),
                Some(dirs),
                threads,
            );
            self.fan_clock.add(
                started.elapsed().as_secs_f64(),
                clock,
                fans.len(),
                replanned,
            );
            if std::env::var_os("VD_BENCH_SPIKES").is_some() {
                eprintln!(
                    "FANS-PAR pass {}: {} fans on {threads} threads, {replanned} planned again",
                    r.passes - 1,
                    fans.len()
                );
            }
            for (&(volume, _, slope, q, q_s), &(put, reach, apex)) in fans.iter().zip(&laid) {
                self.carry += volume * steps - put;
                fan_log.push((apex, slope, q, q_s, volume));
                r.fans += 1;
                r.fan_reach_max = r.fan_reach_max.max(reach);
                r.fan_slope_sum += slope * volume;
                r.fan_volume += volume;
                r.fan_slope_min = if r.fans == 1 {
                    slope
                } else {
                    r.fan_slope_min.min(slope)
                };
                r.fan_slope_max = r.fan_slope_max.max(slope);
                r.fan_apex_max = r.fan_apex_max.max(apex);
            }
        }
        // The pass's delta tops, on stderr with the stage reading (`VD_BENCH_SPIKES`): held blocks, λ, the fans, the highest
        // apex over the sea with its slope, discharge, load and volume.
        if std::env::var_os("VD_BENCH_SPIKES").is_some() && !fan_log.is_empty() {
            let top = fan_log
                .iter()
                .copied()
                .max_by(|a, b| a.0.total_cmp(&b.0))
                .unwrap_or_default();
            let mut sl: Vec<f64> = fan_log.iter().map(|f| f.1).collect();
            sl.sort_by(f64::total_cmp);
            let all: f64 = fan_log.iter().map(|f| f.4).sum();
            let steep = |b: f64| {
                100.0 * fan_log.iter().filter(|f| f.1 > b).map(|f| f.4).sum::<f64>() / all.max(1.0)
            };
            eprintln!(
                "FANS pass {}: {} held blocks, λ {:.3e} km³ by {} fans (slope 50th/90th/max {:.1e} / {:.1e} / {:.1e}; λ in fans \
                 steeper than 10⁻² {:.1} %, than 10⁻¹ {:.1} %); the highest apex {:.0} m over the sea (slope {:.2e}, Q {:.2e} m³/yr, \
                 load {:.2e} m³/yr, {:.3e} km³)",
                r.passes - 1,
                held.iter().filter(|&&h| h).count(),
                fan_log.iter().map(|f| f.4).sum::<f64>() / 1.0e9,
                fan_log.len(),
                sl[sl.len() / 2],
                sl[sl.len() * 9 / 10],
                sl[sl.len() - 1],
                steep(1.0e-2),
                steep(1.0e-1),
                top.0,
                top.1,
                top.2,
                top.3,
                top.4 / 1.0e9
            );
        }
        r.held_blocks += held.iter().filter(|&&h| h).count() as u64;
        // 6. The pass's change node by node: under the sea it loads the plate at the sediment's density less sea water's (Q6)
        // and is laid now; over the sea (the delta plain) it is staged for [`Shelf::topset`] and loads in the air.
        let load = (SEDIMENT_DENSITY_KGM3 - WATER_DENSITY_KGM3) / CONTINENTAL_CRUST_DENSITY_KGM3;
        let shallow = state.sea_z - 200 * Z_STEPS_PER_M;
        self.staged.clear();
        for i in 0..zn.len() {
            let (was, now) = (before[i], zn[i]);
            if now == was {
                continue;
            }
            let a = state.area[i].max(1) as f64 / steps;
            if now < was {
                let take = was - now;
                state.z[i] = now;
                state.pending[i] += (f64::from(take) * load).round() as i32;
                r.taken += f64::from(take) * a;
                continue;
            }
            let under = (now.min(state.sea_z.max(was)) - was).max(0);
            let over = now - was - under;
            state.z[i] = was + under;
            state.pending[i] -= (f64::from(under) * load).round() as i32;
            r.laid += f64::from(now - was) * a;
            if now >= shallow {
                r.shallow += f64::from(now - was) * a;
            }
            if over > 0 {
                self.staged.push((i as u32, over));
                r.new_land += 1;
            }
        }
        // The lays on bare basement re-base the cover there.
        self.surface(&state.z);
    }

    /// ★ THE DELTA PLAIN (B249 item 5): the pass's rock over the sea's level, staged by [`Shelf::pass`], laid — the rivers'
    /// own system, loading the plate in the air.
    fn topset(&mut self, state: &mut MacroSolve) {
        use vd_terrain::land::CONTINENTAL_CRUST_DENSITY_KGM3;
        let air = SEDIMENT_DENSITY_KGM3 / CONTINENTAL_CRUST_DENSITY_KGM3;
        for &(i, over) in &self.staged {
            let i = i as usize;
            state.z[i] += over;
            state.pending[i] -= (f64::from(over) * air).round() as i32;
        }
        self.staged.clear();
        self.surface(&state.z);
    }

    /// The ground moved by the surface since the last step: rock laid on bare basement re-bases the cover there (the column's
    /// rule; [`CoverBases::surface`]).
    fn surface(&mut self, z: &[i32]) {
        for ((b, m), &h) in self.base.iter_mut().zip(self.mark.iter_mut()).zip(z) {
            if (h > *m) & (*m < *b) {
                *b = *m;
            }
            *m = h;
        }
    }

    /// The rock moved since the last step: the base rides it.
    fn rock(&mut self, z: &[i32]) {
        for ((b, m), &h) in self.base.iter_mut().zip(self.mark.iter_mut()).zip(z) {
            *b += h - *m;
            *m = h;
        }
    }

    /// ★ THE SEA FLOOR'S SINK, the pass's fifth and last step after [`Shelf::pass`] (apart, so the column reads it alone):
    /// the laid rock on oceanic crust goes down with its floor.
    fn sink(&mut self, state: &mut MacroSolve, dt_yr: f64) {
        use vd_terrain::land::{CONTINENTAL_CRUST_DENSITY_KGM3, WATER_DENSITY_KGM3};
        let steps = f64::from(Z_STEPS_PER_M);
        let load = (SEDIMENT_DENSITY_KGM3 - WATER_DENSITY_KGM3) / CONTINENTAL_CRUST_DENSITY_KGM3;
        let r = &mut self.readings;
        if self.sink_per_yr > 0.0 {
            for i in 0..self.base.len() {
                let (held, share) = ((state.z[i] - self.base[i]).max(0), self.oceanic[i]);
                if (held <= 0) | (share <= 0.0) {
                    continue;
                }
                let gone = 1.0 - (-self.sink_per_yr * f64::from(share) * dt_yr).exp();
                let exact = f64::from(held) * gone + f64::from(self.sink_frac[i]);
                let take = (exact.floor() as i32).min(held);
                self.sink_frac[i] = (exact - f64::from(take)) as f32;
                if take > 0 {
                    state.z[i] -= take;
                    state.pending[i] += (f64::from(take) * load).round() as i32;
                    r.sunk += f64::from(take) / steps * state.area[i].max(1) as f64;
                }
            }
        }
        self.surface(&state.z);
    }

    /// The laid rock standing at the solve's end on oceanic and on continental crust (by each node's share), m³.
    fn stock_by_crust(&self, state: &MacroSolve) -> (f64, f64) {
        let steps = f64::from(Z_STEPS_PER_M);
        let (mut oc, mut co) = (0.0, 0.0);
        for (i, &share) in self.oceanic.iter().enumerate() {
            let v =
                f64::from((state.z[i] - self.base[i]).max(0)) / steps * state.area[i].max(1) as f64;
            oc += v * f64::from(share);
            co += v * (1.0 - f64::from(share));
        }
        (oc, co)
    }
}

/// The conjugate gradients for the shelf's implicit step on `domain` (Jacobi-preconditioned; the matrix `a + Σκ` on the
/// diagonal and `−κ` off it, symmetric and positive definite), from `z` as it stands. Returns the steps and whether the
/// residual fell under the tolerance.
fn shelf_cg(
    domain: &[u32],
    adj: &[Vec<(u32, f64)>],
    area: &[f64],
    z0: &[f64],
    source: &[f64],
    z: &mut [f64],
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
    let diag: Vec<f64> = domain
        .iter()
        .map(|&c| area[c as usize] + adj[c as usize].iter().map(|&(_, w)| w).sum::<f64>())
        .collect();
    // The neighbours outside the domain hold their own values: on the right-hand side.
    let rhs: Vec<f64> = domain
        .iter()
        .map(|&c| {
            let c = c as usize;
            area[c] * z0[c]
                + source[c]
                + adj[c]
                    .iter()
                    .filter(|&&(d, _)| local[d as usize] == u32::MAX)
                    .map(|&(d, w)| w * z[d as usize])
                    .sum::<f64>()
        })
        .collect();
    let apply = |x: &[f64]| -> Vec<f64> {
        let parts = vd_terrain::par::per_range(n, threads, |r| {
            r.map(|k| {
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
            .collect::<Vec<f64>>()
        });
        parts.into_iter().flatten().collect()
    };
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let mut x: Vec<f64> = domain.iter().map(|&c| z[c as usize]).collect();
    let ax = apply(&x);
    let mut res: Vec<f64> = rhs.iter().zip(&ax).map(|(b, a)| b - a).collect();
    let mut pre: Vec<f64> = res.iter().zip(&diag).map(|(r, d)| r / d).collect();
    let mut dir = pre.clone();
    let mut rz = dot(&res, &pre);
    let norm_b = dot(&rhs, &rhs).sqrt().max(1.0);
    let mut steps = 0u32;
    let mut converged = dot(&res, &res).sqrt() <= SHELF_CG_TOLERANCE * norm_b;
    while !converged && (steps < SHELF_CG_BOUND) {
        steps += 1;
        let q = apply(&dir);
        let alpha = rz / dot(&dir, &q);
        for k in 0..n {
            x[k] += alpha * dir[k];
            res[k] -= alpha * q[k];
        }
        converged = dot(&res, &res).sqrt() <= SHELF_CG_TOLERANCE * norm_b;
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

/// The delta fans' scratch over the solve: a visit stamp per node, and each node's distance from the fan's mouth (m) under
/// the fan's own stamp.
struct FanScratch {
    seen: Vec<u32>,
    tick: u32,
    dist_at: Vec<u32>,
    dist: Vec<f32>,
    fan_tick: u32,
    #[cfg(test)]
    queue: Vec<u32>,
    /// The flood's nodes waiting by their threshold ([`fan_plan`]).
    heap: std::collections::BinaryHeap<std::cmp::Reverse<(u64, u32)>>,
    /// Each node's eight neighbours, read once for the run ([`lay_fans`]); `None` reads the lattice at each step.
    nbrs: Option<std::sync::Arc<Vec<[u32; 8]>>>,
    /// Each node's unit direction, read once for the run: a fan's chords from its mouth without the two bends a chord
    /// takes ([`fan_plan`]); `None` reads the lattice's chord.
    dirs: Option<std::sync::Arc<Vec<[vd_recipe::Gi; 3]>>>,
}

impl FanScratch {
    fn of(n: usize) -> FanScratch {
        FanScratch {
            seen: vec![0; n],
            tick: 0,
            dist_at: vec![0; n],
            dist: vec![0.0; n],
            fan_tick: 0,
            #[cfg(test)]
            queue: Vec::new(),
            heap: std::collections::BinaryHeap::new(),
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
    z: &[std::sync::atomic::AtomicI32],
    lattice: &vd_terrain::macro_lattice::MacroLattice,
    area: &[u64],
    p: u32,
    slope: f64,
    apex: f64,
    sea: f64,
    s: &mut FanScratch,
    mut out: Option<&mut Vec<(u32, f64)>>,
) -> (f64, f64) {
    use vd_terrain::macro_lattice::NO_NODE;
    let z = |i: u32| z[i as usize].load(std::sync::atomic::Ordering::Relaxed);
    // A mouth over the sea is the fan's source, never filled ([`fan_plan`]'s rule).
    let over = f64::from(z(p)) > sea;
    if (!over && (f64::from(z(p)) >= apex)) | (apex <= sea) {
        return (0.0, 0.0);
    }
    s.tick = s.tick.wrapping_add(1);
    if s.tick == 0 {
        s.seen.fill(0);
        s.tick = 1;
    }
    let (tick, fan_tick) = (s.tick, s.fan_tick);
    let dist = |x: u32, s: &mut FanScratch| -> f64 {
        let i = x as usize;
        if s.dist_at[i] != fan_tick {
            s.dist_at[i] = fan_tick;
            s.dist[i] = lattice.chord_m(p, x) as f32;
        }
        f64::from(s.dist[i])
    };
    let mut queue = std::mem::take(&mut s.queue);
    queue.clear();
    s.seen[p as usize] = tick;
    queue.push(p);
    let (mut volume, mut reach) = (0.0f64, 0.0f64);
    let mut k = 0;
    while k < queue.len() {
        let x = queue[k];
        k += 1;
        let d = dist(x, s);
        let t = apex - slope * d;
        if !(over && (x == p)) {
            volume += (t - f64::from(z(x))) * area[x as usize].max(1) as f64;
            reach = reach.max(d);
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
            if (f64::from(z(nb)) < t) & (t > sea) {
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
/// land and sea alike: the sea inside the fan's shoreline fills from its floor (the shoreline advances round the mouth), the
/// river's lowest reach backfills — the apex the one height that lays the volume. Where even the least fan (the mouth's own
/// node to the sea's level) holds more than the volume, the volume fills the mouth's node under the sea. Returns the rock
/// laid (sixteenths·m²; under the volume by each node's part of a sixteenth, which the caller carries), the fan's reach (m)
/// and its apex over the sea (m). The solve lays its fans through [`lay_fans`]; this one-fan form is the tests'.
#[cfg(test)]
#[allow(
    clippy::too_many_arguments,
    reason = "the fan's ground, lattice, areas, mouth, slope, volume, sea and scratch"
)]
fn fan(
    z: &mut [i32],
    lattice: &vd_terrain::macro_lattice::MacroLattice,
    area: &[u64],
    p: u32,
    slope: f64,
    volume: f64,
    sea: f64,
    s: &mut FanScratch,
) -> (f64, f64, f64) {
    let ground = cells_of(z);
    let plan = fan_plan(&ground, lattice, area, p, slope, volume, sea, s, None);
    for &(x, dz) in &plan.writes {
        z[x as usize] += dz;
    }
    (plan.put, plan.reach, plan.apex)
}

/// The ground as cells the fans' planners read while the fans are laid ([`lay_fans`]).
fn cells_of(z: &[i32]) -> Vec<std::sync::atomic::AtomicI32> {
    z.iter()
        .map(|&v| std::sync::atomic::AtomicI32::new(v))
        .collect()
}

/// ★ ONE FAN PLANNED ON A GIVEN GROUND (the parallel graded front, 2026-11-14): what [`fan`] lays, as each node's rise
/// (sixteenths) without laying it, with the rock laid (sixteenths·m²), the reach (m) and the apex over the sea (m) — the
/// same numbers [`fan`] returns. With `read`, the nodes whose ground the plan read besides their neighbours (which the
/// caller adds): every node the flood took. A plan whose read nodes and their neighbours no other fan changed lays exactly
/// what [`fan`] lays on today's ground.
struct FanPlan {
    writes: Vec<(u32, i32)>,
    put: f64,
    reach: f64,
    apex: f64,
}

/// An apex as the flood's heap orders it: the f64's total order in the bits of a u64.
fn fan_key(apex: f64) -> u64 {
    let b = apex.to_bits();
    if b >> 63 == 1 { !b } else { b | (1 << 63) }
}

/// The apex of a [`fan_key`].
fn fan_apex(key: u64) -> f64 {
    if key >> 63 == 1 {
        f64::from_bits(key & !(1 << 63))
    } else {
        f64::from_bits(!key)
    }
}

/// ★ THE FAN BY ITS FLOOD (2026-11-14; it replaces the search by halving, fifty fills a fan, whose one-thread cost was the
/// graded front's whole pass): the apex that lays the volume, in one sweep over the fan. A node joins the fan at its
/// THRESHOLD — the lowest apex whose surface `A − S·d` stands over the node's ground and over the sea's level on every node
/// of some path from the mouth: along a path the highest `max(z + S·d, sea + S·d)`, the least over the paths, taken by a
/// priority flood (the nodes in threshold order; Planchon & Darboux 2002's order on the fan's own surface). Between two
/// thresholds the fill under the surface is linear in the apex, `A·Σa − S·Σd·a − Σz·a` over the nodes joined; at a threshold
/// it jumps by the joining nodes' whole depth. The nodes are taken until the fill reaches the volume: inside a linear stretch
/// the apex solves it exactly; at a jump the apex is the threshold, the nodes joined under it are the fan's, and the rest
/// fills the nearest joining node from its floor (the delta's front advancing) — what the search by halving converges to
/// ([`fan_plan_by_bisection`], the tests' reference: the same law, its apex within the halving's last step). Where even the
/// least fan (the mouth's own node to the sea's level) holds more than the volume, the volume fills that node under the sea.
/// A mouth over the sea is the fan's source, never one of its filled nodes: the flood starts from its ring.
#[allow(
    clippy::too_many_arguments,
    reason = "the fan's ground, lattice, areas, mouth, slope, volume, sea, scratch and read nodes"
)]
fn fan_plan(
    ground: &[std::sync::atomic::AtomicI32],
    lattice: &vd_terrain::macro_lattice::MacroLattice,
    area: &[u64],
    p: u32,
    slope: f64,
    volume: f64,
    sea: f64,
    s: &mut FanScratch,
    read: Option<&mut Vec<u32>>,
) -> FanPlan {
    use std::cmp::Reverse;
    use vd_terrain::macro_lattice::NO_NODE;
    let steps = f64::from(Z_STEPS_PER_M);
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
    let at = |i: u32| ground[i as usize].load(std::sync::atomic::Ordering::Relaxed);
    let a = |i: u32| area[i as usize].max(1) as f64;
    let mouth = s.dirs.as_ref().map(|t| t[p as usize]);
    let dist = |x: u32, s: &mut FanScratch| -> f64 {
        let i = x as usize;
        if s.dist_at[i] != fan_tick {
            s.dist_at[i] = fan_tick;
            s.dist[i] = match (mouth, s.dirs.as_ref()) {
                (Some(m), Some(t)) => lattice.chord_between_directions(m, t[i]),
                _ => lattice.chord_m(p, x),
            } as f32;
        }
        f64::from(s.dist[i])
    };
    let zp = f64::from(at(p));
    // ★ A MOUTH OVER THE SEA (2026-11-15; the graded front's run, `docs/investigation/2026-11-13/graded_front.md` §10.4): the
    // river reaches the sea past its mouth's node, so that node is the fan's SOURCE, never one of its filled nodes — the
    // flood starts from its ring at their own thresholds, the least apex the sea's level. Before, the mouth joined at its own
    // height and every node under it joined with it: the fan laid nothing, reported the mouth's height as its apex and read
    // the whole body.
    let over = zp > sea;
    // The least fan: the mouth's node alone filled to the sea's level (none over the sea).
    let least = (sea - zp).max(0.0) * a(p);
    if least >= volume {
        let dz = (volume / a(p)).floor() as i32;
        if let Some(read) = read {
            read.push(p);
        }
        return FanPlan {
            writes: vec![(p, dz)],
            put: f64::from(dz) * a(p),
            reach: 0.0,
            apex: f64::from(at(p) + dz) / steps - sea / steps,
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
            let threshold = (f64::from(at(nb)) + slope * d).max(sea + slope * d);
            heap.push(Reverse((fan_key(threshold), nb)));
        }
    } else {
        heap.push(Reverse((fan_key(zp.max(sea)), p)));
    }
    let (mut sum_a, mut sum_da, mut sum_za) = (0.0f64, 0.0f64, 0.0f64);
    let mut joined: Vec<u32> = Vec::new();
    let mut level: Vec<u32> = Vec::new();
    let mut joining: Vec<u32> = Vec::new();
    let apex = loop {
        let Some(&Reverse((key, _))) = heap.peek() else {
            break (volume + slope * sum_da + sum_za) / sum_a;
        };
        let k = fan_apex(key);
        // The fill just under this threshold, by the nodes joined so far: the volume reached inside the stretch before it.
        let under = if joined.is_empty() {
            0.0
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
                let threshold = k.max(f64::from(at(nb)) + slope * d).max(sea + slope * d);
                heap.push(Reverse((fan_key(threshold), nb)));
            }
        }
        let mut jump = 0.0f64;
        for &x in &level {
            let d = dist(x, s);
            jump += (k - slope * d - f64::from(at(x))) * a(x);
        }
        if under + jump >= volume {
            joining.extend_from_slice(&level);
            break k;
        }
        for &x in &level {
            let d = dist(x, s);
            sum_a += a(x);
            sum_da += d * a(x);
            sum_za += f64::from(at(x)) * a(x);
            joined.push(x);
        }
    };
    s.heap = heap;
    let (mut filled, mut reach) = (0.0f64, 0.0f64);
    let mut put = 0.0;
    let mut writes = Vec::with_capacity(joined.len() + 1);
    for &x in &joined {
        let d = dist(x, s);
        let t = apex - slope * d;
        filled += (t - f64::from(at(x))) * a(x);
        reach = reach.max(d);
        let dz = (t - f64::from(at(x))).floor() as i32;
        if dz >= 1 {
            writes.push((x, dz));
            put += f64::from(dz) * a(x);
        }
    }
    // The front: the nearest node joining at the threshold, filled from its floor with the rest, never over the surface.
    if let Some(x) = joining
        .iter()
        .copied()
        .min_by_key(|&x| (lattice.chord_m(p, x), x))
    {
        let t = apex - slope * dist(x, s);
        let dz = ((volume - filled) / a(x)).min(t - f64::from(at(x))).floor() as i32;
        if dz >= 1 {
            writes.push((x, dz));
            put += f64::from(dz) * a(x);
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
    ground: &[std::sync::atomic::AtomicI32],
    lattice: &vd_terrain::macro_lattice::MacroLattice,
    area: &[u64],
    p: u32,
    slope: f64,
    volume: f64,
    sea: f64,
    s: &mut FanScratch,
) -> FanPlan {
    let steps = f64::from(Z_STEPS_PER_M);
    let slope = slope * steps;
    s.fan_tick = s.fan_tick.wrapping_add(1);
    if s.fan_tick == 0 {
        s.dist_at.fill(0);
        s.fan_tick = 1;
    }
    let at = |i: u32| ground[i as usize].load(std::sync::atomic::Ordering::Relaxed);
    let z = ground;
    // The least apex the sea's level: a mouth under it is filled to it first; one over it is the fan's source only.
    let low = sea;
    let least = (sea - f64::from(at(p))).max(0.0) * area[p as usize].max(1) as f64;
    if least >= volume {
        let dz = (volume / area[p as usize].max(1) as f64).floor() as i32;
        return FanPlan {
            writes: vec![(p, dz)],
            put: f64::from(dz) * area[p as usize].max(1) as f64,
            reach: 0.0,
            apex: f64::from(at(p) + dz) / steps - sea / steps,
        };
    }
    let (mut lo, mut rise) = (low, 1.0);
    let mut hi = low + rise;
    while fan_fill(z, lattice, area, p, slope, hi, sea, s, None).0 < volume {
        lo = hi;
        rise *= 2.0;
        hi = low + rise;
    }
    for _ in 0..50 {
        let mid = 0.5 * (lo + hi);
        if fan_fill(z, lattice, area, p, slope, mid, sea, s, None).0 < volume {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let mut cells = Vec::new();
    let (filled, reach) = fan_fill(z, lattice, area, p, slope, lo, sea, s, Some(&mut cells));
    let mut next = Vec::new();
    fan_fill(z, lattice, area, p, slope, hi, sea, s, Some(&mut next));
    let mut held: Vec<u32> = cells.iter().map(|&(x, _)| x).collect();
    held.sort_unstable();
    let front = next
        .iter()
        .filter(|(x, _)| held.binary_search(x).is_err())
        .min_by_key(|&&(x, _)| (lattice.chord_m(p, x), x))
        .copied();
    let mut put = 0.0;
    let mut writes = Vec::with_capacity(cells.len() + 1);
    for (x, t) in cells {
        let dz = (t - f64::from(at(x))).floor() as i32;
        if dz >= 1 {
            writes.push((x, dz));
            put += f64::from(dz) * area[x as usize].max(1) as f64;
        }
    }
    if let Some((x, t)) = front {
        let a = area[x as usize].max(1) as f64;
        let dz = ((volume - filled) / a).min(t - f64::from(at(x))).floor() as i32;
        if dz >= 1 {
            writes.push((x, dz));
            put += f64::from(dz) * a;
        }
    }
    FanPlan {
        writes,
        put,
        reach,
        apex: (lo - sea) / steps,
    }
}

/// ★ THE FANS ON EVERY CORE, THE SAME BYTES (the owner, 2026-11-14: "Please use all cores"): the fans laid in their order
/// (largest first) by this thread while `threads` planners plan the next ones ahead, each on the ground as it stands when it
/// starts — the fans laid by then (`seen`) and maybe parts of later ones. A plan is laid as planned unless a fan laid after
/// its `seen` raised a node it read or a neighbour of one ([`fan_stale`]); then it is planned again here on today's ground.
/// Every fan so lays exactly what the one-thread loop lays (a plan that read only nodes no later fan touched read the ground
/// the one-thread loop reads). The planners run at most `2·threads` fans ahead of the last laid (a plan far ahead is more
/// often stale); no batch waits for its slowest fan. Returns each fan's rock laid, reach and apex in the fans' order, and how
/// many were planned again.
#[allow(
    clippy::too_many_arguments,
    reason = "the ground, lattice, areas, the fans, sea, scratches, neighbours and threads"
)]
fn lay_fans(
    z: &mut [i32],
    lattice: &vd_terrain::macro_lattice::MacroLattice,
    area: &[u64],
    fans: &[(f64, u32, f64, f64, f64)],
    sea: f64,
    scratch: &mut FanScratch,
    workers: &mut Vec<FanScratch>,
    nbrs: Option<std::sync::Arc<Vec<[u32; 8]>>>,
    dirs: Option<std::sync::Arc<Vec<[vd_recipe::Gi; 3]>>>,
    threads: usize,
) -> (Vec<(f64, f64, f64)>, u64, FanClock) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let mut clock = FanClock::default();
    let steps = f64::from(Z_STEPS_PER_M);
    let n = lattice.node_count();
    let threads = threads.max(1);
    let ground = cells_of(z);
    let mut written = vec![0u32; n];
    let mut out = Vec::with_capacity(fans.len());
    let mut replanned = 0u64;
    scratch.nbrs.clone_from(&nbrs);
    scratch.dirs.clone_from(&dirs);
    let lay = |plan: &FanPlan, k: usize, written: &mut [u32]| {
        for &(x, dz) in &plan.writes {
            let cell = &ground[x as usize];
            cell.store(cell.load(Ordering::Relaxed) + dz, Ordering::Relaxed);
            written[x as usize] = k as u32 + 1;
        }
    };
    if threads == 1 {
        for (k, &(volume, mouth, slope, _, _)) in fans.iter().enumerate() {
            let plan = fan_plan(
                &ground,
                lattice,
                area,
                mouth,
                slope,
                volume * steps,
                sea,
                scratch,
                None,
            );
            lay(&plan, k, &mut written);
            out.push((plan.put, plan.reach, plan.apex));
        }
    } else {
        while workers.len() < threads {
            workers.push(FanScratch::of(n));
        }
        for w in workers.iter_mut() {
            w.nbrs.clone_from(&nbrs);
            w.dirs.clone_from(&dirs);
        }
        let next = AtomicUsize::new(0);
        let laid = AtomicUsize::new(0);
        let ahead = 2 * threads;
        let (tx, rx) = std::sync::mpsc::channel::<(usize, FanPlan, Vec<u32>, usize)>();
        std::thread::scope(|sc| {
            for scr in workers.iter_mut().take(threads) {
                let tx = tx.clone();
                let (next, laid, ground) = (&next, &laid, &ground);
                sc.spawn(move || {
                    loop {
                        let k = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&(volume, mouth, slope, _, _)) = fans.get(k) else {
                            break;
                        };
                        while k >= laid.load(Ordering::Acquire) + ahead {
                            std::thread::park_timeout(std::time::Duration::from_micros(100));
                        }
                        let seen = laid.load(Ordering::Acquire);
                        let mut read = Vec::new();
                        let plan = fan_plan(
                            ground,
                            lattice,
                            area,
                            mouth,
                            slope,
                            volume * steps,
                            sea,
                            scr,
                            Some(&mut read),
                        );
                        if tx.send((k, plan, read, seen)).is_err() {
                            break;
                        }
                    }
                });
            }
            drop(tx);
            let mut early: Vec<Option<(FanPlan, Vec<u32>, usize)>> =
                (0..fans.len()).map(|_| None).collect();
            for (k, &(volume, mouth, slope, _, _)) in fans.iter().enumerate() {
                let waited = std::time::Instant::now();
                while early[k].is_none() {
                    let (j, plan, read, seen) = rx.recv().expect("every fan is planned");
                    early[j] = Some((plan, read, seen));
                }
                let (plan, read, seen) = early[k].take().expect("this fan's plan");
                clock.wait_s += waited.elapsed().as_secs_f64();
                let plan = if fan_stale(&read, seen, &written, lattice, nbrs.as_deref()) {
                    replanned += 1;
                    let again = std::time::Instant::now();
                    let plan = fan_plan(
                        &ground,
                        lattice,
                        area,
                        mouth,
                        slope,
                        volume * steps,
                        sea,
                        scratch,
                        None,
                    );
                    clock.replan_s += again.elapsed().as_secs_f64();
                    plan
                } else {
                    plan
                };
                lay(&plan, k, &mut written);
                laid.store(k + 1, Ordering::Release);
                out.push((plan.put, plan.reach, plan.apex));
            }
        });
    }
    for (d, cell) in z.iter_mut().zip(&ground) {
        *d = cell.load(Ordering::Relaxed);
    }
    (out, replanned, clock)
}

/// ★ THE FANS' CLOCK (`VD_BENCH_TIMES`; ruling B253): where [`lay_fans`]'s wall time goes — the laying thread waiting for the
/// next fan's plan (the planners behind it) and planning a stale fan again (one thread while the planners wait at their
/// lead); the rest is laying. Summed over the passes with the fans' count and the plans made again.
#[derive(Clone, Copy, Debug, Default)]
struct FanClock {
    all_s: f64,
    wait_s: f64,
    replan_s: f64,
    fans: u64,
    replanned: u64,
}

impl FanClock {
    fn add(&mut self, all_s: f64, pass: FanClock, fans: usize, replanned: u64) {
        self.all_s += all_s;
        self.wait_s += pass.wait_s;
        self.replan_s += pass.replan_s;
        self.fans += fans as u64;
        self.replanned += replanned;
    }

    fn reading(&self) -> String {
        format!(
            "the fans {:.0} s ({} fans, {} planned again): waiting for a plan {:.0} s, planning again {:.0} s",
            self.all_s, self.fans, self.replanned, self.wait_s, self.replan_s
        )
    }
}

/// Whether a fan's plan, made after `seen` fans were laid, must be planned again: a fan laid after them (`written`: each
/// node's last raising fan's order + 1) raised a node the plan read or a neighbour of one, which the fill checks.
fn fan_stale(
    read: &[u32],
    seen: usize,
    written: &[u32],
    lattice: &vd_terrain::macro_lattice::MacroLattice,
    nbrs: Option<&Vec<[u32; 8]>>,
) -> bool {
    use vd_terrain::macro_lattice::NO_NODE;
    let after = |x: u32| (x != NO_NODE) && (written[x as usize] as usize > seen);
    read.iter().any(|&x| {
        after(x)
            || nbrs
                .map_or_else(|| lattice.neighbours(x), |t| t[x as usize])
                .iter()
                .any(|&q| after(q))
    })
}

/// One season's sea (m, s) grown by the 10 m wind `u10` (m/s) over the fetch `fetch_m` under gravity `g`: the CEM's
/// fetch-limited growth (USACE 2002 eq. II-2-36, `u* = U₁₀·√C_D`, `C_D = 0.001·(1.1 + 0.035·U₁₀)` after Resio et al. 2002),
/// never past Pierson & Moskowitz 1964's fully developed sea (`H = 0.21·U₁₉.₅²/g`, `ω_p = 0.877·g/U₁₉.₅`, the 10 m wind lifted
/// to 19.5 m by the neutral log law on the same drag). Returns also the fetch at which the growth meets the fully developed
/// sea in both height and period (m): where the walk upwind ends.
fn wave_of(u10: f64, fetch_m: f64, g: f64) -> (f64, f64, f64) {
    if (u10 <= 0.0) | (g <= 0.0) {
        return (0.0, 0.0, 0.0);
    }
    let cd = 0.001 * (1.1 + 0.035 * u10);
    let ustar2 = u10 * u10 * cd;
    let u195 = u10 * (1.0 + 1.95f64.ln() * cd.sqrt() / VON_KARMAN);
    let h_pm = 0.21 * u195 * u195 / g;
    let t_pm = std::f64::consts::TAU * u195 / (0.877 * g);
    // The fetch where the CEM's height and its period each reach the fully developed ones; the later ends the growth.
    let x_h = (h_pm * g / (4.13e-2 * ustar2)).powi(2) * ustar2 / g;
    let x_t = (t_pm * g / (0.651 * ustar2.sqrt())).powi(3) * ustar2 / g;
    let x_full = x_h.max(x_t);
    let x = g * fetch_m.min(x_full) / ustar2;
    let h = 4.13e-2 * ustar2 / g * x.sqrt();
    let t = 0.651 * ustar2.sqrt() / g * x.cbrt();
    (h.min(h_pm), t.min(t_pm), x_full)
}

/// The wave-supported gravity flow's diffusivity (m²/yr) under one sea of height `h_w` (m) and period `t` (s) at the depth
/// `depth` (m): Friedrichs & Wright 2004's `Ri_c²·u_b³/(c_d·s·g)`, `u_b = π·H/(T·sinh kh)` by linear waves (`ω² = g·k·tanh kh`,
/// solved by Newton from the shallow-water root), `H` broken at McCowan's `0.78·h`; `s` the laid rock's submerged specific
/// gravity in sea water.
fn wave_d(h_w: f64, t: f64, depth: f64, g: f64) -> f64 {
    use vd_terrain::land::WATER_DENSITY_KGM3;
    if (h_w <= 0.0) | (t <= 0.0) | (depth <= 0.0) {
        return 0.0;
    }
    let omega = std::f64::consts::TAU / t;
    let mut k = omega / (g * depth).sqrt();
    for _ in 0..40 {
        let th = (k * depth).tanh();
        let f = g * k * th - omega * omega;
        let df = g * th + g * k * depth * (1.0 - th * th);
        let step = f / df;
        k -= step;
        if step.abs() <= 1.0e-12 * k {
            break;
        }
    }
    let kh = k * depth;
    if kh > 40.0 {
        return 0.0;
    }
    let height = h_w.min(WAVE_BREAKING * depth);
    let ub = std::f64::consts::PI * height / (t * kh.sinh());
    let s = (SEDIMENT_DENSITY_KGM3 - WATER_DENSITY_KGM3) / WATER_DENSITY_KGM3;
    WAVE_RI_C * WAVE_RI_C * ub.powi(3) / (WAVE_BED_DRAG * s * g) * YEAR_S
}

/// The time mean of [`wave_d`] over a block's sixteen seasons' seas.
fn wave_mean_d(seas: &[(f32, f32); 16], depth: f64, g: f64) -> f64 {
    seas.iter()
        .map(|&(h, t)| wave_d(f64::from(h), f64::from(t), depth, g))
        .sum::<f64>()
        / 16.0
}

impl Shelf {
    /// ★ THE WAVE CLIMATE (B250 item 2), read at a climate call: for every block over the connected ocean, each season's sea
    /// from the season's surface wind at the block's climate cell (the cells' law and the heated winds' departures) over
    /// the fetch walked upwind over the sea's blocks along the great circle, in the body's 3-D frame, block by block, to land
    /// or to where the growth meets the fully developed sea.
    fn wave_climate(
        &mut self,
        state: &MacroSolve,
        seasons: &vd_terrain::seasons::chain::SeasonState,
        gravity_mm_s2: u32,
        radius_m: f64,
        threads: usize,
    ) {
        use vd_core::glam::DVec3;
        use vd_terrain::Gf;
        if !self.wave_on || seasons.last_season_winds.is_empty() {
            return;
        }
        let g = f64::from(gravity_mm_s2) / 1_000.0;
        self.gravity_m_s2 = g;
        let m = self.coarse.node_count();
        let mut wet = vec![false; m];
        for (i, &c) in self.parent.iter().enumerate() {
            wet[c as usize] |= state.ocean[i];
        }
        let grid = vd_terrain::seasons::grid::ClimateGrid::new(
            Gf::from_f64(radius_m),
            vd_terrain::seasons::chain::CLIMATE_ROWS,
        );
        let winds = &seasons.last_season_winds;
        let step = self.coarse.node_m();
        let coarse = self.coarse;
        let seas: Vec<[(f32, f32); 16]> = vd_terrain::par::per_range(m, threads, |r| {
            r.map(|c| {
                let mut out = [(0.0f32, 0.0f32); 16];
                if !wet[c] {
                    return out;
                }
                let p = DVec3::from(vd_terrain::units::unit_of_direction(
                    coarse.direction(c as u32),
                ));
                let cell = grid.cell_at([Gf::from_f64(p.x), Gf::from_f64(p.y), Gf::from_f64(p.z)]);
                let pole = DVec3::Z;
                let east = pole.cross(p);
                let east = if east.length() > 1.0e-9 {
                    east.normalize()
                } else {
                    DVec3::X
                };
                let north = p.cross(east);
                for (sea, w) in out.iter_mut().zip(winds.iter()) {
                    let e = (w.cell_east[cell] + w.dep_east[cell]).to_f64();
                    let n = (w.cell_north[cell] + w.dep_north[cell]).to_f64();
                    let u10 = e.hypot(n);
                    if u10 <= 0.0 {
                        continue;
                    }
                    // Upwind: against the way the wind blows.
                    let up = -(east * e + north * n) / u10;
                    let (_, _, x_full) = wave_of(u10, 0.0, g);
                    let mut fetch = 0.0;
                    let mut k = 1u32;
                    while fetch < x_full {
                        let a = f64::from(k) * step / radius_m;
                        let q = (p * a.cos() + up * a.sin()).normalize();
                        let b = vd_bins_node_under(&coarse, q) as usize;
                        if !wet[b] {
                            break;
                        }
                        fetch = f64::from(k) * step;
                        k += 1;
                    }
                    // Half a block of open water round the block's own centre is its own fetch.
                    let (h, t, _) = wave_of(u10, fetch + 0.5 * step, g);
                    *sea = (h as f32, t as f32);
                }
                out
            })
            .collect::<Vec<_>>()
        })
        .into_iter()
        .flatten()
        .collect();
        // The readings: each block's wave base (where the mean wave diffusivity falls to the delta front's), over the
        // blocks with a sea.
        let mut base: Vec<f64> = seas
            .iter()
            .filter(|s| s.iter().any(|&(h, _)| h > 0.0))
            .map(|s| {
                let (mut lo, mut hi) = (0.01f64, 2_000.0f64);
                if wave_mean_d(s, lo, g) < SHELF_DIFFUSIVITY_M2_YR {
                    return 0.0;
                }
                for _ in 0..50 {
                    let mid = (lo * hi).sqrt();
                    if wave_mean_d(s, mid, g) >= SHELF_DIFFUSIVITY_M2_YR {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                lo
            })
            .collect();
        base.sort_by(f64::total_cmp);
        let q = |f: f64| {
            base.get(((base.len().max(1) - 1) as f64 * f) as usize)
                .copied()
                .unwrap_or(0.0)
        };
        let h_max = seas
            .iter()
            .flat_map(|s| s.iter())
            .map(|&(h, _)| f64::from(h))
            .fold(0.0, f64::max);
        eprintln!(
            "WAVES: {} sea blocks with a wave climate; the wave base (where ⟨D_w⟩ falls to D_g) 10th/50th/90th/max {:.0} / {:.0} / \
             {:.0} / {:.0} m; the highest season's sea {:.1} m",
            base.len(),
            q(0.1),
            q(0.5),
            q(0.9),
            q(1.0),
            h_max
        );
        self.readings.wave_base_p50 = q(0.5);
        self.waves = Some(seas);
    }
}

/// The coarse block under a direction (the drawn lattice's own lookup, `vd_bins::drainage_gates::node_under`).
fn vd_bins_node_under(
    lattice: &vd_terrain::macro_lattice::MacroLattice,
    dir: vd_core::glam::DVec3,
) -> u32 {
    crate::drainage_gates::node_under(lattice, dir)
}

impl ShelfReadings {
    fn print(&self, sea_now: i32, carry: f64, front: bool) {
        let km3 = |v: f64| v / 1.0e9;
        let steps = f64::from(Z_STEPS_PER_M);
        eprintln!(
            "  the shelf (D {:.0} m²/yr, {}; {}): {} passes; handed to the sea {:.3e} km³, laid {:.3e} km³ and taken back \
             {:.3e} km³ (net {:.3e}; {:.1} % of the laid within 200 m of the sea's level), carried at the end {:.3e} km³, made \
             at bare blocks and owed back {:.3e} km³; {} node-passes of new land; the covered set's rounds {:.1} a pass, {} at most, {} \
             unsettled; the gradients' steps {:.0} a round, {} at most, {} unconverged; the sea's level {:.0} m at the first \
             pass, {:.0} m at the last, {:.0} m at the end",
            SHELF_DIFFUSIVITY_M2_YR,
            if ACCOMMODATION.load(std::sync::atomic::Ordering::Relaxed) & ACCOMMODATION_SHELF_WAVES
                != 0
            {
                "the storm waves' gain"
            } else {
                "no waves"
            },
            if front {
                "the graded front"
            } else {
                "S0's ring fill"
            },
            self.passes,
            km3(self.supplied),
            km3(self.laid),
            km3(self.taken),
            km3(self.laid - self.taken),
            100.0 * self.shallow / self.laid.max(1.0),
            km3(carry / steps),
            km3(self.created),
            self.new_land,
            self.rounds as f64 / self.passes.max(1) as f64,
            self.rounds_max,
            self.unsettled,
            self.cg_steps as f64 / self.rounds.max(1) as f64,
            self.cg_max,
            self.unconverged,
            f64::from(self.sea_first.unwrap_or(0)) / steps,
            f64::from(self.sea_last) / steps,
            f64::from(sea_now) / steps
        );
        let supplied = self.supplied.max(1.0);
        eprintln!(
            "  the mouths' rock against their water (rock-to-water by volume): over 10⁻³ {:.1} %, over 10⁻² {:.1} %, over 10⁻¹ {:.1} \
             % of the rock handed the sea; at mouths with no discharge {:.1} %; moved down from mouths the coast left {:.1} %",
            100.0 * self.load_over[0] / supplied,
            100.0 * self.load_over[1] / supplied,
            100.0 * self.load_over[2] / supplied,
            100.0 * self.load_over[3] / supplied,
            100.0 * self.moved_down / supplied
        );
        if !front {
            eprintln!(
                "  the shelf's fill bounded by the sea's level (S0's ring fill): {:.3e} km³ over the sea moved on to the nearest \
                 room, {:.3e} km³ found none within reach and waited in its mouth's book",
                km3(self.spilled),
                km3(self.held)
            );
            return;
        }
        eprintln!(
            "  the sea's level as the step's obstacle (B249 item 5): {} blocks held at it over the passes ({:.1} a pass); past it \
             {:.3e} km³ laid as the rivers' delta tops by {} fans ({} at the pass's mean slope, no slope of their mouth's own); the \
             fans' graded slope by rock {:.2e} (least {:.2e}, most {:.2e}), the farthest a fan reached {:.0} km, the highest apex \
             {:.0} m over the sea; {:.3e} km³ in held blocks no river reaches waited in their books; {} fans from a mouth over the \
             sea ({:.3e} km³, the highest mouth {:.0} m over it)",
            self.held_blocks,
            self.held_blocks as f64 / self.passes.max(1) as f64,
            km3(self.to_tops),
            self.fans,
            self.fans_without_mouth,
            self.fan_slope_sum / self.fan_volume.max(1.0e-300),
            self.fan_slope_min,
            self.fan_slope_max,
            self.fan_reach_max / 1_000.0,
            self.fan_apex_max,
            km3(self.no_river),
            self.fans_over_sea,
            km3(self.fan_over_sea_volume),
            self.fan_mouth_over_sea_max
        );
    }
}

impl DepositReadings {
    fn print(&self) {
        let km3 = |v: i128| v as f64 / f64::from(Z_STEPS_PER_M) / 1.0e9;
        eprintln!(
            "  the rivers' deposit (V {:.4} m/yr): {} sweeps over {:.0} trees a sweep; iterations a tree {:.2} on average, {} at \
             most, {} trees unsettled at the bound, {} settled in a two-state cycle; dry ground cut {:.3e} km³, laid {:.3e} km³ ({:.1} % of the cut), handed to \
             the walk {:.3e} km³; the lakes' fills lightened over {} node-steps; the mouths' trace found {:.1} % of the rock to \
             the sea; closed bodies kept {:.3e} km³ over their saddles ({} body-sweeps, B250 item 1)",
            DEPOSIT_V_M_YR,
            self.sweeps,
            self.trees as f64 / self.sweeps.max(1) as f64,
            self.iterations as f64 / self.trees.max(1) as f64,
            self.max_iterations,
            self.unsettled,
            self.cycled,
            km3(self.cut),
            km3(self.laid),
            100.0 * self.laid as f64 / self.cut.max(1) as f64,
            km3(self.exits),
            self.lake_fill,
            100.0 * self.traced as f64 / self.to_sea.max(1) as f64,
            km3(self.kept_over as i128),
            self.bodies_over
        );
        if self.integrated_bodies > 0 {
            eprintln!(
                "  basin integration (B251): {} body-sweeps full of rock to their spill passed their water on, {:.3e} km³/yr \
                 summed over the sweeps",
                self.integrated_bodies,
                self.integrated_water as f64 / 1.0e12
            );
        }
    }
}

fn rained(mut c: vd_terrain::climate::Climate) -> vd_terrain::climate::Climate {
    use vd_terrain::climate::{BELT_RISING_SHARE, BELT_SINKING_SHARE, aridity_q8, runoff_mm_yr};
    if !RAIN_RENORMALISED.load(std::sync::atomic::Ordering::Relaxed) {
        return c;
    }
    let mean = BELT_SINKING_SHARE + (BELT_RISING_SHARE - BELT_SINKING_SHARE) * 8.0 / 15.0;
    for i in 0..c.rain_mm_yr.len() {
        let rain = (f64::from(c.rain_mm_yr[i]) / mean).round() as u32;
        c.rain_mm_yr[i] = rain;
        let pet = Gf::from_i64(i64::from(c.pet_mm_yr[i]));
        c.runoff_mm_yr[i] = runoff_mm_yr(Gf::from_i64(i64::from(rain)), pet)
            .to_f64()
            .round()
            .max(0.0) as u32;
        let t_k = Gf::from_f64(f64::from(c.temperature_dk[i]) / 10.0);
        c.aridity_q8[i] = aridity_q8(t_k, rain);
    }
    c
}

/// The seasons' chain on `threads`, warm from this solve's `state`.
fn seasons_on(
    body: &BodyDefinition,
    lattice: &vd_terrain::macro_lattice::MacroLattice,
    words: &vd_terrain::solve::SolveWords,
    z: &[i32],
    sea: Option<vd_terrain::climate::SeaView<'_>>,
    threads: usize,
    state: &mut vd_terrain::seasons::chain::SeasonState,
) -> vd_terrain::climate::Climate {
    let clock = std::time::Instant::now();
    let c =
        vd_terrain::seasons::chain::seasonal_climate(body, lattice, words, z, sea, threads, state);
    if std::env::var_os("VD_BENCH_TIMES").is_some() {
        // The land's rain (the nodes off the connected ocean): its median and its share under 250 mm.
        let mut land: Vec<u32> = (0..c.rain_mm_yr.len())
            .filter(|&i| !sea.is_some_and(|s| s.ocean[i]))
            .map(|i| c.rain_mm_yr[i])
            .collect();
        land.sort_unstable();
        let median = land.get(land.len() / 2).copied().unwrap_or(0);
        let dry = land.iter().filter(|&&r| r < 250).count() as f64 / land.len().max(1) as f64;
        eprintln!(
            "SEASONS: a call in {:.1} s (the balance {} years, the mountains' worst rounds {}, the largest loop solved {}, left {}; the drag's rounds {} met {}; the spin-up {:?}); the land's rain median {median} mm, under 250 mm {:.1} %",
            clock.elapsed().as_secs_f64(),
            state.last_years,
            state.last_rounds,
            state.last_loop,
            state.last_left,
            state.last_drag,
            state.last_drag_met,
            state.last_spin,
            100.0 * dry
        );
    }
    c
}

/// ★ THE COPY'S ONE CLIMATE (the game's `vd_terrain::solve` climate source, ruling B101): with [`Laws::seasons`] in, a
/// body with air that is not locked to its star reads the seasons' chain, warm from call to call within this solve
/// (never shared between two solves); elsewhere — and with the law out, generator 26's climate — the temperature law of
/// `vd_terrain::climate`, then [`rained`].
struct CopyClimate {
    seasons: Option<vd_terrain::seasons::chain::SeasonState>,
}

impl CopyClimate {
    fn of(
        lattice: &vd_terrain::macro_lattice::MacroLattice,
        words: &vd_terrain::solve::SolveWords,
        laws: &Laws,
        cores: vd_terrain::par::Cores,
    ) -> CopyClimate {
        let air = words.p_surf_pa.is_some_and(|p| p > 0);
        let locked = words.flags & vd_terrain::solve::WORD_FLAG_TIDALLY_LOCKED != 0;
        CopyClimate {
            seasons: (laws.seasons && air && !locked)
                .then(|| vd_terrain::seasons::chain::SeasonState::new(lattice, cores.threads())),
        }
    }

    /// The passes between two climates: [`Laws::rain_every`] for the chain, every pass for the temperature law.
    fn every(&self, laws: &Laws) -> u32 {
        if self.seasons.is_some() {
            laws.rain_every
        } else {
            1
        }
    }

    /// The climate over `z` as it stands.
    fn at(
        &mut self,
        body: &BodyDefinition,
        lattice: &vd_terrain::macro_lattice::MacroLattice,
        words: &vd_terrain::solve::SolveWords,
        z: &[i32],
        sea: Option<vd_terrain::climate::SeaView<'_>>,
        cores: vd_terrain::par::Cores,
    ) -> vd_terrain::climate::Climate {
        match self.seasons.as_mut() {
            Some(state) => seasons_on(body, lattice, words, z, sea, cores.threads(), state),
            None => rained(vd_terrain::climate::climate_on(
                body, lattice, words, z, sea, cores,
            )),
        }
    }
}
use vd_terrain::Gf;
use vd_terrain::artifact::Artifact;
use vd_terrain::belts::{BELT_NONE, BeltReport, Belts};
use vd_terrain::solve::{
    AGE_GATE_MIN_NODES, FullReport, GLACIAL_EPOCH_YR, LAKE_SEA_SOLVES, MacroSolve, Schedule,
    SolveWords, SweepReport, Z_STEPS_PER_M, active_share, belt_land, coast_band, erosion_starts,
    pass_uplift, raise_times, settle_lakes_sea, tan_repose_q16,
};

/// ★ THE CRITICAL TAPER's calibration body, TAIWAN (Davis, Suppe & Dahlen 1983, JGR 88): the wedge's internal friction
/// `μ`, its basal friction `μ_b`, the pore-pressure ratio `λ = λ_b`, and the basal dip `β` (rad).
pub const TAPER_MU: f64 = 1.03;
pub const TAPER_MU_B: f64 = 0.85;
pub const TAPER_LAMBDA: f64 = 0.7;
pub const TAPER_BETA_RAD: f64 = 6.0 * std::f64::consts::PI / 180.0;
/// ★ THE BACK (RETRO) FLANK's slope, rad: Taiwan's measured retro flank, 6° (Roe et al. 2008, p. 823).
pub const RETRO_TAPER_RAD: f64 = 6.0 * std::f64::consts::PI / 180.0;

/// ★ THE CRITICAL TAPER's front slope from its frictions, rad (Davis, Suppe & Dahlen 1983; in the form of Mouthereau et
/// al. 2006, Eq. 1): `α + β = [β + μ_b(1 − λ_b)] / [1 + (1 − λ)·2 sin φ/(1 − sin φ)]`, `φ = atan μ`. The game states its
/// value at Taiwan's numbers as a tangent ([`vd_terrain::belts::PRO_TAPER_TAN`]), because its fence offers no tangent;
/// the test `the_critical_taper_at_taiwan` checks that constant against this formula.
#[must_use]
pub fn critical_taper_rad(mu: f64, mu_b: f64, lambda: f64, beta: f64) -> f64 {
    let sin_phi = mu.atan().sin();
    (beta + mu_b * (1.0 - lambda)) / (1.0 + (1.0 - lambda) * 2.0 * sin_phi / (1.0 - sin_phi)) - beta
}

/// ★ THE LAWS THE COPY MAY TAKE OUT, one at a time (rulings B38, B52–B53). The default is the game's own: every law in.
/// A law taken out falls back to the form the game had before it — never to a knob. ★ A RUN WITH A LAW OUT IS A
/// MEASUREMENT OF THAT LAW'S OWN EFFECT, NEVER A CANDIDATE (ruling B38 item 4): the forms it falls back to were retired
/// for cause (the room's belts are a cap, ruling B37 item 4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Laws {
    /// ★ THE BELTS AS CRITICAL WEDGES (rulings B49–B51: the wedge, the crust's partition, the collision's slowing, one
    /// level a pair). Out: no wedge rises, and every node keeps the land's own uplift — the belts by the room
    /// (`land.rs`), evenly over the age. The plates' turnover stays the law's, so the landscape's time still reads it.
    pub wedge: bool,
    /// ★ THE LANDSCAPE'S TIME (rulings B45–B46). Out: every plate is as old as the system, so every node erodes for the
    /// whole age and no crater is erased by a raise.
    pub landscape_time: bool,
    /// ★ THE CRATERS AT THEIR OWN AGE (ruling B37). Out: every crater of the record is stamped before the first pass.
    pub craters_at_own_age: bool,
    /// ★ THE WATER'S OWN PATHS (ruling B51 item 2). Out: the sweep reads the routing's own receivers, its discharge is
    /// the rain summed down the routing's tree, and the deposit fills the routing's own hollows.
    pub water_paths: bool,
    /// ★ A CANDIDATE UNDER MEASUREMENT, NOT A RULED LAW (the convergence gate's cause, 2026-10-05; off by default, so the
    /// control stays the game's): a full lake passes the rain of its catchment in the SHARE of its water that leaves it
    /// — the budget's own water passed over its spill over the water it held and passed — where the game passes all of
    /// it (B51 item 2 as built: the sinks cleared). A closed lake passes nothing either way, so at the threshold the
    /// row below a hollow moves smoothly from nothing instead of jumping to the whole catchment's rain.
    pub pass_share: bool,
    /// ★ A CANDIDATE UNDER MEASUREMENT, NOT A RULED LAW (ruling B54: the cure first; off by default): the water's own
    /// tree wherever a hollow stands — its lakes, its closed bodies, its spills — and the ROUTING's own receivers (its
    /// D8 and phase 1's two-field flats) on the land outside every hollow, where the game's tree reads the ground's
    /// descent with the budget's own flat potential. Measures whether the young plateaus' capture speed is the flats'
    /// rule.
    pub routing_flats: bool,
    /// ★ THE CLIMATE'S SPACING — A RESOLUTION, NOT A LAW (ruling B68 measured with it; the bench's `^C`): the climate
    /// and the running sea re-solved every this many passes. The game re-solves both every pass (ruling B69 item 1),
    /// so the default is one; a larger spacing measures the error the game's twenty passes carried until generator 26.
    pub climate_every: u32,
    /// ★ THE CLIMATE'S OWN SPACING — A RESOLUTION, NOT A LAW (ruling B101; the bench's `+seasonsN`): the seasons' chain
    /// re-solved every this many passes, the running sea still every pass (ruling B68 found the sea's stale spacing, not
    /// the climate's, made the jump near the present). The game's [`vd_terrain::solve::SEASONS_EVERY`] by default; the
    /// temperature law is re-solved every pass whatever it states.
    pub rain_every: u32,
    /// ★ THE SEASONS' CLIMATE (rulings B99–B102, generator 27): a body with air that is not locked to its star reads the
    /// seasons' chain every [`Laws::rain_every`] passes, as the game does. Out: generator 26's climate, every pass.
    pub seasons: bool,
    /// ★ THE INITIAL LAND (rulings B58 item 2, B59–B61; [`crate::land_copy`]): the game's own by default (generator
    /// 26), or the bench land copy with a law taken out or a diagnostic in.
    pub land: crate::land_copy::LandLaws,
}

impl Default for Laws {
    fn default() -> Laws {
        Laws {
            wedge: true,
            landscape_time: true,
            craters_at_own_age: true,
            water_paths: true,
            pass_share: false,
            routing_flats: false,
            climate_every: 1,
            rain_every: vd_terrain::solve::SEASONS_EVERY as u32,
            seasons: true,
            land: crate::land_copy::LandLaws::default(),
        }
    }
}

/// The receivers' order, leaves first (each node before its receiver), for a tree the copy re-wires; a node on a
/// ring of receivers is left out.
fn leaves_first(receiver: &[u32]) -> Vec<u32> {
    use vd_terrain::macro_lattice::NO_NODE;
    let n = receiver.len();
    let mut donors = vec![0u32; n];
    for &r in receiver {
        if r != NO_NODE {
            donors[r as usize] += 1;
        }
    }
    let mut order: Vec<u32> = (0..n as u32).filter(|&i| donors[i as usize] == 0).collect();
    let mut k = 0;
    while k < order.len() {
        let r = receiver[order[k] as usize];
        if r != NO_NODE {
            donors[r as usize] -= 1;
            if donors[r as usize] == 0 {
                order.push(r);
            }
        }
        k += 1;
    }
    order
}

/// ★ THE CANDIDATE [`Laws::routing_flats`]: the routing's own receivers and chords on the land outside every hollow
/// (the budget's home the ocean's or none), the order rebuilt, and the discharge the rain on each node's area summed
/// down the tree with no sink, in the game's own units (mm·m²/yr). ★ NO RING: two rules can point at each other (open
/// land the routing leads into a hollow whose water leads back out; two flat rules on one flat), so a node the order
/// leaves out takes the water's own receiver back, until no node is left out. Returns the nodes so repaired.
fn routing_on_open_land(
    state: &mut MacroSolve,
    lakes: &vd_terrain::lakes::Lakes,
    routed: &[u32],
    routed_chord: &[u32],
) -> usize {
    use vd_terrain::lakes::{NO_DEP, OCEAN};
    let water: Vec<u32> = state.receiver.clone();
    let water_chord: Vec<u32> = state.chord.clone();
    // Open land: the budget's home is the ocean's or none, and the node is no sea. An edge from open land INTO a hollow
    // stays the water's own, so the routing can never lead open land into a hollow whose water leads back out to it:
    // the two rules then differ only where they walk the same ground — on the flats.
    let open = |v: u32| {
        let i = v as usize;
        ((lakes.home[i] == NO_DEP) | (lakes.home[i] == OCEAN)) & !state.ocean[i]
    };
    for i in 0..state.z.len() {
        let r = routed[i];
        if open(i as u32) && (r != vd_terrain::macro_lattice::NO_NODE) && open(r) {
            state.receiver[i] = r;
            state.chord[i] = routed_chord[i];
        }
    }
    let mut repaired = 0usize;
    loop {
        state.order = leaves_first(&state.receiver);
        if state.order.len() == state.z.len() {
            break;
        }
        let mut seen = vec![false; state.z.len()];
        for &v in &state.order {
            seen[v as usize] = true;
        }
        let mut moved = 0usize;
        for (i, &kept) in seen.iter().enumerate() {
            if !kept && (state.receiver[i] != water[i]) {
                state.receiver[i] = water[i];
                state.chord[i] = water_chord[i];
                moved += 1;
            }
        }
        repaired += moved;
        if moved == 0 {
            break;
        }
    }
    let mut q: Vec<u128> = state
        .rain
        .iter()
        .zip(&state.area)
        .map(|(&r, &a)| u128::from(r) * u128::from(a))
        .collect();
    for k in 0..state.order.len() {
        let i = state.order[k] as usize;
        let r = state.receiver[i];
        if r != vd_terrain::macro_lattice::NO_NODE {
            q[r as usize] += q[i];
        }
    }
    for (d, &v) in state.discharge.iter_mut().zip(&q) {
        *d = u64::try_from(v).unwrap_or(u64::MAX);
    }
    repaired
}

/// ★ THE CANDIDATE [`Laws::pass_share`]: the discharge rebuilt over the water's own tree the game's
/// `follow_the_budget` left (its receivers and order), each node's rain on its area summed down it, and at every full
/// lake's spill node only the share of the water that leaves (Σ passed over Σ held and passed of the full bodies that
/// spill there, the budget's own counts). Units as the game's row: mm·m²/yr.
fn pass_share_discharge(state: &mut MacroSolve, lakes: &vd_terrain::lakes::Lakes) {
    use std::collections::BTreeMap;
    let mut share: BTreeMap<u32, (u128, u128)> = BTreeMap::new();
    for (d, dep) in lakes.deps.iter().enumerate().skip(1) {
        if (lakes.body_of[d] == d as u32)
            & dep.full
            & (dep.spill_node != vd_terrain::macro_lattice::NO_NODE)
        {
            let e = share.entry(dep.spill_node).or_default();
            e.0 += dep.passed;
            e.1 += dep.held + dep.passed;
        }
    }
    let mut q: Vec<u128> = state
        .rain
        .iter()
        .zip(&state.area)
        .map(|(&r, &a)| u128::from(r) * u128::from(a))
        .collect();
    for k in 0..state.order.len() {
        let i = state.order[k] as usize;
        if let Some(&(passed, inflow)) = share.get(&(i as u32)) {
            // No inflow passes nothing on: the node keeps its own discharge.
            q[i] = (q[i] * passed).checked_div(inflow).unwrap_or(q[i]);
        }
        let r = state.receiver[i];
        if r != vd_terrain::macro_lattice::NO_NODE {
            q[r as usize] += q[i];
        }
    }
    for (d, &v) in state.discharge.iter_mut().zip(&q) {
        *d = u64::try_from(v).unwrap_or(u64::MAX);
    }
}

/// ★ ONE PASS OF THE LEDGER (ruling B41 item 1, the gate's cause): what each process did to the land and the sea floor,
/// and the land as the pass leaves it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PassLedger {
    /// The pass's start and end, years from the solve's start.
    pub t0_yr: u64,
    pub t1_yr: u64,
    /// Each process's change of volume, `[land, sea floor]`, m³ (the side by the sea's level before the pass).
    pub craters_m3: [f64; 2],
    pub talus_m3: [f64; 2],
    pub ice_m3: [f64; 2],
    pub uplift_m3: [f64; 2],
    /// The sweeps' net change: the cut less the deposit's fill (a negative volume where the land wears down).
    pub sweep_m3: [f64; 2],
    pub rebound_m3: [f64; 2],
    pub peak_m3: [f64; 2],
    /// The stepped ice's steps in the pass.
    pub ice_steps: u32,
    /// After the pass: the sea's level (sixteenths), the land's mean height over it (m, by area), the land's share over
    /// 1 000 m (by area), and the land's share of the globe.
    pub sea_z: i32,
    pub land_mean_m: f64,
    pub land_over_1km: f64,
    pub land_share: f64,
    /// ★ THE ROCK'S WAY over the pass's sweeps (the gate's cause, ruling B39), m³: the cut; the rises the deposit laid
    /// OUTSIDE the closed hollows (a spilling lake's room) and INSIDE them (a lake's room and the level fill), both read
    /// on the ground; and the game's own readings of the rest ([`vd_terrain::solve::SweepReport::rock_to_sea`]) — the
    /// rock that reached the SEA, the rock a full hollow passed OVER its spill, the rock DROPPED (an inland end no body
    /// holds, a ring of receivers, a body with no way: none is expected), and the level fill's REMAINDER.
    pub rock_cut_m3: f64,
    pub rock_laid_open_m3: f64,
    pub rock_laid_closed_m3: f64,
    pub rock_over_spill_m3: f64,
    pub rock_sea_m3: f64,
    pub rock_dropped_m3: f64,
    pub rock_remainder_m3: f64,
    /// The instrument's own check, sixteenths·m²: the cut less the rises, the sea, the dropped rock and the remainder —
    /// zero, or rock went somewhere the deposit does not say.
    pub rock_check: i128,
    /// ★ THE CLOSED HOLLOWS at the pass's routing: their count, their area (m²), and the area that changed sides since
    /// the routing before — opened (closed then, open now) and closed (open then, closed now).
    pub closed_bodies: u32,
    pub closed_m2: f64,
    pub opened_m2: f64,
    pub newly_closed_m2: f64,
    /// ★ THE LAND'S TEXTURE (the convergence gate's cause): at a pass that crosses a whole [`TEXTURE_EVERY_YR`], the
    /// median of Hammond's local relief over the land (m) and the plains' share of the land (half or more of the window
    /// gentle, under 90 m of relief; `stands::relief_readings`); `-1` at the other passes.
    pub relief_p50_m: f64,
    pub plains_pct: f64,
}

/// The ledger reads the land's texture once every this many years ([`PassLedger::relief_p50_m`]).
pub const TEXTURE_EVERY_YR: u64 = 250_000_000;

/// The land's texture now: the median local relief (m) and the plains' share of the land (%), by the stands' own rule.
fn texture(state: &MacroSolve) -> (f64, f64) {
    let z_m: Vec<i32> = state.z.iter().map(|&z| z / Z_STEPS_PER_M).collect();
    let land: Vec<bool> = state.z.iter().map(|&z| z > state.sea_z).collect();
    let readings = crate::stands::relief_readings(&state.lattice, &z_m, &land);
    let mut spans: Vec<i32> = readings.iter().flatten().map(|r| r.span_m).collect();
    let plains = readings
        .iter()
        .flatten()
        .filter(|r| {
            (u32::from(r.gentle) * 2 >= u32::from(r.window))
                & (r.span_m < crate::stands::LOW_RELIEF_M)
        })
        .count();
    let count = spans.len().max(1);
    spans.sort_unstable();
    let p50 = spans.get(spans.len() / 2).copied().unwrap_or(0);
    (f64::from(p50), 100.0 * plains as f64 / count as f64)
}

/// ★ THE ROCK'S WAY of one sweep (see [`PassLedger::rock_cut_m3`]), read after the game's own sweep from its own state
/// and report: the sweep's cut per node (`cut_now`), the rises since the ground before it (`z_pre`) inside and outside
/// the closed hollows, and the deposit's own readings. Returns `[cut, laid open, laid closed]` in m³ and the check.
fn rock_way(
    state: &MacroSolve,
    z_pre: &[i32],
    slot: Option<&[u32]>,
    r: &SweepReport,
) -> ([f64; 3], i128) {
    let (mut cut, mut laid_open, mut laid_closed) = (0u128, 0u128, 0u128);
    for i in 0..state.z.len() {
        let area = u128::from(state.area[i].max(1));
        cut += u128::from(state.cut_now[i]) * area;
        let rise = i64::from(state.z[i]) - i64::from(z_pre[i]) + i64::from(state.cut_now[i]);
        let laid = u128::from(rise.max(0) as u64) * area;
        if slot.is_some_and(|s| s[i] != u32::MAX) {
            laid_closed += laid;
        } else {
            laid_open += laid;
        }
    }
    let m3 = |x: u128| x as f64 / f64::from(Z_STEPS_PER_M);
    let check = cut as i128
        - (laid_open + laid_closed + r.rock_to_sea + r.rock_dropped + r.rock_remainder) as i128;
    ([m3(cut), m3(laid_open), m3(laid_closed)], check)
}

/// What the copy solved: the state, the facies and the game's own report, and the bench's readings beside them.
#[derive(Clone, Debug)]
pub struct Solved {
    pub state: MacroSolve,
    pub facies: Vec<u8>,
    /// The climate the artifact ships: the solve's own last reading over its final ground (ruling B101).
    pub climate: vd_terrain::climate::Climate,
    pub report: FullReport,
    /// The belts the wedges raised, where the law is in (`None` where [`Laws::wedge`] took it out).
    pub belts: Option<Belts>,
    /// The craters the solve stamped — never one a raise erased.
    pub craters: Vec<vd_terrain::craters::Crater>,
    /// The peak law's collapses over the passes and their rounds, and the largest excess over its cap left after any
    /// pass, sixteenths (zero: it settled every time).
    pub collapsed: usize,
    pub peak_left: i32,
    /// The pass ledger, one entry a pass, where the caller asked for it (empty otherwise).
    pub ledger: Vec<PassLedger>,
    /// The ledger by plate (rows by plate, columns by process, m³ summed over the solve), where the ledger is on.
    pub by_plate: Vec<[f64; 7]>,
    /// The ledger by plate and pass ([`PlatePass`]), where the ledger is on.
    pub plate_passes: Vec<PlatePass>,
    /// The landscape's time: each plate's raise time, years before the present, and each node's plate.
    pub raise_yr: Vec<u64>,
    pub plate_of: Vec<u8>,
    /// Every node that stands on a wedge's plateau at the end (empty where the wedge is out).
    pub widened: Vec<bool>,
    /// The candidate [`Laws::routing_flats`]'s ring repairs summed over the passes (zero where it is off).
    pub flats_repaired: u64,
    /// ★ THE COVER'S BASES ([`COVER_BASES_M`], ruling B222): for each inherited cover (metres), the base per node in
    /// sixteenths from the ladder radius, and the re-basings summed over the solve. Empty where none was asked.
    pub bases: Vec<(i32, Vec<i32>, u64)>,
    /// Beside the bases (empty where none was asked): the first ground and the rock's own rise over the solve (sixteenths),
    /// and the land's nearest plate boundary — its distance (whole metres) and its kind's discriminant.
    pub first_ground: Vec<i32>,
    pub rock_risen: Vec<i32>,
    pub rock_uplifted: Vec<i32>,
    pub boundary_m: Vec<u32>,
    pub boundary_kind: Vec<u8>,
    /// ★ THE ACCOMMODATION LAWS' MOVE ([`ACCOMMODATION`], ruling B223), empty where none is on: what each node sank over the
    /// solve by them all (sixteenths, negative where it sank) and law 1's stretch `β` (empty unless the sag or the margin is on).
    pub sag: Vec<i32>,
    pub sag_beta: Vec<f32>,
    /// ★ THE STRATIGRAPHIC COLUMN ([`COLUMN`], ruling B232, S0) where the bench asked for it, with the land's crust share
    /// (`0..=255`, 0 oceanic) and the belts' kinds beside it (empty where it was not asked).
    pub column: Option<Column>,
    pub crust: Vec<u8>,
    pub belt_kind: Vec<u8>,
}

/// ★ THE LEDGER BY PLATE AND PASS (ruling B66 item 1: which process, where, WHEN): one row a plate a pass — each
/// process's volume change on that plate in that pass (m³, the columns of [`Solved::by_plate`]), and the plate's land
/// after the pass (land: no connected sea over it): its area (m²) and mean height over the sea (m); the same of its CALM
/// land — over the sea's level, and never moved by a margin, a ridge, a rift or a belt (the old plains' standing part:
/// the end's causes also take out the craters' reach and the closed basins' walls); and the area of its land at or under
/// the sea's level (the dry closed basins).
#[derive(Clone, Copy, Debug, Default)]
pub struct PlatePass {
    pub t1_yr: u64,
    pub plate: u8,
    pub process_m3: [f64; 7],
    pub land_m2: f64,
    pub land_mean_m: f64,
    pub calm_m2: f64,
    pub calm_mean_m: f64,
    pub under_m2: f64,
}

/// Each plate's land after a pass (see [`PlatePass`]): `[land m², land height·m², calm m², calm height·m², under m²]`.
fn plate_land(state: &MacroSolve, plate: &[u8], calm: &[bool], plates: usize) -> Vec<[f64; 5]> {
    let mut rows = vec![[0.0f64; 5]; plates];
    let sea_m = f64::from(state.sea_z) / f64::from(Z_STEPS_PER_M);
    for k in 0..state.z.len() {
        if state.ocean[k] {
            continue;
        }
        let a = state.area[k] as f64;
        let over = f64::from(state.z[k]) / f64::from(Z_STEPS_PER_M) - sea_m;
        let row = &mut rows[usize::from(plate[k])];
        row[0] += a;
        row[1] += over * a;
        if state.z[k] > state.sea_z {
            if calm[k] {
                row[2] += a;
                row[3] += over * a;
            }
        } else {
            row[4] += a;
        }
    }
    rows
}

/// ★ THE LEDGER BY PLATE (ruling B61 item 2: which process carries a plate's difference between two axes): each node's
/// volume change from `before` to `after`, m³, added to its plate's row in the column `proc` (0 craters, 1 talus, 2 ice,
/// 3 uplift, 4 sweep, 5 rebound, 6 peak).
fn plate_change(
    table: &mut [[f64; 7]],
    proc: usize,
    before: &[i32],
    after: &[i32],
    area: &[u64],
    plate: &[u8],
) {
    for k in 0..after.len() {
        let d = after[k] - before[k];
        if d != 0 {
            table[usize::from(plate[k])][proc] +=
                f64::from(d) * area[k] as f64 / f64::from(Z_STEPS_PER_M);
        }
    }
}

/// The volume each side of the sea's level gained from `before` to `after`, `[land, sea floor]`, m³ (sixteenths × m²
/// over sixteen).
fn volume_change(before: &[i32], after: &[i32], area: &[u64], sea_z: i32) -> [f64; 2] {
    let mut v = [0.0f64; 2];
    for ((&b, &a), &m2) in before.iter().zip(after).zip(area) {
        let side = usize::from(b <= sea_z);
        v[side] += f64::from(a - b) * m2 as f64 / f64::from(Z_STEPS_PER_M);
    }
    v
}

/// The land after a pass: its mean height over the sea (m, by area), its share over 1 000 m, and its share of the globe.
fn land_reading(state: &MacroSolve) -> (f64, f64, f64) {
    let (mut land, mut over_km, mut height, mut all) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (&z, &m2) in state.z.iter().zip(&state.area) {
        let a = m2 as f64;
        all += a;
        if z > state.sea_z {
            let over = f64::from(z) / f64::from(Z_STEPS_PER_M)
                - f64::from(state.sea_z) / f64::from(Z_STEPS_PER_M);
            land += a;
            height += over * a;
            if over > 1_000.0 {
                over_km += a;
            }
        }
    }
    let per = |x: f64, of: f64| if of > 0.0 { x / of } else { 0.0 };
    (per(height, land), per(over_km, land), per(land, all))
}

/// One routing of a pass: the game's own (`route_for_pass`, ruling B73 item 1) — the ocean's label alone where the
/// budget's tree routes the rest (a body with water and the water's own paths in) — and the full routing where a law
/// taken out (`water_paths`) or a candidate (`routing_flats`) reads the routing's own receivers.
fn route_copy(
    state: &mut MacroSolve,
    has_water: bool,
    laws: &Laws,
) -> vd_terrain::solve::RouteReport {
    if has_water & laws.water_paths & !laws.routing_flats {
        return state.label_for_budget();
    }
    let report = state.route();
    state.accumulate();
    report
}

/// ★ THE COPY of `vd_terrain::solve::solve_full` (phase 2), line for line, with each law's hook marked `LAW`. Every other
/// line is the solve's own; the control proves it.
#[must_use]
pub fn solve_copy(
    body: &BodyDefinition,
    words: &SolveWords,
    schedule: Schedule,
    laws: &Laws,
    ledger_on: bool,
) -> Option<Solved> {
    solve_copy_watched(body, words, schedule, laws, ledger_on, None)
}

/// A bench's look at the copy's state inside every pass: the pass's index, its end in years from the solve's start, the
/// stage just done (`craters`, `talus`, `ice`, `uplift`, `sweep`, `rebound`, `peak` — the last the pass's end; its
/// receivers are the ones the pass's sweeps read), and the state. It reads; it never writes.
pub type Watch<'a> = &'a mut dyn FnMut(usize, u64, &str, &MacroSolve);

/// [`solve_copy`] with a bench's [`Watch`] called at the end of every pass (ruling B58: where a grid mark forms in the
/// solve's history). The watch only reads, so the solve is the copy's own whether a watch is given or not.
#[must_use]
pub fn solve_copy_watched(
    body: &BodyDefinition,
    words: &SolveWords,
    schedule: Schedule,
    laws: &Laws,
    ledger_on: bool,
    watch: Option<Watch<'_>>,
) -> Option<Solved> {
    // ★ THE COPY'S CORES (ruling B64): `VD_BENCH_CORES` threads for the game's own steps the copy calls (a bench
    // setting; the same bytes on any number), one when unset.
    let cores = vd_terrain::par::Cores(
        std::env::var("VD_BENCH_CORES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1),
    );
    solve_copy_inner(body, words, schedule, laws, ledger_on, watch, cores)
}

/// [`solve_copy`] on `cores` threads (the same bytes on any number, ruling B64): for a test that solves the copy as the
/// shared test solves do, on all the host's cores (ruling B74 item 2).
#[must_use]
pub fn solve_copy_on(
    body: &BodyDefinition,
    words: &SolveWords,
    schedule: Schedule,
    laws: &Laws,
    ledger_on: bool,
    cores: vd_terrain::par::Cores,
) -> Option<Solved> {
    solve_copy_inner(body, words, schedule, laws, ledger_on, None, cores)
}

#[allow(clippy::too_many_lines)]
fn solve_copy_inner(
    body: &BodyDefinition,
    words: &SolveWords,
    schedule: Schedule,
    laws: &Laws,
    ledger_on: bool,
    mut watch: Option<Watch<'_>>,
    cores: vd_terrain::par::Cores,
) -> Option<Solved> {
    let lattice = body.macro_lattice()?;
    // LAND (B58 item 2, B59–B61): the game's own initial land, or the bench land copy with a law out.
    let mut land = if laws.land == crate::land_copy::LandLaws::default() {
        vd_terrain::land::initial_land_on(body, &lattice, &words.land(), cores)
    } else {
        crate::land_copy::initial_land_copy(body, &lattice, &words.land(), laws.land)
    };
    // ★ B224 Q8 (a): the land balanced after its sag, the sag read again on the land it gives, twice.
    if ACCOMMODATION.load(std::sync::atomic::Ordering::Relaxed)
        & (ACCOMMODATION_SAG | ACCOMMODATION_FREEBOARD_AFTER_SAG)
        == (ACCOMMODATION_SAG | ACCOMMODATION_FREEBOARD_AFTER_SAG)
    {
        let copy = crate::land_copy::initial_land_copy(body, &lattice, &words.land(), laws.land);
        eprintln!(
            "  the freeboard after the sag: the land copy is the land the solve read: {} (factor {:.4} against {:.4})",
            copy.z == land.z,
            copy.freeboard_factor.to_f64(),
            land.freeboard_factor.to_f64()
        );
        for round in 0..2 {
            let belts = vd_terrain::belts::belts(body, &lattice, words, &land, schedule.age_yr);
            let raise_yr = raise_times(&land.plates, schedule.age_yr, belts.report.t_m_yr > 0);
            if let Some(sag) = Sag::of(body, &lattice, &land, &raise_yr, schedule.age_yr) {
                let present = sag.at(schedule.age_yr);
                if let Ok(mut s) = PRESENT_SAG_M.lock() {
                    *s = present;
                }
            }
            land = crate::land_copy::initial_land_copy(body, &lattice, &words.land(), laws.land);
            eprintln!(
                "  the freeboard after the sag, round {}: the factor {:.4}",
                round + 1,
                land.freeboard_factor.to_f64()
            );
        }
        if let Ok(mut s) = PRESENT_SAG_M.lock() {
            s.clear();
        }
    }
    let n = lattice.node_count();
    let has_water = words.water_km3 > 0;
    let mut report = FullReport::default();
    // LAND (B59 item 2, B61 item 1): the game's belts' law, or the belts' copy with the share or the Andean coast out
    // (the coast goes with the margins).
    let mut belts = if laws.land == crate::land_copy::LandLaws::default() {
        vd_terrain::belts::belts(body, &lattice, words, &land, schedule.age_yr)
    } else {
        crate::belts_copy::belts_copy(
            body,
            &lattice,
            words,
            &land,
            schedule.age_yr,
            laws.land.share,
            laws.land.margins,
        )
    };
    // LAW (B49–B51): out, no wedge rises; the plates' turnover stays the law's.
    if !laws.wedge {
        belts = Belts {
            total: vec![0; n],
            start_yr: vec![schedule.age_yr; n],
            kind: vec![BELT_NONE; n],
            plateau: vec![false; n],
            wedge: Vec::new(),
            report: BeltReport {
                t_m_yr: belts.report.t_m_yr,
                ..BeltReport::default()
            },
        };
    }
    let even_total = belt_land(&belts, &mut land);
    // LAW (B45–B46): out, every plate as old as the system.
    let raise_yr = if laws.landscape_time {
        raise_times(&land.plates, schedule.age_yr, belts.report.t_m_yr > 0)
    } else {
        vec![schedule.age_yr; land.plates.len()]
    };
    let erosion_start = erosion_starts(&belts, &raise_yr, &land.plate, schedule.age_yr);
    let mut state = MacroSolve::from_land(body, &land)?;
    state.cores = cores;
    let gravity = body.facts().gravity_mm_s2;
    let mut source = CopyClimate::of(&lattice, words, laws, cores);
    let rain_every = source.every(laws);
    let pre_climate = source.at(body, &lattice, words, &land.z, land.sea_view(), cores);
    let surface = vd_terrain::craters::Surface {
        crust: &land.crust,
        boundary_m: &land.boundary_m,
        plate: &land.plate,
        plates: &land.plates,
        province: &land.province,
        rain_mm_yr: &pre_climate.rain_mm_yr,
    };
    let craters = vd_terrain::craters::crater_population(body, &lattice, words, &surface);
    drop(pre_climate);
    // LAW (B37): out, every crater of the record stamped before the first pass.
    if !laws.craters_at_own_age {
        vd_terrain::craters::apply_craters(&mut state.z, &lattice, &craters, gravity);
        report.crater_record.extend_from_slice(&craters);
    }
    state.z_flood.clone_from(&state.z);
    // ★ THE COVER'S BASES (B222): from the first ground, after any crater stamped before the first pass.
    let mut cover = CoverBases::start(&state.z);
    // ★ THE STRATIGRAPHIC COLUMN (B232, S0): from the same first ground, zero inherited cover.
    let mut column = Column::start(&state.z);
    let mut spikes = Spikes::of(&state.z);
    // ★ THE ACCOMMODATION LAWS UNDER MEASUREMENT (B223): none unless the bench asks.
    let mut sag = Sag::of(body, &lattice, &land, &raise_yr, schedule.age_yr);
    let mut foredeep = Foredeep::of(body, &lattice, &land, &belts, words);
    let depositing =
        ACCOMMODATION.load(std::sync::atomic::Ordering::Relaxed) & ACCOMMODATION_DEPOSIT != 0;
    let mut deposit_carry: Vec<i128> = if depositing {
        vec![0; lattice.node_count()]
    } else {
        Vec::new()
    };
    let mut deposit_readings = DepositReadings::default();
    let mut deposit_frac: Vec<f32> = if depositing {
        vec![0.0; lattice.node_count()]
    } else {
        Vec::new()
    };
    let mut shelf = Shelf::of(
        &lattice,
        schedule.age_yr as f64 / (schedule.times().len() - 1) as f64,
        &land,
        belts.report.t_m_yr,
        &state.z,
    );
    assert!(
        shelf.is_none() || depositing,
        "the shelf reads the mouths' book the deposit's sweep keeps: run it with the deposit"
    );
    let peak_cap = (Gf::from_f64(vd_terrain::land::relief_cap_m(body))
        * Gf::from_i64(i64::from(Z_STEPS_PER_M)))
    .to_i64_floor() as i32;
    let alpha_m = vd_terrain::land::flexural_parameter_m(words.elastic_thickness_m, gravity);
    let times = schedule.times();
    let passes = times.len() - 1;
    let sub_sweeps = schedule.sub_sweeps.max(1);
    let epoch_start = schedule.age_yr.saturating_sub(GLACIAL_EPOCH_YR);
    let no_ice: Vec<i32> = if has_water {
        Vec::new()
    } else {
        vec![i32::MAX; n]
    };
    let mut since_climate = laws.climate_every;
    let mut since_rain = rain_every;
    let mut climate: Option<vd_terrain::climate::Climate> = None;
    let mut talus_done = 0u32;
    let mut ledger: Vec<PassLedger> = Vec::new();
    let mut by_plate: Vec<[f64; 7]> = if ledger_on {
        vec![[0.0; 7]; land.plates.len()]
    } else {
        Vec::new()
    };
    let mut plate_passes: Vec<PlatePass> = Vec::new();
    // The calm land ([`PlatePass`]): never moved by a margin, a ridge, a rift or a belt over the whole age.
    let calm: Vec<bool> = if ledger_on {
        (0..n)
            .map(|k| {
                (belts.total[k] <= 0)
                    & (land.uplift[k] == 0)
                    & (belts.kind[k] == BELT_NONE)
                    & !belts.plateau[k]
            })
            .collect()
    } else {
        Vec::new()
    };
    // The candidate's ring repairs over the passes ([`Laws::routing_flats`]).
    let mut flats_repaired = 0u64;
    // The ledger's closed hollows at the routing before (the gate's cause).
    let mut was_closed: Vec<bool> = if ledger_on {
        vec![false; n]
    } else {
        Vec::new()
    };
    // ★ THE STAGES' TIMES (ruling B62: where a solve's time goes), printed every 25 passes when `VD_BENCH_TIMES` is set —
    // a bench reading on stderr, never part of the solve.
    let timing = std::env::var("VD_BENCH_TIMES").is_ok();
    let started = std::time::Instant::now();
    let mut times_s = [0.0f64; 6];
    for pass in 0..passes {
        let (t0, t1) = (times[pass], times[pass + 1]);
        let last = pass + 1 == passes;
        let mut entry = PassLedger {
            t0_yr: t0,
            t1_yr: t1,
            ..PassLedger::default()
        };
        let mut before = if ledger_on {
            state.z.clone()
        } else {
            Vec::new()
        };
        let sea_before = state.sea_z;
        let plate_before = by_plate.clone();
        let book = |slot: &mut [f64; 2], state: &MacroSolve, before: &mut Vec<i32>| {
            if ledger_on {
                *slot = volume_change(before, &state.z, &state.area, sea_before);
                before.clone_from(&state.z);
            }
        };
        if laws.craters_at_own_age {
            let due: Vec<vd_terrain::craters::Crater> = craters
                .iter()
                .copied()
                .filter(|c| {
                    let at = schedule.age_yr.saturating_sub(c.age_yr);
                    (at >= erosion_start[c.node as usize])
                        & (at >= t0)
                        & ((at < t1) | (last & (at <= t1)))
                })
                .collect();
            vd_terrain::craters::apply_craters(&mut state.z, &lattice, &due, gravity);
            report.crater_record.extend_from_slice(&due);
        }
        if ledger_on {
            plate_change(
                &mut by_plate,
                0,
                &before,
                &state.z,
                &state.area,
                &land.plate,
            );
        }
        book(&mut entry.craters_m3, &state, &mut before);
        if let Some(sh) = shelf.as_mut() {
            sh.surface(&state.z);
        }
        if let Some(col) = column.as_mut() {
            col.surface(&state, pass, &Lay::Ejecta);
        }
        if let Some(w) = watch.as_mut() {
            w(pass, t1, "craters", &state);
        }
        spikes.see(pass, "craters", &state);
        if since_climate >= laws.climate_every {
            if let Some(sea) = vd_terrain::land::sea_level_connected(
                &lattice,
                &state.z,
                &state.area,
                words.water_km3,
                false,
            ) {
                state.sea_z = sea.level;
                state.ocean = sea.mask.ocean;
                report.sea_reseeded |= sea.reseeded;
                report.sea_unsettled |= !sea.settled;
            }
            if since_rain >= rain_every {
                let clock = std::time::Instant::now();
                let c = source.at(
                    body,
                    &lattice,
                    words,
                    &state.z,
                    has_water.then_some(state.sea_view()),
                    cores,
                );
                times_s[4] += clock.elapsed().as_secs_f64();
                state.rain.clone_from(&c.rain_mm_yr);
                climate = Some(c);
                since_rain = 0;
                // ★ THE STORM WAVES (B250 item 2): the wave climate over the seasons' winds just read.
                if let (Some(sh), Some(seasons)) = (shelf.as_mut(), source.seasons.as_ref()) {
                    sh.wave_climate(&state, seasons, gravity, body.radius_m(), cores.threads());
                }
            }
            since_climate = 0;
        }
        since_climate += 1;
        since_rain += 1;
        let c = climate
            .as_ref()
            .expect("the climate stands from the first pass");
        let clock = std::time::Instant::now();
        report.routes.push(route_copy(&mut state, has_water, laws));
        times_s[0] += clock.elapsed().as_secs_f64();
        // CANDIDATE (B54): the routing's own receivers, kept for the open land.
        let (routed, routed_chord) = if laws.routing_flats {
            (state.receiver.clone(), state.chord.clone())
        } else {
            (Vec::new(), Vec::new())
        };
        // LAW (B51 item 2): out, the routing's own receivers, discharge and hollows.
        let clock = std::time::Instant::now();
        let mut basins = if laws.water_paths {
            state.follow_the_budget(c, has_water)
        } else {
            None
        };
        times_s[1] += clock.elapsed().as_secs_f64();
        // CANDIDATE (not a ruled law): the full lakes pass their catchment's rain in the share of their water that leaves.
        if laws.water_paths & laws.pass_share & has_water {
            let lakes = vd_terrain::lakes::budget(&state, c);
            pass_share_discharge(&mut state, &lakes);
        }
        // CANDIDATE (B54, not a ruled law): the routing's own receivers on the land outside every hollow.
        if laws.water_paths & laws.routing_flats & has_water {
            let lakes = vd_terrain::lakes::budget(&state, c);
            flats_repaired +=
                routing_on_open_land(&mut state, &lakes, &routed, &routed_chord) as u64;
        }
        if let (true, Some(b)) = (ledger_on, &basins) {
            entry.closed_bodies = b.bodies.len() as u32;
            for (i, (&s, was)) in b.slot.iter().zip(was_closed.iter_mut()).enumerate() {
                let now = s != u32::MAX;
                let a = state.area[i] as f64;
                entry.closed_m2 += f64::from(u8::from(now)) * a;
                entry.opened_m2 += f64::from(u8::from(*was & !now)) * a;
                entry.newly_closed_m2 += f64::from(u8::from(!*was & now)) * a;
                *was = now;
            }
        }
        let talus_due = (pass as u64 + 1) * u64::from(schedule.talus_passes) / passes as u64
            > pass as u64 * u64::from(schedule.talus_passes) / passes as u64;
        if talus_due {
            let tan: Vec<u32> = c.aridity_q8.iter().map(|&a| tan_repose_q16(a)).collect();
            report.talus.push(state.talus(&tan));
            talus_done += 1;
        }
        if ledger_on {
            plate_change(
                &mut by_plate,
                1,
                &before,
                &state.z,
                &state.area,
                &land.plate,
            );
        }
        book(&mut entry.talus_m3, &state, &mut before);
        if let Some(sh) = shelf.as_mut() {
            sh.surface(&state.z);
        }
        if let Some(col) = column.as_mut() {
            col.surface(&state, pass, &Lay::Talus);
        }
        if let Some(w) = watch.as_mut() {
            w(pass, t1, "talus", &state);
        }
        spikes.see(pass, "talus", &state);
        let epoch = vd_terrain::belts::overlap(epoch_start, schedule.age_yr, t0, t1);
        if epoch > 0 {
            let line: &[i32] = if has_water { &c.ela_z } else { &no_ice };
            let (cut, steps, floored) =
                state.ice_stepped(line, &c.temperature_dk, c.lapse_mk_km, gravity, epoch);
            report.ice.2 += cut;
            report.ice_steps += steps;
            report.ice_floored += floored;
            entry.ice_steps = steps;
        }
        if ledger_on {
            plate_change(
                &mut by_plate,
                2,
                &before,
                &state.z,
                &state.area,
                &land.plate,
            );
        }
        book(&mut entry.ice_m3, &state, &mut before);
        if let Some(sh) = shelf.as_mut() {
            sh.surface(&state.z);
        }
        if let Some(col) = column.as_mut() {
            col.surface(&state, pass, &Lay::Till);
        }
        if let Some(w) = watch.as_mut() {
            w(pass, t1, "ice", &state);
        }
        spikes.see(pass, "ice", &state);
        cover.surface(&state.z);
        if let Some(sh) = shelf.as_mut() {
            sh.surface(&state.z);
        }
        pass_uplift(&mut state.z, &even_total, &belts, schedule.age_yr, t0, t1);
        spikes.see(pass, "uplift", &state);
        cover.rock(&state.z, true);
        if let Some(sh) = shelf.as_mut() {
            sh.rock(&state.z);
        }
        if let Some(col) = column.as_mut() {
            col.rock(&state.z);
            col.fold(&belts, t0, t1);
        }
        if let Some(s) = sag.as_mut() {
            s.step(&mut state.z, t1);
            cover.rock(&state.z, false);
            if let Some(sh) = shelf.as_mut() {
                sh.rock(&state.z);
            }
        }
        if let Some(f) = foredeep.as_mut() {
            f.step(&mut state.z, &lattice, &belts, t0, t1);
            cover.rock(&state.z, false);
            if let Some(sh) = shelf.as_mut() {
                sh.rock(&state.z);
            }
        }
        if let Some(col) = column.as_mut() {
            col.rock(&state.z);
        }
        if ledger_on {
            plate_change(
                &mut by_plate,
                3,
                &before,
                &state.z,
                &state.area,
                &land.plate,
            );
        }
        book(&mut entry.uplift_m3, &state, &mut before);
        if let Some(w) = watch.as_mut() {
            w(pass, t1, "uplift", &state);
        }
        spikes.see(pass, "sag+foredeep", &state);
        let active: Vec<u32> = erosion_start
            .iter()
            .map(|&st| active_share(st, t0, t1))
            .collect();
        let dt = Gf::from_i64((t1 - t0) as i64) / Gf::from_i64(i64::from(sub_sweeps));
        let mut cut_sum = vec![0u32; n];
        let mut lifted = [0.0f64; 2];
        // LAW (B65 item 1): the water routed again before each later share of the sweeps.
        let mut groups = state.basin_groups();
        for s in 0..sub_sweeps {
            if schedule.routes_before(s) {
                let clock = std::time::Instant::now();
                report.routes.push(route_copy(&mut state, has_water, laws));
                times_s[0] += clock.elapsed().as_secs_f64();
                let clock = std::time::Instant::now();
                basins = if laws.water_paths {
                    state.follow_the_budget(c, has_water)
                } else {
                    None
                };
                groups = state.basin_groups();
                times_s[1] += clock.elapsed().as_secs_f64();
            }
            let clock = std::time::Instant::now();
            cover.surface(&state.z);
            if let Some(sh) = shelf.as_mut() {
                sh.surface(&state.z);
            }
            let swept = if depositing {
                sweep_depositing(
                    &mut state,
                    dt,
                    Some(&active),
                    basins.as_ref(),
                    &groups,
                    &mut deposit_carry,
                    &mut deposit_frac,
                    &mut deposit_readings,
                    shelf.as_mut().map(|s| &mut s.book),
                )
            } else {
                state.sweep_grouped(dt, Some(&active), basins.as_ref(), &groups)
            };
            report.sweeps.push(swept);
            cover.surface(&state.z);
            if let Some(sh) = shelf.as_mut() {
                sh.surface(&state.z);
            }
            if let Some(col) = column.as_mut() {
                col.surface(
                    &state,
                    pass,
                    &Lay::Sweep {
                        basins: basins.as_ref(),
                        climate: c,
                        gravity_mm_s2: gravity,
                    },
                );
            }
            times_s[2] += clock.elapsed().as_secs_f64();
            for (sum, &cut) in cut_sum.iter_mut().zip(&state.cut_now) {
                *sum = sum.saturating_add(cut);
            }
            if ledger_on {
                // `before` still holds the ground just before this sweep (the last book).
                let r = report.sweeps.last().copied().unwrap_or_default();
                let slot = basins.as_ref().map(|b| b.slot.as_slice());
                let (way, check) = rock_way(&state, &before, slot, &r);
                let m3 = |x: u128| x as f64 / f64::from(Z_STEPS_PER_M);
                entry.rock_cut_m3 += way[0];
                entry.rock_laid_open_m3 += way[1];
                entry.rock_laid_closed_m3 += way[2];
                entry.rock_over_spill_m3 += m3(r.rock_over_spill);
                entry.rock_sea_m3 += m3(r.rock_to_sea);
                entry.rock_dropped_m3 += m3(r.rock_dropped);
                entry.rock_remainder_m3 += m3(r.rock_remainder);
                entry.rock_check += check;
            }
            let mut swept = [0.0f64; 2];
            if ledger_on {
                plate_change(
                    &mut by_plate,
                    4,
                    &before,
                    &state.z,
                    &state.area,
                    &land.plate,
                );
            }
            book(&mut swept, &state, &mut before);
            entry.sweep_m3[0] += swept[0];
            entry.sweep_m3[1] += swept[1];
            if let Some(w) = watch.as_mut() {
                w(pass, t1, "sweep", &state);
            }
            spikes.see(pass, "sweep", &state);
            let clock = std::time::Instant::now();
            report.rebounds.push(state.rebound(alpha_m));
            cover.rock(&state.z, false);
            if let Some(sh) = shelf.as_mut() {
                sh.rock(&state.z);
            }
            if let Some(col) = column.as_mut() {
                col.rock(&state.z);
            }
            times_s[3] += clock.elapsed().as_secs_f64();
            if ledger_on {
                plate_change(
                    &mut by_plate,
                    5,
                    &before,
                    &state.z,
                    &state.area,
                    &land.plate,
                );
            }
            book(&mut lifted, &state, &mut before);
            entry.rebound_m3[0] += lifted[0];
            entry.rebound_m3[1] += lifted[1];
            if let Some(w) = watch.as_mut() {
                w(pass, t1, "rebound", &state);
            }
            spikes.see(pass, "rebound", &state);
        }
        state.cut_now = cut_sum;
        // ★ THE LAKES' AGE (ruling B121), as the game's pass: a node under its water keeps when its water rose; a node out of
        // it forgets. (The copy lacked it until 2026-11-13: its artifact carried no lake records, so the control's digest
        // differed from the game's on a wet body — `docs/investigation/2026-11-13/graded_front.md` §4.)
        state.mark_lakes(t0);
        if let Some(sh) = shelf.as_mut() {
            sh.pass(&mut state, (t1 - t0) as f64, cores.threads());
            spikes.see(pass, "shelf", &state);
            if let Some(col) = column.as_mut() {
                col.surface(
                    &state,
                    pass,
                    &Lay::Shelf {
                        gravity_mm_s2: gravity,
                    },
                );
            }
            // ★ THE DELTA PLAIN (B249 item 5): the rivers' rock over the sea's level, the column's land system.
            sh.topset(&mut state);
            spikes.see(pass, "topset", &state);
            if let Some(col) = column.as_mut() {
                col.surface(
                    &state,
                    pass,
                    &Lay::Topset {
                        gravity_mm_s2: gravity,
                    },
                );
            }
            sh.sink(&mut state, (t1 - t0) as f64);
            spikes.see(pass, "sink", &state);
            if let Some(col) = column.as_mut() {
                col.sink(&state);
            }
            cover.surface(&state.z);
        }
        let (collapsed, left) = state.peak_law(peak_cap);
        report.peak.0 += collapsed;
        report.peak.1 = report.peak.1.max(left);
        if ledger_on {
            plate_change(
                &mut by_plate,
                6,
                &before,
                &state.z,
                &state.area,
                &land.plate,
            );
        }
        book(&mut entry.peak_m3, &state, &mut before);
        if let Some(sh) = shelf.as_mut() {
            sh.surface(&state.z);
        }
        if let Some(col) = column.as_mut() {
            col.surface(&state, pass, &Lay::Talus);
            col.consolidate();
            col.sea_reading(&state, t1);
        }
        if let Some(w) = watch.as_mut() {
            w(pass, t1, "peak", &state);
        }
        spikes.see(pass, "peak", &state);
        if timing && depositing && (pass % 25 == 0 || pass + 1 == passes) {
            deposit_readings.print();
        }
        if timing && (pass % 25 == 0 || pass + 1 == passes) {
            eprintln!(
                "TIMES pass {pass}/{passes}: {:.0} s in all; route {:.0} s, budget {:.0} s, sweeps {:.0} s, rebounds {:.0} s, climate {:.0} s",
                started.elapsed().as_secs_f64(),
                times_s[0],
                times_s[1],
                times_s[2],
                times_s[3],
                times_s[4]
            );
            eprintln!(
                "STAGES pass {pass}/{passes} (each the wall time up to its reading): {}",
                spikes.stage_times()
            );
            if let Some(sh) = shelf.as_ref() {
                eprintln!("FANS pass {pass}/{passes}: {}", sh.fan_clock.reading());
            }
        }
        if ledger_on {
            (entry.relief_p50_m, entry.plains_pct) =
                if t1 / TEXTURE_EVERY_YR > t0 / TEXTURE_EVERY_YR {
                    texture(&state)
                } else {
                    (-1.0, -1.0)
                };
            (entry.land_mean_m, entry.land_over_1km, entry.land_share) = land_reading(&state);
            entry.sea_z = state.sea_z;
            ledger.push(entry);
            let lands = plate_land(&state, &land.plate, &calm, by_plate.len());
            for (p, (row, l)) in by_plate.iter().zip(&lands).enumerate() {
                let mut process_m3 = *row;
                for (d, b) in process_m3.iter_mut().zip(&plate_before[p]) {
                    *d -= b;
                }
                plate_passes.push(PlatePass {
                    t1_yr: t1,
                    plate: p as u8,
                    process_m3,
                    land_m2: l[0],
                    land_mean_m: l[1] / l[0].max(1.0),
                    calm_m2: l[2],
                    calm_mean_m: l[3] / l[2].max(1.0),
                    under_m2: l[4],
                });
            }
        }
    }
    report.craters = report.crater_record.len();
    let climate = match climate {
        Some(c) => c,
        None => source.at(
            body,
            &lattice,
            words,
            &state.z,
            has_water.then_some(state.sea_view()),
            cores,
        ),
    };
    let tan: Vec<u32> = climate
        .aridity_q8
        .iter()
        .map(|&a| tan_repose_q16(a))
        .collect();
    while talus_done < schedule.talus_passes {
        report.talus.push(state.talus(&tan));
        talus_done += 1;
    }
    cover.surface(&state.z);
    if let Some(col) = column.as_mut() {
        col.surface(&state, passes.saturating_sub(1), &Lay::Talus);
        col.consolidate();
    }
    drop(tan);
    if let Some(sea) = vd_terrain::land::sea_level_connected(
        &lattice,
        &state.z,
        &state.area,
        words.water_km3,
        false,
    ) {
        state.sea_z = sea.level;
        report.sea_reseeded |= sea.reseeded;
        report.sea_unsettled |= !sea.settled;
    }
    report.routes.push(state.route());
    let ice_mask = {
        let line: &[i32] = if has_water { &climate.ela_z } else { &no_ice };
        let (mask, under, thickest) =
            state.ice_mask(line, &climate.temperature_dk, climate.lapse_mk_km, gravity);
        report.ice.0 = under;
        report.ice.1 = thickest.to_f64();
        mask
    };
    let mut final_climate = climate;
    let mut budget = None;
    if has_water {
        let mut climate = source.at(
            body,
            &lattice,
            words,
            &state.z,
            Some(state.sea_view()),
            cores,
        );
        let mut lakes = vd_terrain::lakes::budget(&state, &climate);
        let volume = lakes.report.volume_m3;
        let fix = settle_lakes_sea(
            &mut state,
            words.water_km3,
            LAKE_SEA_SOLVES,
            volume,
            &mut report.routes,
            &mut |s: &MacroSolve| {
                climate = source.at(body, &lattice, words, &s.z, Some(s.sea_view()), cores);
                lakes = vd_terrain::lakes::budget(s, &climate);
                lakes.report.volume_m3
            },
        );
        report.lake_sea_solves = fix.solves;
        report.lake_sea_converged = fix.converged;
        report.sea_reseeded |= fix.reseeded;
        report.sea_unsettled |= fix.unsettled;
        report.sea_before_lakes = (state.sea_z != fix.first).then_some(fix.first);
        report.lakes = lakes.report.clone();
        state.water_z.clone_from(&lakes.water);
        state.lake_records =
            state.lake_records_at(&lakes, schedule.age_yr, times[passes] - times[passes - 1]);
        final_climate = climate;
        budget = Some(lakes);
    }
    report.sea_z = has_water.then_some(state.sea_z);
    report.ocean_share = state.ocean_share();
    report.coast_band = coast_band(words, gravity);
    report.integrals = state.hypsometric_integrals(AGE_GATE_MIN_NODES);
    report.deposits = state.sediment_by_basin().len();
    let tree = match &budget {
        Some(lakes) => vd_terrain::lakes::water_tree(&state, lakes),
        None => vd_terrain::lakes::dry_tree(&state),
    };
    drop(budget);
    report.tree = state.follow_the_water(tree, &final_climate.runoff_mm_yr);
    // ★ THE CLIMATE THE ARTIFACT SHIPS, as the game's (`solve_full_shipped_on`): the lakes' last reading on a wet body
    // with the chain, else one more reading over the final ground (a dry body reads no sea).
    let shipped = if has_water && source.seasons.is_some() {
        final_climate
    } else {
        drop(final_climate);
        source.at(
            body,
            &lattice,
            words,
            &state.z,
            has_water.then_some(state.sea_view()),
            cores,
        )
    };
    report.raise_yr.clone_from(&raise_yr);
    if let Some(f) = &foredeep {
        f.report(&lattice);
    }
    if depositing {
        deposit_readings.print();
    }
    if let Some(sh) = &shelf {
        sh.readings.print(state.sea_z, sh.carry, sh.front);
        // ★ S0's fault 1 cured: the shelf's cover base is the column's own `B` (the same rule at the same steps).
        if let Some(col) = &column {
            let apart = sh
                .base
                .iter()
                .zip(&col.base)
                .filter(|(a, b)| a != b)
                .count();
            eprintln!(
                "  the shelf's cover base against the column's: {apart} nodes apart (must be nought)"
            );
        }
        let (oc, co) = sh.stock_by_crust(&state);
        eprintln!(
            "  the sea floor's sink: {} (k {:.3e} a year, the residence {:.0} Myr); to the mantle {:.3e} km³; the laid rock \
             standing at the end on oceanic crust {:.3e} km³, on continental crust {:.3e} km³",
            if sh.sink_per_yr > 0.0 { "on" } else { "off" },
            sh.sink_per_yr,
            if sh.sink_per_yr > 0.0 {
                1.0e-6 / sh.sink_per_yr
            } else {
                0.0
            },
            sh.readings.sunk / 1.0e9,
            oc / 1.0e9,
            co / 1.0e9
        );
    }
    let widened = if laws.wedge {
        belts.plateau.clone()
    } else {
        Vec::new()
    };
    let wedge = laws.wedge.then(|| belts.clone());
    report.belts = belts;
    let belt_kind = if column.is_some() {
        report.belts.kind.clone()
    } else {
        Vec::new()
    };
    let facies = state.facies(&ice_mask, report.coast_band, has_water);
    Some(Solved {
        state,
        facies,
        climate: shipped,
        belts: wedge,
        craters: report.crater_record.clone(),
        collapsed: report.peak.0,
        peak_left: report.peak.1,
        report,
        ledger,
        by_plate,
        plate_passes,
        raise_yr,
        plate_of: land.plate,
        widened,
        flats_repaired,
        boundary_m: if cover.covers_m.is_empty() {
            Vec::new()
        } else {
            land.boundary_m.clone()
        },
        boundary_kind: if cover.covers_m.is_empty() {
            Vec::new()
        } else {
            land.kind.clone()
        },
        sag: match (&sag, &foredeep) {
            (Some(s), Some(f)) => s
                .applied
                .iter()
                .zip(&f.applied)
                .map(|(a, b)| a + b)
                .collect(),
            (Some(s), None) => s.applied.clone(),
            (None, Some(f)) => f.applied.clone(),
            (None, None) => Vec::new(),
        },
        sag_beta: sag
            .as_ref()
            .map(|s| s.beta.iter().map(|&b| b as f32).collect())
            .unwrap_or_default(),
        crust: if column.is_some() {
            land.crust.clone()
        } else {
            Vec::new()
        },
        belt_kind,
        column,
        first_ground: std::mem::take(&mut cover.start),
        rock_risen: std::mem::take(&mut cover.risen),
        rock_uplifted: std::mem::take(&mut cover.uplifted),
        bases: {
            let CoverBases {
                covers_m,
                bases,
                rebased,
                ..
            } = cover;
            covers_m
                .into_iter()
                .zip(bases)
                .zip(rebased)
                .map(|((c, b), r)| (c, b, r))
                .collect()
        },
    })
}

/// The artifact exactly as `vd_bins::artifact_worker::run_solve` makes it from a solved state.
#[must_use]
pub fn artifact_of(words: &SolveWords, s: &Solved) -> Artifact {
    Artifact::of(&s.state, &s.facies, &s.climate, words.water_km3 > 0)
}

#[cfg(test)]
mod tests {
    /// Kelvin's `kei` by its series: `−π/4` at zero, its first zero at 3.9147 (Abramowitz & Stegun 1964, Table 9.12), and the
    /// point load's whole deflection the load over the restoring weight (`∫₀^∞ x·kei x dx = −1`).
    #[test]
    fn the_foredeeps_kernel_is_kelvins_kei() {
        assert!((super::kei(0.0) + std::f64::consts::FRAC_PI_4).abs() < 1.0e-12);
        assert!(super::kei(3.90) < 0.0);
        assert!(super::kei(3.93) > 0.0);
        let dx = 1.0e-4;
        let integral: f64 = (0..140_000)
            .map(|i| {
                let x = (f64::from(i) + 0.5) * dx;
                x * super::kei(x) * dx
            })
            .sum();
        assert!((integral + 1.0).abs() < 1.0e-3, "{integral}");
    }

    use super::*;
    use vd_terrain::home::{
        HOME_SYSTEM_AGE_YR, home_moon, home_moon_solve_words, home_solve_words,
    };

    /// ★ THE CONTROL (ruling B38 item 1): with every law in, the copy is the game's own solve, bit for bit — the state's
    /// ground, water, facies and report — on the home moon, dry and with the home planet's air and a sea; and a law
    /// taken out changes the world exactly where the moon's own facts let it act.
    #[test]
    #[ignore = "a bench reading on the wet moon (sets the accommodation switch): run alone, by name"]
    fn the_rivers_deposit_on_the_wet_moon() {
        let moon = home_moon();
        let wet = SolveWords {
            water_km3: 3_000_000,
            ..home_solve_words()
        };
        let cores =
            vd_terrain::par::Cores(std::thread::available_parallelism().map_or(1, usize::from));
        let schedule = Schedule::standard(HOME_SYSTEM_AGE_YR);
        let land = |s: &Solved| s.state.z.iter().filter(|&&h| h > s.state.sea_z).count();
        let mean = |s: &Solved| {
            let l: Vec<f64> = s
                .state
                .z
                .iter()
                .filter(|&&h| h > s.state.sea_z)
                .map(|&h| f64::from(h - s.state.sea_z) / 16.0)
                .collect();
            l.iter().sum::<f64>() / l.len().max(1) as f64
        };
        let to_sea = |s: &Solved| {
            s.report
                .sweeps
                .iter()
                .map(|w| w.rock_to_sea as f64)
                .sum::<f64>()
                / 16.0
                / 1.0e9
        };
        let mut solved = Vec::new();
        // `VD_WET_MOON_ONLY=shelf` (or `deposit`, `today`) runs that one solve alone.
        let only = std::env::var("VD_WET_MOON_ONLY").unwrap_or_default();
        for (name, laws) in [
            ("the deposit", ACCOMMODATION_DEPOSIT),
            (
                "the deposit and the shelf",
                ACCOMMODATION_DEPOSIT | ACCOMMODATION_SHELF,
            ),
            ("today's solve", 0),
        ] {
            let key = match laws {
                0 => "today",
                ACCOMMODATION_DEPOSIT => "deposit",
                _ => "shelf",
            };
            if !only.is_empty() && only != key {
                continue;
            }
            ACCOMMODATION.store(laws, std::sync::atomic::Ordering::Relaxed);
            let started = std::time::Instant::now();
            let s = solve_copy_on(&moon, &wet, schedule, &Laws::default(), false, cores)
                .expect("a copy");
            ACCOMMODATION.store(0, std::sync::atomic::Ordering::Relaxed);
            eprintln!(
                "WET MOON {name}: {:.1} s; land nodes {}, mean land height {:.0} m, the sea's level {:.0} m, the rock to the sea \
                 {:.3e} km³",
                started.elapsed().as_secs_f64(),
                land(&s),
                mean(&s),
                f64::from(s.state.sea_z) / 16.0,
                to_sea(&s)
            );
            solved.push(s);
        }
        if solved.len() < 3 {
            return;
        }
        let raised = solved[2]
            .state
            .z
            .iter()
            .zip(&solved[0].state.z)
            .filter(|&(&a, &b)| b > a)
            .count();
        eprintln!(
            "WET MOON nodes standing higher with the deposit than today: {raised} of {}",
            solved[0].state.z.len()
        );
    }

    /// ★ THE COLUMN HOLDS ITS GROUND (B232, S0): on the wet moon with the deposit, the shelf and the sink, on a short axis
    /// (passes of 500 Myr), the column's packages sum to every node's ground over its base and no bare node stands over its
    /// base — and the column changes no byte of the solve.
    #[test]
    #[ignore = "a bench reading on the wet moon (sets the accommodation and column switches): run alone, by name"]
    fn the_column_holds_its_ground_on_the_wet_moon() {
        let moon = home_moon();
        // `VD_COLUMN_DRY=1` solves the moon by its own words, airless and dry (S0's faults: the moon's ejecta column).
        let wet = if std::env::var("VD_COLUMN_DRY").is_ok() {
            vd_terrain::home::home_moon_solve_words()
        } else {
            SolveWords {
                water_km3: 3_000_000,
                ..home_solve_words()
            }
        };
        let cores =
            vd_terrain::par::Cores(std::thread::available_parallelism().map_or(1, usize::from));
        let mut schedule = Schedule::standard(HOME_SYSTEM_AGE_YR);
        // `VD_COLUMN_AXIS=standard` keeps the game's own axis (414 passes; S0's faults, 2026-11-12), and `VD_COLUMN_LAWS=all`
        // every accommodation law with the sink (S0's home run's set).
        if std::env::var("VD_COLUMN_AXIS").as_deref() != Ok("standard") {
            schedule.t_max_yr = 500_000_000;
            schedule.t_min_yr = 50_000_000;
        }
        let laws = if std::env::var("VD_COLUMN_LAWS").as_deref() == Ok("all") {
            ACCOMMODATION_SAG
                | ACCOMMODATION_MARGIN
                | ACCOMMODATION_FOREDEEP
                | ACCOMMODATION_DEPOSIT
                | ACCOMMODATION_SHELF
                | ACCOMMODATION_FREEBOARD_AFTER_SAG
                | ACCOMMODATION_SINK
        } else {
            ACCOMMODATION_DEPOSIT | ACCOMMODATION_SHELF | ACCOMMODATION_SINK
        };
        // `VD_COLUMN_EXTRA=keep,front,waves` adds B250's bench laws (the rock with its water, the graded front, the waves).
        let extra = std::env::var("VD_COLUMN_EXTRA").unwrap_or_default();
        let laws =
            laws | if extra.contains("keep") {
                ACCOMMODATION_ROCK_WITH_WATER
            } else {
                0
            } | if extra.contains("front") {
                ACCOMMODATION_GRADED_FRONT
            } else {
                0
            } | if extra.contains("waves") {
                ACCOMMODATION_SHELF_WAVES
            } else {
                0
            };
        ACCOMMODATION.store(laws, std::sync::atomic::Ordering::Relaxed);
        COLUMN.store(true, std::sync::atomic::Ordering::Relaxed);
        // `VD_COLUMN_OUT=DIR` writes the moon's world and column as `substance_bench cover-solve … column` does (for
        // `column_bench … moon`) and skips the comparison solve.
        let out = std::env::var("VD_COLUMN_OUT").ok();
        if out.is_some() {
            *COVER_BASES_M.lock().expect("the bases' list") = vec![0];
        }
        let with =
            solve_copy_on(&moon, &wet, schedule, &Laws::default(), false, cores).expect("a copy");
        COLUMN.store(false, std::sync::atomic::Ordering::Relaxed);
        if let Some(dir) = out {
            COVER_BASES_M.lock().expect("the bases' list").clear();
            ACCOMMODATION.store(0, std::sync::atomic::Ordering::Relaxed);
            let dir = std::path::Path::new(&dir);
            std::fs::create_dir_all(dir).expect("the folder");
            crate::artifact_file::write(
                dir.join("world.art").to_str().expect("a path"),
                &artifact_of(&wet, &with),
            )
            .expect("the world writes");
            let col = with.column.as_ref().expect("the column");
            std::fs::write(dir.join("column.bin"), col.to_bytes()).expect("writes");
            std::fs::write(dir.join("crust.bin"), &with.crust).expect("writes");
            std::fs::write(dir.join("belt_kind.bin"), &with.belt_kind).expect("writes");
            let words = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
            std::fs::write(dir.join("boundary_m.bin"), words(&with.boundary_m)).expect("writes");
            let ints = |v: &[i32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
            std::fs::write(dir.join("rock_uplifted.bin"), ints(&with.rock_uplifted))
                .expect("writes");
            std::fs::write(dir.join("first_ground.bin"), ints(&with.first_ground)).expect("writes");
            std::fs::write(dir.join("rock_risen.bin"), ints(&with.rock_risen)).expect("writes");
            if !with.sag.is_empty() {
                std::fs::write(dir.join("sag.bin"), ints(&with.sag)).expect("writes");
            }
            let sample: Vec<u8> = col
                .sea_sample
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            std::fs::write(dir.join("sea_sample.bin"), sample).expect("writes");
            eprintln!(
                "COLUMN on the wet moon: {} passes; laid {:?} m³; cut {:.3e}, sunk {:.3e}",
                schedule.times().len() - 1,
                col.laid_m3,
                col.cut_m3,
                col.sunk_m3
            );
            assert_eq!(col.mismatches(), (0, 0));
            return;
        }
        let without =
            solve_copy_on(&moon, &wet, schedule, &Laws::default(), false, cores).expect("a copy");
        ACCOMMODATION.store(0, std::sync::atomic::Ordering::Relaxed);
        let col = with.column.as_ref().expect("the column");
        let packages: usize = col.stack.iter().map(Vec::len).sum();
        let deepest = col.stack.iter().map(Vec::len).max().unwrap_or(0);
        eprintln!(
            "COLUMN on the wet moon: {} passes, {packages} packages, {deepest} at most; laid {:?} m³; cut {:.3e}, sunk {:.3e}; \
             re-based {}, merged with another share {}, folded {}",
            schedule.times().len() - 1,
            col.laid_m3,
            col.cut_m3,
            col.sunk_m3,
            col.rebased,
            col.merged_other_share,
            col.folded_nodes
        );
        assert_eq!(col.mismatches(), (0, 0));
        assert_eq!(with.state.z, without.state.z);
        assert_eq!(with.state.sea_z, without.state.sea_z);
        assert!(without.column.is_none());
    }

    #[test]
    fn the_control_is_the_games_own_solve() {
        let moon = home_moon();
        let wet = SolveWords {
            water_km3: 3_000_000,
            ..home_solve_words()
        };
        // Every solve on all the host's cores, as the shared test solves (ruling B74 item 2): the same bytes on any number.
        let cores =
            vd_terrain::par::Cores(std::thread::available_parallelism().map_or(1, usize::from));
        for words in [home_moon_solve_words(), wet] {
            let schedule = Schedule::standard(HOME_SYSTEM_AGE_YR);
            let (state, facies, report, climate) =
                vd_terrain::solve::solve_full_shipped_on(&moon, &words, schedule, cores)
                    .expect("a solve");
            let copy = solve_copy_on(&moon, &words, schedule, &Laws::default(), true, cores)
                .expect("a copy");
            assert_eq!(copy.state.z, state.z);
            assert_eq!(copy.state.water_z, state.water_z);
            assert_eq!(copy.state.receiver, state.receiver);
            assert_eq!(copy.state.discharge, state.discharge);
            assert_eq!(copy.facies, facies);
            assert_eq!(copy.report, report);
            // The lakes' record the artifact carries (ruling B121): the copy marked no lake until 2026-11-13, so a wet body's
            // digest differed while every part above agreed (`docs/investigation/2026-11-13/graded_front.md` §4).
            assert_eq!(copy.state.lake_records, state.lake_records);
            assert_eq!(copy.ledger.len(), schedule.times().len() - 1);
            // The ledger by plate and pass: a row a plate a pass, whose processes sum to the plate's totals.
            let plates = copy.by_plate.len();
            assert_eq!(copy.plate_passes.len(), copy.ledger.len() * plates);
            for (p, total) in copy.by_plate.iter().enumerate() {
                let mut sum = [0.0f64; 7];
                for r in copy
                    .plate_passes
                    .iter()
                    .filter(|r| usize::from(r.plate) == p)
                {
                    for (s, v) in sum.iter_mut().zip(r.process_m3) {
                        *s += v;
                    }
                }
                for (s, t) in sum.iter().zip(total) {
                    assert!(
                        (s - t).abs() <= 1e-6 * t.abs().max(1.0),
                        "plate {p}: {s} against {t}"
                    );
                }
            }
            assert_eq!(
                artifact_of(&words, &copy).digest(),
                Artifact::of(&state, &facies, &climate, words.water_km3 > 0).digest()
            );
        }
        // The water's paths or the craters' own time taken out moves the wet moon's ground; the landscape's time or the
        // wedge taken out moves nothing, because the moon is a stagnant lid — no ridge opens an ocean, so no belt rises
        // and no plate is reworked (every raise time is already the system's age).
        let schedule = Schedule::standard(HOME_SYSTEM_AGE_YR);
        let all =
            solve_copy_on(&moon, &wet, schedule, &Laws::default(), false, cores).expect("a copy");
        let out =
            |laws: Laws| solve_copy_on(&moon, &wet, schedule, &laws, false, cores).expect("a copy");
        let water = out(Laws {
            water_paths: false,
            ..Laws::default()
        });
        assert_ne!(water.state.z, all.state.z);
        let craters = out(Laws {
            craters_at_own_age: false,
            ..Laws::default()
        });
        assert_ne!(craters.state.z, all.state.z);
        let time = out(Laws {
            landscape_time: false,
            ..Laws::default()
        });
        assert_eq!(time.state.z, all.state.z);
        let wedge = out(Laws {
            wedge: false,
            ..Laws::default()
        });
        assert_eq!(wedge.state.z, all.state.z);
        assert!(all.belts.as_ref().is_some_and(|b| b.wedge.is_empty()));
        assert!(wedge.belts.is_none());
    }

    /// ★ THE STORM WAVES' LAWS (B250 item 2): at 10 m/s over a long fetch the sea is Pierson & Moskowitz's fully developed
    /// one (H ≈ 2.3–2.5 m, T ≈ 7.5 s, the study's table); a short fetch grows less; the wave diffusivity falls with depth to
    /// nothing in deep water, and in the surf it is the broken wave's.
    #[test]
    fn the_storm_waves_follow_their_laws() {
        let g = 9.81;
        let (h, t, x_full) = wave_of(10.0, 1.0e7, g);
        assert!((2.2..2.6).contains(&h), "{h}");
        assert!((7.2..7.9).contains(&t), "{t}");
        assert!((1.0e5..1.0e6).contains(&x_full), "{x_full}");
        let (h20, _, _) = wave_of(10.0, 20_000.0, g);
        assert!(h20 < 0.5 * h, "{h20}");
        let d: Vec<f64> = [5.0, 20.0, 50.0, 100.0, 1_000.0]
            .iter()
            .map(|&depth| wave_d(h, t, depth, g))
            .collect();
        assert!(d[1] > d[2] && d[2] > d[3], "{d:?}");
        assert!(d[4] < 1.0e-6, "{d:?}");
        assert!(d[0] > 0.0);
        assert_eq!(wave_d(h, t, 0.0, g), 0.0);
    }

    /// ★ THE FANS ON EVERY CORE LAY THE SAME BYTES (2026-11-14): overlapping fans (mouths six nodes apart, several from
    /// one mouth, some too small to fill their mouth's node) on rough ground laid on one thread, on four planners with the
    /// neighbours read once and on twelve give the same ground and the same rock, reach and apex for every fan, bit for bit,
    /// whichever plans the planners' timing left stale.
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
                    fans.push((volume / (1 + a) as f64, p, slope, 0.0, 0.0));
                }
            }
        }
        let table = std::sync::Arc::new(
            (0..n as u32)
                .map(|i| lattice.neighbours(i))
                .collect::<Vec<_>>(),
        );
        let dirs = std::sync::Arc::new(
            (0..n as u32)
                .map(|i| lattice.direction(i))
                .collect::<Vec<_>>(),
        );
        type Dirs = Option<std::sync::Arc<Vec<[vd_recipe::Gi; 3]>>>;
        let lay = |threads: usize, nbrs: Option<std::sync::Arc<Vec<[u32; 8]>>>, dirs: Dirs| {
            let mut z = ground.clone();
            let (mut s, mut w) = (FanScratch::of(n), Vec::new());
            let (laid, again, _) = lay_fans(
                &mut z, &lattice, &area, &fans, 0.0, &mut s, &mut w, nbrs, dirs, threads,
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
            (4, Some(table.clone()), Some(dirs.clone())),
            (12, None, None),
        ] {
            let (z, bits, _) = lay(threads, nbrs, dirs);
            assert!(z == one, "the same ground on {threads} planners");
            assert_eq!(bits, bits_one, "the same fans on {threads} planners");
        }
    }

    /// ★ THE FLOOD LAYS WHAT THE HALVING LAYS (2026-11-14): on rough ground half over the sea and on a flat sea floor, fans
    /// of 10⁶ to 3·10¹¹ m³ at slopes 2·10⁻⁴ to 10⁻³ from mouths on land and under the sea give by the flood the same rises
    /// node by node, the same rock and reach, and an apex within a millimetre of the search by halving's — the halving's
    /// apex converges on the flood's from under it (a jump's threshold or a stretch's exact root).
    #[test]
    fn the_flood_lays_what_the_halving_lays() {
        let moon = home_moon();
        let lattice = moon.macro_lattice().expect("a lattice");
        let n = lattice.node_count();
        let area: Vec<u64> = (0..n as u32).map(|i| lattice.area_m2(i)).collect();
        let steps = f64::from(Z_STEPS_PER_M);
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
                    let flood = fan_plan(
                        &ground,
                        &lattice,
                        &area,
                        p,
                        slope,
                        volume * steps,
                        0.0,
                        &mut s,
                        None,
                    );
                    let halving = fan_plan_by_bisection(
                        &ground,
                        &lattice,
                        &area,
                        p,
                        slope,
                        volume * steps,
                        0.0,
                        &mut s,
                    );
                    let mut a = flood.writes.clone();
                    let mut b = halving.writes.clone();
                    a.sort_unstable();
                    b.sort_unstable();
                    assert_eq!(a, b, "fan {k} at slope {slope}: the same rises");
                    assert!(
                        (flood.put - halving.put).abs() < 1.0,
                        "{} against {}",
                        flood.put,
                        halving.put
                    );
                    assert_eq!(
                        flood.reach.to_bits(),
                        halving.reach.to_bits(),
                        "fan {k} at slope {slope}: the reach"
                    );
                    assert!(
                        (flood.apex - halving.apex).abs() < 1.0e-3,
                        "fan {k} at slope {slope}: {} against {}",
                        flood.apex,
                        halving.apex
                    );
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
        // Fan 3 (written 4) raised a neighbour of the read node; a plan that saw three fans read it after it changed.
        written[ring[0] as usize] = 4;
        assert!(fan_stale(&[p], 3, &written, &lattice, None));
        // A plan that saw four fans read it already raised.
        assert!(!fan_stale(&[p], 4, &written, &lattice, None));
        // The read node itself, through the neighbour table.
        let table: Vec<[u32; 8]> = (0..n as u32).map(|i| lattice.neighbours(i)).collect();
        written[p as usize] = 6;
        assert!(fan_stale(&[p], 5, &written, &lattice, Some(&table)));
        // Ground no plan read.
        assert!(!fan_stale(&[far], 0, &written, &lattice, Some(&table)));
    }

    /// ★ A MOUTH OVER THE SEA (2026-11-15; the graded front's run, `graded_front.md` §10.4): a fan whose mouth node stands
    /// 2 km over a flat sea floor lays its volume in the sea round the mouth — the mouth's node untouched, the rock laid to
    /// each raised node's part of a sixteenth, the apex a fan's (metres over the sea, never the mouth's 2 km), the flood
    /// reading the fan and its ring, not the body — and the flood lays what the halving lays. Before the cure it laid
    /// nothing, gave the mouth's height as its apex and read all 27 744 nodes.
    #[test]
    fn a_fan_from_a_mouth_over_the_sea_lays_its_rock_in_front_of_it() {
        let moon = home_moon();
        let lattice = moon.macro_lattice().expect("a lattice");
        let n = lattice.node_count();
        let area: Vec<u64> = (0..n as u32).map(|i| lattice.area_m2(i)).collect();
        let steps = f64::from(Z_STEPS_PER_M);
        let p = lattice.index(vd_seed::bend::Face::PosZ, 40, 44);
        let mut flat = vec![-50 * Z_STEPS_PER_M; n];
        flat[p as usize] = 2_000 * Z_STEPS_PER_M;
        let ground = cells_of(&flat);
        let biggest = area.iter().copied().max().expect("nodes") as f64;
        let mut s = FanScratch::of(n);
        for volume in [2.0e9, 4.0e10, 3.0e11] {
            let mut read = Vec::new();
            let plan = fan_plan(
                &ground,
                &lattice,
                &area,
                p,
                2.0e-4,
                volume * steps,
                0.0,
                &mut s,
                Some(&mut read),
            );
            assert!(!plan.writes.is_empty(), "{volume:e} m³: the fan lays rock");
            assert!(
                plan.writes.iter().all(|&(x, _)| x != p),
                "{volume:e} m³: the mouth's node is not filled"
            );
            assert!(plan.put <= volume * steps);
            assert!(
                volume * steps - plan.put < (plan.writes.len() as f64 + 1.0) * biggest,
                "{volume:e} m³: laid {} of {}",
                plan.put,
                volume * steps
            );
            assert!(
                (0.0..100.0).contains(&plan.apex),
                "{volume:e} m³: the apex {} m over the sea",
                plan.apex
            );
            assert!(
                read.len() < n / 10,
                "{volume:e} m³: the flood read {} of {n} nodes",
                read.len()
            );
            let halving = fan_plan_by_bisection(
                &ground,
                &lattice,
                &area,
                p,
                2.0e-4,
                volume * steps,
                0.0,
                &mut s,
            );
            let mut a = plan.writes.clone();
            let mut b = halving.writes.clone();
            a.sort_unstable();
            b.sort_unstable();
            assert_eq!(a, b, "{volume:e} m³: the same rises");
            assert_eq!(plan.reach.to_bits(), halving.reach.to_bits());
            assert!(
                (plan.apex - halving.apex).abs() < 1.0e-3,
                "{volume:e} m³: {} against {}",
                plan.apex,
                halving.apex
            );
        }
    }

    /// ★ THE DELTA'S TOP (B249 item 5): a fan from one mouth on a flat sea floor lays its volume to the sixteenth, stands
    /// over the sea inside its shoreline (the next node the shoreline reaches filled under it with the rest), round about its mouth (no lattice direction: the shoreline's distance from
    /// the mouth the same within one node every way), and its surface falls at its slope; a fan too small to fill the
    /// mouth's node to the sea fills that node alone under the sea.
    #[test]
    fn the_delta_fan_lays_its_volume_round_its_mouth() {
        let moon = home_moon();
        let lattice = moon.macro_lattice().expect("a lattice");
        let n = lattice.node_count();
        let area: Vec<u64> = (0..n as u32).map(|i| lattice.area_m2(i)).collect();
        let steps = f64::from(Z_STEPS_PER_M);
        let sea = 0.0;
        let floor = -50 * Z_STEPS_PER_M;
        let p = lattice.index(vd_seed::bend::Face::PosZ, 40, 40);
        let mut s = FanScratch::of(n);
        // A fan of 2 000 km³ at a slope of 10⁻³.
        let mut z = vec![floor; n];
        let volume = 2.0e12 * steps;
        let (put, reach, _) = fan(&mut z, &lattice, &area, p, 1.0e-3, volume, sea, &mut s);
        let raised: Vec<usize> = (0..n).filter(|&i| z[i] > floor).collect();
        let laid: f64 = raised
            .iter()
            .map(|&i| f64::from(z[i] - floor) * area[i] as f64)
            .sum();
        assert!((laid - put).abs() < 1.0, "{laid} against {put}");
        assert!(put <= volume);
        assert!(volume - put < raised.len() as f64 * area[p as usize] as f64 * 1.1);
        let node_m = lattice.node_m();
        let (mut near, mut far) = (f64::MAX, 0.0f64);
        // Over the sea inside its shoreline; one node under it, the front the rest began to fill.
        assert!(raised.iter().filter(|&&i| z[i] <= 0).count() <= 1);
        for &i in raised.iter().filter(|&&i| z[i] > 0) {
            far = far.max(f64::from(lattice.chord_m(p, i as u32)));
        }
        for i in 0..n {
            if (z[i] == floor)
                && lattice
                    .neighbours(i as u32)
                    .iter()
                    .any(|&j| (j != vd_terrain::macro_lattice::NO_NODE) && (z[j as usize] > floor))
            {
                near = near.min(f64::from(lattice.chord_m(p, i as u32)));
            }
        }
        assert!(far <= reach + 1.0);
        assert!(
            far - near < 1.5 * node_m,
            "round about its mouth: {near} to {far} m"
        );
        // The surface falls at its slope: the mouth's node stands over the farthest by the slope times the distance.
        let far_node = *raised
            .iter()
            .max_by_key(|&&i| lattice.chord_m(p, i as u32))
            .expect("a fan");
        let fall = f64::from(z[p as usize] - z[far_node]) / steps;
        let expect = 1.0e-3 * f64::from(lattice.chord_m(p, far_node as u32));
        assert!((fall - expect).abs() < 1.0, "{fall} against {expect}");
        // A fan smaller than the mouth's node to the sea fills that node alone, under the sea.
        let mut z = vec![floor; n];
        let small = 0.25 * 50.0 * area[p as usize] as f64 * steps;
        let (put, _, _) = fan(&mut z, &lattice, &area, p, 1.0e-3, small, sea, &mut s);
        assert_eq!((0..n).filter(|&i| z[i] != floor).count(), 1);
        assert!(z[p as usize] < 0);
        assert!((small - put).abs() <= area[p as usize] as f64);
    }

    /// The front flank's constant is the critical taper's value at Taiwan's numbers, as a tangent, and the back flank's
    /// is the tangent of Taiwan's measured 6°.
    #[test]
    fn the_critical_taper_at_taiwan() {
        let a = critical_taper_rad(TAPER_MU, TAPER_MU_B, TAPER_LAMBDA, TAPER_BETA_RAD);
        assert!((a - 0.037_815).abs() < 1e-6, "{a}");
        assert!((a.tan() - vd_terrain::belts::PRO_TAPER_TAN).abs() < 1e-6);
        assert!((RETRO_TAPER_RAD.tan() - vd_terrain::belts::RETRO_TAPER_TAN).abs() < 1e-12);
    }
}
