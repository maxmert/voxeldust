//! ★ THE RIVER CARVE AT A FINE LEVEL (the one-volume revision §3.5; rulings B105 Q3, B114) — ONE LAW AT EVERY LEVEL.
//!
//! Each link of the level's own drainage takes a width `w` and a mean depth `d̄` from its discharge by Leopold & Maddock
//! 1953's downstream hydraulic geometry with the body's gravity factor ([`crate::river`]). A channel WIDER THAN THE LEVEL'S
//! CELL is carved into the level's raster across its width in a PARABOLIC section — the mean depth of a parabola is two
//! thirds of its greatest, so the greatest is `1.5·d̄` and the section's area stays the law's `w·d̄` — and its water stands
//! at its BANK, the steady state's own height along the link. A narrower river is no geometry at this level: its share
//! belongs to the water map (slice W2). The bank is the drawn top, so where the carve appears the water's top does not
//! step (§3.5 item 2). No channel-head knob: a small discharge gives a narrow channel, and only the cell's own size
//! decides whether this level shows it as geometry.
//!
//! **Example.** The belt's trunk carries 9 500 m³/s: 391 m wide and 16 m deep at Earth's gravity. On a 128 m raster about
//! three cells across hold its bed, 24 m under the bank at the middle, and its water stands at the bank; on the 16 m
//! raster its banks are drawn twenty-four cells apart, and a side creek of 30 m³/s (21 m wide) is carved there too.

use super::delaunay::{Dir, Graph, NONE};
use super::tree::Tree;
use crate::artifact::log2_class;
use crate::gf::Gf;
use crate::river::{channel_depth_mm, channel_width_mm};
use vd_recipe::bend::DIR_BITS;

/// ★ THE RIVERS' BENCH SWITCHES (ruling B338's R0, `docs/investigation/2026-12-01/rivers_design.md`): set once by a bench host
/// (the shard under `VD_BENCH_RIVERS`) before any fine solve. Never the product's: nought, every tile is today's.
static RIVERS_BENCH: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// ★ The water a channel carries is the RUNOFF (the rows' Turc–Pike runoff read over each point's area, the 8 km rivers entering
/// at the rim), never the rain the erosion reads (B51).
pub const RIVERS_RUNOFF: u32 = 1;
/// ★ The channels by the rivers' laws ([`channels_by_law`]: Parker's channel with Lamb & Venditti's bed at the seasons' formative
/// flow, the water at the mean flow's surface), where the solve is given the river laws (`fine::l2::solve_l2_rivers`).
pub const RIVERS_HYDRAULICS: u32 = 2;
/// ★ The bench's variant (B342, dropped by B343): the bank-limited threshold channel where the bed is weaker than a cohesive bank
/// (`hydraulics::channel_and_bed_banks`); the law is Parker's bed-limited channel (`hydraulics::channel_and_bed`).
pub const RIVERS_THRESHOLD: u32 = 4;
/// ★ The bench's control (B342): no backwater hold (each reach its own normal-flow channel to the mouth).
pub const RIVERS_NO_BACKWATER: u32 = 8;

/// Set the rivers' bench switches ([`RIVERS_BENCH`]).
pub fn set_rivers_bench(bits: u32) {
    RIVERS_BENCH.store(bits, std::sync::atomic::Ordering::Relaxed);
}

/// The rivers' bench switches ([`RIVERS_BENCH`]; nought the game's).
#[must_use]
pub fn rivers_bench() -> u32 {
    RIVERS_BENCH.load(std::sync::atomic::Ordering::Relaxed)
}

/// The parabolic section's greatest depth over its mean depth (a parabola's mean is two thirds of its greatest).
const PARABOLA_PEAK: f64 = 1.5;

/// The level's channels: each point whose link to its receiver is wider than the level's cell, with its half width and
/// greatest depth (metres), and each point's READERS — the channel points whose own reach holds it ([`reaches`]).
#[derive(Clone, Debug)]
pub struct Channels {
    pub on: Vec<bool>,
    /// Each point's link width (metres; nought with no receiver), wide or narrow.
    pub width: Vec<Gf>,
    pub half_w: Vec<Gf>,
    pub depth_max: Vec<Gf>,
    /// Point `v`'s readers are `reader[reader_start[v] .. reader_start[v + 1]]`, in the channel points' index order.
    pub reader_start: Vec<u32>,
    pub reader: Vec<u32>,
    /// ★ THE WATER'S SURFACE AT EACH CHANNEL POINT (B341, the rivers' laws: the mean flow's stage by gradually varied flow), metres
    /// on the level's heights; empty for today's carve, whose water stands at the bank's top.
    pub surface: Vec<Gf>,
    /// ★ EACH CHANNEL POINT'S RIVER (B341, the river list's facts): `None` off the channels, and everywhere for today's carve.
    pub law: Vec<Option<LawLink>>,
}

/// ★ A CHANNEL POINT'S RIVER BY THE RIVERS' LAWS (B338–B341): its bankfull channel, its thalweg and the mean flow's surface (metres
/// on the level's heights), the mean flow's mean speed, the bed's median grain and the flow's state through the year.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LawLink {
    pub width_m: f64,
    pub depth_m: f64,
    pub thalweg_m: f64,
    pub surface_m: f64,
    pub speed_m_s: f64,
    pub d50_m: f64,
    pub state: super::hydraulics::FlowState,
}

/// ★ THE LEVEL'S CHANNELS on the drainage `tree` with each point's discharge `q_m3_yr` (cubic metres a year of the
/// body's own year, the unit the rows' discharge class is written in), on a body of `gravity_mm_s2`, for a raster of
/// `cell_m` metres; `graph` gives the ring's steps.
#[must_use]
pub fn channels(
    tree: &Tree,
    graph: &Graph,
    q_m3_yr: &[Gf],
    gravity_mm_s2: u32,
    cell_m: Gf,
) -> Channels {
    let n = q_m3_yr.len();
    let (mut on, mut width, mut half_w, mut depth_max) = (
        vec![false; n],
        vec![Gf::ZERO; n],
        vec![Gf::ZERO; n],
        vec![Gf::ZERO; n],
    );
    let thousand = Gf::from_i64(1_000);
    for p in 0..n {
        if tree.recv[p] == NONE || q_m3_yr[p] <= Gf::ZERO {
            continue;
        }
        // The row's own class rule: mm·m² a year, two fraction bits.
        let mm = (q_m3_yr[p] * thousand).to_i64_floor().max(0) as u64;
        let class = log2_class(mm, 2);
        let w = Gf::from_i64(channel_width_mm(class, gravity_mm_s2)) / thousand;
        width[p] = w;
        if w >= cell_m {
            on[p] = true;
            half_w[p] = w * Gf::HALF;
            depth_max[p] = Gf::from_f64(PARABOLA_PEAK)
                * Gf::from_i64(channel_depth_mm(class, gravity_mm_s2))
                / thousand;
        }
    }
    let (reader_start, reader) = reaches(graph, &on, &half_w, cell_m);
    Channels {
        on,
        width,
        half_w,
        depth_max,
        reader_start,
        reader,
        surface: Vec::new(),
        law: Vec::new(),
    }
}

/// ★ EACH CHANNEL POINT'S REACH (2026-12-04): the points within its half width in cells, rounded down, and two more graph steps —
/// the ring one search once walked from every cell's triangle at the WIDEST channel's half width, which a 2 km river entering a lake's
/// backwater (a silt bed's width, 46 700 km² of drainage) made ~14 000 points a cell and stalled the 16 m solve for hours (MEASURED
/// on FINE_VERSION 20's shard: four solve threads, two and a half hours). Each channel point now reaches only its own; a point's
/// readers are the channel points whose reach holds it, as one list (`start`, `items`) in the channel points' index order.
fn reaches(graph: &Graph, on: &[bool], half_w: &[Gf], cell_m: Gf) -> (Vec<u32>, Vec<u32>) {
    let n = on.len();
    let mut pairs: Vec<(u32, u32)> = Vec::new();
    let mut stamp = vec![u32::MAX; n];
    let mut front: Vec<u32> = Vec::new();
    for p in (0..n).filter(|&p| on[p]) {
        let ring = (half_w[p] / cell_m).to_i64_floor().max(0) as usize + 2;
        stamp[p] = p as u32;
        pairs.push((p as u32, p as u32));
        front.clear();
        front.push(p as u32);
        for _ in 0..ring {
            let mut next = Vec::new();
            for &v in &front {
                for &m in graph.neighbours(v as usize) {
                    if stamp[m as usize] != p as u32 {
                        stamp[m as usize] = p as u32;
                        pairs.push((m, p as u32));
                        next.push(m);
                    }
                }
            }
            if next.is_empty() {
                break;
            }
            front = next;
        }
    }
    pairs.sort_unstable();
    let mut start = vec![0u32; n + 1];
    for &(v, _) in &pairs {
        start[v as usize + 1] += 1;
    }
    for v in 0..n {
        start[v + 1] += start[v];
    }
    (start, pairs.into_iter().map(|(_, p)| p).collect())
}

/// ★ THE LEVEL'S CHANNELS BY THE RIVERS' LAWS (rulings B338–B341; `super::hydraulics`): each point past the channel head
/// ([`super::l1::CHANNEL_HEAD_AREA_M2`] of drainage area) gets Parker's bankfull channel with Lamb & Venditti's bed at its
/// formative discharge `q_bf` (m³/s) and its link's slope; a channel at least a cell wide is carved (its parabola's greatest depth
/// [`PARABOLA_PEAK`] × the bankfull mean); every channel point's water stands at the mean flow `q_mean`'s surface, walked up the
/// tree from each mouth by gradually varied flow from its CONTROL — the standing water its receiver lies under (`control`: the sea's
/// or a lake's level, metres on the heights' datum), the backwater raising the mouth's water to that level; a mouth with none (a rim
/// exit) at its own normal stage; no channel stands under a standing water. `h` the level's heights (the bank's top), `area` each
/// point's drainage area (m²).
#[allow(
    clippy::too_many_arguments,
    reason = "the channels read the tree, the graph, the flows, the heights, the areas, the gravity and the cell"
)]
#[must_use]
pub fn channels_by_law(
    tree: &Tree,
    graph: &Graph,
    flows: &super::hydraulics::Flows,
    h: &[Gf],
    area: &[f64],
    control: &dyn Fn(usize) -> Option<f64>,
    inflow_slope: &[f64],
    gravity_mm_s2: u32,
    cell_m: Gf,
) -> Channels {
    use super::hydraulics::{Reach, channel_and_bed, flow_state, mean_stage, section, surface_up};
    let (q_bf, q_mean) = (&flows.peak, &flows.mean);
    let n = h.len();
    let g = f64::from(gravity_mm_s2) / 1_000.0;
    let (mut on, mut width, mut half_w, mut depth_max) = (
        vec![false; n],
        vec![Gf::ZERO; n],
        vec![Gf::ZERO; n],
        vec![Gf::ZERO; n],
    );
    let mut surface = h.to_vec();
    let mut reach: Vec<Option<(Reach, f64)>> = vec![None; n];
    let slopes = super::hydraulics::reach_slopes(tree, h, q_bf);
    let bench = rivers_bench();
    let law = if bench & RIVERS_THRESHOLD != 0 {
        super::hydraulics::channel_and_bed_banks
    } else {
        channel_and_bed
    };
    // ★ THE STANDING WATER EACH POINT'S RIVER REACHES (downstream first): the level of the first point under its control.
    let mut reaches_water: Vec<Option<f64>> = vec![None; n];
    for &p in &tree.order {
        let p = p as usize;
        let r = tree.recv[p];
        if r == NONE {
            continue;
        }
        let r = r as usize;
        reaches_water[p] = match control(r) {
            Some(level) if h[r].to_f64() <= level => Some(level),
            _ => reaches_water[r],
        };
    }
    // Each point's largest donor with a channel (upstream first, so a donor is settled before its receiver).
    let mut main: Vec<u32> = vec![NONE; n];
    // Each point's donors' formative flow (what reaches it from inside the domain), so a rim river's share is the rest.
    let mut donors_q: Vec<f64> = vec![0.0; n];
    for &p in tree.order.iter().rev() {
        let p = p as usize;
        let r = tree.recv[p];
        if r == NONE || area[p] < super::l1::CHANNEL_HEAD_AREA_M2 || q_bf[p] <= 0.0 {
            continue;
        }
        let link = tree.link[p].to_f64();
        let slope = slopes[p];
        // A river ends where it enters standing water: a point under the sea's or a lake's level is that water's floor (the
        // drowned basin's tree runs on under it), never a channel.
        let submerged = control(p).is_some_and(|level| h[p].to_f64() <= level);
        if link <= 0.0 || slope <= 0.0 || submerged {
            continue;
        }
        let Some((mut channel, mut bed)) = law(q_bf[p], slope, g) else {
            continue;
        };
        // ★ THE BACKWATER HOLD (B342; Lamb et al. 2012, Nittrouer et al. 2012, Chatanantavet et al. 2012, the sources' pass 5): where
        // the normal-flow bed would lie under the standing water the river reaches, the reach is in that water's backwater — no law sets
        // a channel from its local slope there; the river keeps its last normal-flow reach's channel and bed (the largest donor's,
        // itself held where it is in backwater too) and its water is the backwater's surface (gradually varied flow from the control).
        let in_backwater = reaches_water[p]
            .is_some_and(|level| h[p].to_f64() - PARABOLA_PEAK * channel.depth_m < level);
        if in_backwater && bench & RIVERS_NO_BACKWATER == 0 {
            // The upstream reach: the largest donor inside the domain, or — where a river entering at the rim brings more — that
            // river's own reach outside (its link's slope, the coarser level's).
            let donor = (main[p] != NONE).then(|| reach[main[p] as usize]).flatten();
            let entering = q_bf[p] - donors_q[p];
            let rim = (inflow_slope.get(p).copied().unwrap_or(0.0) > 0.0
                && donor.is_none_or(|_| entering > q_bf[main[p] as usize]))
            .then(|| law(q_bf[p], inflow_slope[p], g))
            .flatten();
            if let Some(up) = rim {
                (channel, bed) = up;
            } else if let Some((up, _)) = donor {
                (channel, bed) = (up.channel, up.bed);
            }
        }
        let w = Gf::from_f64(channel.width_m);
        width[p] = w;
        let peak = Gf::from_f64(PARABOLA_PEAK * channel.depth_m);
        if w >= cell_m {
            on[p] = true;
            half_w[p] = w * Gf::HALF;
            depth_max[p] = peak;
        }
        reach[p] = Some((
            Reach {
                thalweg_m: (h[p] - peak).to_f64(),
                q_m3_s: q_mean[p],
                channel,
                bed,
                link_m: link,
            },
            slope,
        ));
        if main[r as usize] == NONE || q_bf[p] > q_bf[main[r as usize] as usize] {
            main[r as usize] = p as u32;
        }
        donors_q[r as usize] += q_bf[p];
    }
    // The water's surface up the tree (downstream first): from its receiver's surface, a mouth at its own normal stage.
    let mut walked = vec![false; n];
    for &p in &tree.order {
        let p = p as usize;
        let Some((up, slope)) = reach[p] else {
            continue;
        };
        let r = tree.recv[p] as usize;
        let ws = match reach.get(r).copied().flatten() {
            Some((down, _)) if walked[r] => surface_up(surface[r].to_f64(), down, up, slope, g),
            _ => {
                let normal = up.thalweg_m
                    + mean_stage(up.q_m3_s, slope, up.channel, up.bed, g)
                        .map_or(0.0, |s| s.thalweg_m);
                // The backwater of the standing water the mouth enters (its level over the normal stage), else the normal stage.
                match (tree.recv[p] != NONE).then(|| control(r)).flatten() {
                    Some(level) if level > normal => level,
                    _ => normal,
                }
            }
        };
        surface[p] = Gf::from_f64(ws).lesser(h[p]);
        walked[p] = true;
    }
    // Each channel point's river: its water's depth over the thalweg carries the mean flow at the section's mean speed.
    let law: Vec<Option<LawLink>> = (0..n)
        .map(|p| {
            let (r, slope) = reach[p]?;
            let surface_m = surface[p].to_f64();
            let (_, area) = section(r.channel, surface_m - r.thalweg_m);
            Some(LawLink {
                width_m: r.channel.width_m,
                depth_m: r.channel.depth_m,
                thalweg_m: r.thalweg_m,
                surface_m,
                speed_m_s: if area > 0.0 { q_mean[p] / area } else { 0.0 },
                d50_m: r.bed.d50_m,
                state: flow_state(
                    q_bf[p],
                    flows.least[p],
                    flows.soil_m[p],
                    cell_m.to_f64(),
                    slope,
                ),
            })
        })
        .collect();
    let (reader_start, reader) = reaches(graph, &on, &half_w, cell_m);
    Channels {
        on,
        width,
        half_w,
        depth_max,
        reader_start,
        reader,
        surface,
        law,
    }
}

/// A direction in metres on a sphere of radius `r_m`.
fn metres(d: &Dir, r_m: Gf) -> [Gf; 3] {
    let s = r_m / Gf::from_f64((1u64 << DIR_BITS) as f64);
    [
        Gf::from_i64(d[0].raw()) * s,
        Gf::from_i64(d[1].raw()) * s,
        Gf::from_i64(d[2].raw()) * s,
    ]
}

/// One raster cell's carve: its height, the bank of the carved channel that holds it (the river's water level), and the
/// SHARE of the cell the narrower rivers through it cover (their width over the cell's, the widest one; a tint, never
/// geometry, §3.5 item 3).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Carve {
    pub z: Gf,
    pub bank: Option<Gf>,
    pub share: Gf,
}

/// ★ ONE RASTER CELL'S CARVE: the cell at `cell` (its direction) whose height `z` came from the triangle `tri` on a raster
/// of `cell_m` metres; the channel links whose reach holds a corner of the triangle are read ([`reaches`]), and the nearest one (by its
/// distance over its half width) whose section holds the cell lowers it to its bed `bank − depth_max·(1 − (s/half_w)²)`
/// (never raising it) and gives its water the bank's height; the triangle's own corners' narrower links that pass within
/// half a cell of its centre give the cell their share.
#[allow(
    clippy::too_many_arguments,
    reason = "a cell's carve reads the level's channels, its points, tree and heights, and the cell itself"
)]
#[must_use]
pub fn carve_cell(
    ch: &Channels,
    dirs: &[Dir],
    tree: &Tree,
    h: &[Gf],
    r_m: Gf,
    tri: [u32; 3],
    cell: &Dir,
    z: Gf,
    cell_m: Gf,
) -> Carve {
    let c = metres(cell, r_m);
    // The narrower rivers' share, from the triangle's own corners.
    let mut share = Gf::ZERO;
    for &v in &tri {
        let p = v as usize;
        if ch.on[p] || ch.width[p] <= Gf::ZERO {
            continue;
        }
        let r = tree.recv[p] as usize;
        let (s, _) = to_link(&c, &metres(&dirs[p], r_m), &metres(&dirs[r], r_m));
        if s <= cell_m * Gf::HALF {
            share = share.greater(ch.width[p] / cell_m);
        }
    }
    let readers = |v: u32| {
        &ch.reader[ch.reader_start[v as usize] as usize..ch.reader_start[v as usize + 1] as usize]
    };
    if tri.iter().all(|&v| readers(v).is_empty()) {
        return Carve {
            z,
            bank: None,
            share,
        };
    }
    // The channel points whose reach holds a corner of the triangle, each once, in their index order (the first of equal ratio
    // wins).
    let mut seen: Vec<u32> = tri
        .iter()
        .flat_map(|&v| readers(v).iter().copied())
        .collect();
    seen.sort_unstable();
    seen.dedup();
    let mut best: Option<(Gf, Gf, Gf)> = None;
    for &p in &seen {
        let p = p as usize;
        if !ch.on[p] {
            continue;
        }
        let r = tree.recv[p] as usize;
        let (s, t) = to_link(&c, &metres(&dirs[p], r_m), &metres(&dirs[r], r_m));
        if s > ch.half_w[p] {
            continue;
        }
        let ratio = s / ch.half_w[p];
        let bank = h[p] + (h[r] - h[p]) * t;
        let bed = bank - ch.depth_max[p] * (Gf::ONE - ratio * ratio);
        // The water: the bank's top (today's), or the mean flow's surface where the rivers' laws state one (B341).
        let water = if ch.surface.is_empty() {
            bank
        } else {
            ch.surface[p] + (ch.surface[r] - ch.surface[p]) * t
        };
        if best.is_none_or(|(k, _, _)| ratio < k) {
            best = Some((ratio, water, bed));
        }
    }
    match best {
        Some((_, bank, bed)) => Carve {
            z: z.lesser(bed),
            bank: Some(bank),
            share,
        },
        None => Carve {
            z,
            bank: None,
            share,
        },
    }
}

/// A point's distance (metres) to the segment `a → b`, and where along it the nearest place stands (0 at `a`, 1 at `b`).
fn to_link(c: &[Gf; 3], a: &[Gf; 3], b: &[Gf; 3]) -> (Gf, Gf) {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let len2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    let t = if len2 > Gf::ZERO {
        ((ac[0] * ab[0] + ac[1] * ab[1] + ac[2] * ab[2]) / len2).clamp(Gf::ZERO, Gf::ONE)
    } else {
        Gf::ZERO
    };
    let off = [ac[0] - ab[0] * t, ac[1] - ab[1] * t, ac[2] - ab[2] * t];
    (
        (off[0] * off[0] + off[1] * off[1] + off[2] * off[2]).sqrt(),
        t,
    )
}
