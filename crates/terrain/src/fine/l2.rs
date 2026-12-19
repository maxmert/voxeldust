//! ★ THE 16 m LEVEL'S SOLVE (rulings B95, B96, B97; the way-in design revision 4 §3.2–§3.4, build step B3).
//!
//! A 16 m TILE is one macro node of a face; its DOMAIN adds a buffer of a quarter node each side (2 km on the home planet,
//! the measured seam rule). It REFINES the drawn 128 m ground — the finished 128 m tiles a host holds
//! ([`FineBook`]) — and never contradicts it:
//!
//! 1. **The 128 m flow.** Over the node and [`FLOW_NODES`] each side, the 128 m points stand at the drawn ground; their
//!    flow tree and water (the rain and the 8 km rivers entering, as the 128 m domain's) give each 128 m link its water,
//!    and the same joint law read backwards gives each node its RATE — `U = K·Q·S^n` over the node's links under the
//!    threshold, the median — the rate at which the drawn ground is in balance (ruling B95: on all land, where the
//!    macro world's present rise is nought on still land and would draw it flat).
//! 2. **The rim.** A 128 m link that crosses the domain's rim is its exit (outward, an outlet on the drawn ground along
//!    the link) or its inflow (inward, its water handed to the point nearest the crossing), so two neighbours' valleys
//!    leave the same way; the sea's points are outlets on their own ground.
//! 3. **The steady form is the 128 m level's own law** (ruling B97, B80's method): each 16 m point over its one steepest
//!    lower neighbour by the joint law's slope `(U/(K·Q))^(1/n)` for its rate and the water the tree brings it, never
//!    steeper than the threshold tan 35° ([`TAN_REPOSE`], Burbank et al. 1996); the drainage built again from each pass's
//!    heights, each point moving half way to the new form from the second pass (the 128 m level's half step, B92); the
//!    passes stop when no 128 m cell's mean moves more than [`STEADY_SETTLE_M`] (the settle law, B39), within the 128 m
//!    level's own bound.
//! 4. **Today's ground plus the law's detail** (ruling B96): the 16 m ground is today's drawn 128 m ground plus the law's
//!    raster less its own 128 m version — the box means over each 128 m cell read back by the same Catmull-Rom — so the law
//!    adds only what lies under 128 m.
//!
//! MEASURED (B97, the bench against Earth's 1 m lidar read at 16 m): the mountain tile beside hull 19 18.4 / 1.61 /
//! 0.046 % of its 16 m links over 35° / 45° / 63° (the San Gabriel Mountains 17.6 / 2.80 / 0.069 %), hull 17's hills
//! 5.47 / 0.096 / 0.0003 % (the Oregon Coast Range 6.6 / 0.065 / 0 %). The form B96 first built — the creep (Roering et
//! al. 2007) at the dry world's slow rate, `S_c` 1.25, channel points pinned under the 128 m channels — sank the law's
//! ground hundreds of metres under today's on steep ground, and the pinned channels stood as walls (7.09 % over 63°).
//!
//! **Example.** The 16 m tile under hull 17 on the home planet's day-side hills: about 560 000 points over 12.3 km, the
//! 128 m flow over 57 km around it, the steady form on the 16 m points, then 640 × 640 heights in quarter metres — the
//! tile and half its buffer, today's ground plus the law's small valleys — the same on any host.

use super::delaunay::NONE;
use super::l1::{Domain, L1_RUNG, U0_LAND, cells_per_node_shift, domain_nodes};
use super::points::CellId;
use super::read::FineBook;
use super::refine::{Coarse, Setup, drawn, median, metres, raster_carved, setup, steady};
use super::tree::{accumulate, tree};
use crate::artifact::Artifact;
use crate::body::{BodyDefinition, TAN_REPOSE};
use crate::gf::Gf;
use crate::macro_lattice::MacroLattice;
use crate::solve::{JOINT_K_LP, JOINT_N};
use vd_seed::bend::Face;

/// The level's rung (the rung-4 cell: 16 m on the home planet).
pub const L2_RUNG: u8 = 4;
/// The buffer each side, as a shift of the node: a quarter node (2 km on the home planet; B0 step 2b measured one node's
/// eighth let a cut run along a valley the halves placed apart).
pub const BUFFER_SHIFT: u32 = 2;
/// The 128 m flow's region: the node and this many nodes each side (the Gaussian read of the rates reaches 2.45 nodes, so
/// every 128 m point the domain reads stands in it whole).
pub const FLOW_NODES: i32 = 3;
/// ★ THE STEADY FORM'S END (ruling B97, the settle law of B92/B93 one level down): the passes stop when no 128 m cell's mean
/// moves more than [`STEADY_SETTLE_M`] metres, within the 128 m level's own bound — a bound that only guarantees an end.
pub const STEADY_BOUND: usize = super::l1::FINE_ROUND_BOUND;
pub const STEADY_SETTLE_M: f64 = 1.0;
/// The Gaussian that reads each 16 m point's rate and rain from the 128 m points around it, in 128 m spacings, and its
/// reach in widths (the 128 m level's own read; [`super::refine`] holds the one value).
pub const READ_SIGMA: f64 = super::refine::READ_SIGMA;
pub const READ_REACH: f64 = super::refine::READ_REACH;

/// A solved 16 m tile: the tile and half its buffer as `side × side` heights in quarter metres over the sea (rows of the
/// face's chart from its north-west corner), and the readings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct L2Tile {
    pub side: usize,
    pub quarters: Vec<i32>,
    pub points: usize,
    /// The steady form's passes.
    pub passes: usize,
    /// The law's detail added to today's ground: the median and the largest size, in centimetres.
    pub detail_cm: [i64; 2],
    /// ★ THE WATER MAP under [`super::l1::OutletRule::StandingWater`] (slice W2): each raster cell's water level in quarter
    /// metres over the sea, [`super::water::DRY`] where none (every cell under today's rule).
    pub water: Vec<i32>,
    /// Each raster cell's share of the narrower rivers through it, in 255ths ([`super::carve::Carve::share`]).
    pub river_share: Vec<u8>,
    /// ★ THE SOLVE'S RIVER LIST (B341 step 2): every channel link of the domain by the rivers' laws; empty for today's carve.
    pub links: Vec<super::river_list::ListLink>,
}

/// ★ THE 128 m FLOW around the node `(ni, nj)` of `face`: the domain over the node and [`FLOW_NODES`] each side, its
/// points at the drawn ground, the tree, the water through each point, each point's rate and rain. `None` where a
/// finished 128 m tile it reads is not held.
pub(crate) struct Flow {
    pub d: Domain,
    pub h: Vec<Gf>,
    pub recv: Vec<u32>,
    pub q: Vec<Gf>,
    pub rate: Vec<Gf>,
    pub rain: Vec<Gf>,
    /// The runoff over each point's area and the runoff its link carries (the rivers' bench, B338 R0).
    pub runoff: Vec<Gf>,
    pub q_runoff: Vec<Gf>,
    pub pos: Vec<[Gf; 3]>,
}

fn flow(
    body: &BodyDefinition,
    lattice: &MacroLattice,
    artifact: &Artifact,
    book: &FineBook,
    face: Face,
    (ni, nj): (i32, i32),
) -> Option<Flow> {
    let d = domain_nodes(
        body,
        lattice,
        artifact,
        L1_RUNG,
        face,
        (ni - FLOW_NODES, nj - FLOW_NODES),
        2 * FLOW_NODES + 1,
    )?;
    let sea = Gf::from_i32(i32::from(artifact.sea_m));
    let r_m = Gf::from_f64(body.radius_m());
    let mut h = Vec::with_capacity(d.dirs.len());
    for (p, c) in d.cells.iter().enumerate() {
        let z = drawn(book, c, L1_RUNG, sea)?;
        h.push(if d.outlet[p] { z.lesser(d.base[p]) } else { z });
    }
    let t = tree(&h, &d.outlet, &d.graph, &d.geom.len);
    let q = accumulate(&t, &d.water);
    let q_runoff = accumulate(&t, &d.runoff);
    // THE RATE: the joint law read backwards over each node's links under the threshold, the median a node.
    let (k, n, tan) = (
        Gf::from_f64(JOINT_K_LP),
        Gf::from_f64(JOINT_N),
        Gf::from_f64(TAN_REPOSE),
    );
    let read_back_k = super::refine::hillslope_bench() & super::refine::HILLSLOPE_READ_BACK_K != 0;
    let mut samples: Vec<Vec<Gf>> = vec![Vec::new(); d.nodes.len()];
    for c in 0..h.len() {
        let r = t.recv[c];
        if d.outlet[c] || r == NONE {
            continue;
        }
        let s = (h[c] - h[r as usize]) / t.link[c];
        if s > Gf::ZERO && s < tan && q[c] > Gf::ZERO {
            // ★ THE HILLSLOPE BENCH (B253): the link's own bed erodibility read back with it — the rate the 128 m form was
            // solved with — so the 16 m form's division by its point's erodibility counts it once.
            let bed = if read_back_k {
                d.beds.erodibility_on(h[c], d.ground(c))
            } else {
                Gf::ONE
            };
            samples[d.pnode[c] as usize].push(k * bed * q[c] * s.powf_fine(n));
        }
    }
    let overall =
        median(samples.iter().flatten().copied().collect()).unwrap_or(Gf::from_f64(U0_LAND));
    let node_rate: Vec<Gf> = samples
        .into_iter()
        .map(|v| median(v).unwrap_or(overall))
        .collect();
    // Each read node's rate (a node outside the region the region's own median), then each point's by the Gaussian of
    // the logarithms (the 128 m level's own read).
    let mut ref_rate = vec![overall.ln_fine(); d.refs.len()];
    for (k, &r) in d.node_ref.iter().enumerate() {
        if (r as usize) < ref_rate.len() {
            ref_rate[r as usize] = node_rate[k].ln_fine();
        }
    }
    let mut rate = Vec::with_capacity(h.len());
    let mut rain = Vec::with_capacity(h.len());
    for p in 0..h.len() {
        let mut l = Gf::ZERO;
        for w in d.wstart[p] as usize..d.wstart[p + 1] as usize {
            l += d.wval[w] * ref_rate[d.wnode[w] as usize];
        }
        rate.push(l.exp_fine());
        rain.push(d.water[p] / d.geom.area[p]);
    }
    let runoff = (0..h.len()).map(|p| d.runoff[p] / d.geom.area[p]).collect();
    let pos = d.dirs.iter().map(|x| metres(x, r_m)).collect();
    Some(Flow {
        recv: t.recv,
        d,
        h,
        q,
        rate,
        rain,
        runoff,
        q_runoff,
        pos,
    })
}

/// ★ (A bench's, the sub-cell law of ruling B414: `docs/investigation/2026-12-19/subcell_canopy_sources.md` §1.1 and §4 B1) EACH
/// 128 m CELL OF THE 128 m TILE `key`: the joint law's rate read back over the drawn 128 m links as the 16 m solve reads it
/// ([`flow`]'s, m a body year), its bed's erodibility at its drawn height and its rain (m a body year) — `[rate, k, rain]`, row by
/// row over the tile's cells; `None` for a cell no flow point stands in. `book` the 128 m level's; `None` where a flow cannot be
/// built (a finished 128 m tile it reads is not held). Four flows, one a quarter of the tile's 8 × 8 nodes, each cell read from
/// its own quarter's (every node within two of its flow's centre, the flow reaching [`FLOW_NODES`]).
#[must_use]
pub fn subcell_inputs(
    body: &BodyDefinition,
    lattice: &MacroLattice,
    artifact: &Artifact,
    book: &FineBook,
    key: super::l1::TileKey,
) -> Option<Vec<Option<[f64; 3]>>> {
    let per = 1i32 << super::level::FineLevel::L1.tile_nodes_shift();
    let half = per >> 1;
    let side = book.side() as i32;
    // (A node's cells along a side as a shift: the tile's side and its nodes are powers of two.)
    let node_shift = (side as u32).trailing_zeros() - super::level::FineLevel::L1.tile_nodes_shift();
    let mut out = vec![None; (side * side) as usize];
    for (qa, qb) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
        let (ni, nj) = (key.tx * per + qa * half + (half >> 1), key.ty * per + qb * half + (half >> 1));
        let f = flow(body, lattice, artifact, book, key.face, (ni, nj))?;
        for (p, c) in f.d.cells.iter().enumerate() {
            if c.face != key.face.index() {
                continue;
            }
            let (x, y) = (c.i - key.tx * side, c.j - key.ty * side);
            if x < 0 || y < 0 || x >= side || y >= side {
                continue;
            }
            // (The cell's quarter: its node's place in the tile.)
            let (na, nb) = (x >> node_shift, y >> node_shift);
            if (na >= half) != (qa == 1) || (nb >= half) != (qb == 1) {
                continue;
            }
            let slot = &mut out[(y * side + x) as usize];
            if slot.is_none() {
                let k = f.d.beds.erodibility_on(f.h[p], f.d.ground(p)).to_f64();
                *slot = Some([f.rate[p].to_f64(), k, f.rain[p].to_f64()]);
            }
        }
    }
    Some(out)
}

/// ★ THE 16 m DOMAIN of the node `key` under the 128 m flow: the flow over the node and [`FLOW_NODES`] each side, and the
/// 16 m points of the node and its buffer set up by [`super::refine::setup`] (the graph, the drawn 128 m ground, the read,
/// the rim). The 16 m tile solves on it; the 4 m level's 16 m flow record ([`super::l3`]) is built on it too.
pub(crate) struct L2Domain {
    pub f1: Flow,
    pub s: Setup,
    pub n4: i32,
    pub down: u32,
    pub shift4: u32,
    pub buf: i32,
    pub sea: Gf,
}

/// The 16 m domain of `key`; `None` where the rung's cells do not nest in the nodes by a power of two, a finished 128 m
/// tile it reads is not held, or a domain cannot be built.
pub(crate) fn l2_domain(
    body: &BodyDefinition,
    lattice: &MacroLattice,
    artifact: &Artifact,
    book: &FineBook,
    key: super::l1::TileKey,
) -> Option<L2Domain> {
    l2_domain_buffered(body, lattice, artifact, book, key, BUFFER_SHIFT)
}

/// [`l2_domain`] with the buffer `node >> buffer_shift` each side (ruling B231's bench: the level's own is
/// [`BUFFER_SHIFT`]).
pub(crate) fn l2_domain_buffered(
    body: &BodyDefinition,
    lattice: &MacroLattice,
    artifact: &Artifact,
    book: &FineBook,
    key: super::l1::TileKey,
    buffer_shift: u32,
) -> Option<L2Domain> {
    let (face, ni, nj) = (key.face, key.tx, key.ty);
    let f1 = flow(body, lattice, artifact, book, face, (ni, nj))?;
    let sea = Gf::from_i32(i32::from(artifact.sea_m));
    let r_m = Gf::from_f64(body.radius_m());
    let (n4, n7) = (
        body.ladder().cells_per_edge(L2_RUNG) as i32,
        body.ladder().cells_per_edge(L1_RUNG) as i32,
    );
    let shift4 = cells_per_node_shift(body, lattice, L2_RUNG)?;
    let shift7 = cells_per_node_shift(body, lattice, L1_RUNG)?;
    let down = shift4.checked_sub(shift7)?;
    let node4 = 1i32 << shift4;
    let buf = node4 >> buffer_shift;
    let (fi0, fj0) = ((ni - FLOW_NODES) << shift7, (nj - FLOW_NODES) << shift7);
    let fside = (2 * FLOW_NODES + 1) << shift7;
    let coarse = Coarse {
        cells: &f1.d.cells,
        outlet: &f1.d.outlet,
        h: &f1.h,
        recv: &f1.recv,
        q: &f1.q,
        rate: &f1.rate,
        rain: &f1.rain,
        runoff: Some((&f1.runoff, &f1.q_runoff)),
        pos: &f1.pos,
        rect: (fi0, fj0, fside),
        n: n7,
        spacing: Gf::from_f64(lattice.node_m() / f64::from(1u32 << shift7)),
    };
    let drawn_at = |c: &CellId| drawn(book, c, L2_RUNG, sea);
    let s = setup(
        body.seed(),
        r_m,
        face,
        L2_RUNG,
        n4,
        down,
        ((ni << shift4) - buf, (nj << shift4) - buf, node4 + 2 * buf),
        &coarse,
        &drawn_at,
    )?;
    Some(L2Domain {
        f1,
        s,
        n4,
        down,
        shift4,
        buf,
        sea,
    })
}

/// ★ THE 16 m TILE `key` — one macro node: the node `(key.tx, key.ty)` of `key.face` — refining the finished 128 m tiles
/// of `book` by [`super::refine`]: the domain under the 128 m flow, the steady form, the raster in B96's form. `None` where
/// the rung's cells do not nest in the nodes by a power of two, a finished 128 m tile it reads is not held, or a domain
/// cannot be built.
#[must_use]
pub fn solve_l2(
    body: &BodyDefinition,
    lattice: &MacroLattice,
    artifact: &Artifact,
    book: &FineBook,
    key: super::l1::TileKey,
) -> Option<L2Tile> {
    solve_l2_with(
        body,
        lattice,
        artifact,
        book,
        key,
        super::l1::OutletRule::Today,
    )
}

/// [`solve_l2`] under the outlet `rule` (slice W2): under [`super::l1::OutletRule::StandingWater`] (the bench until the
/// world move) the settled drainage's channels are carved in the law's raster ([`super::carve`]) and the raster's water
/// map made ([`super::water::raster_water`]) — each 16 m cell's water identity the 128 m water at its place (the book's
/// held water, [`FineBook::water`]), the connection searched again on the 16 m ground, the 16 m channels' banks beside it.
#[must_use]
pub fn solve_l2_with(
    body: &BodyDefinition,
    lattice: &MacroLattice,
    artifact: &Artifact,
    book: &FineBook,
    key: super::l1::TileKey,
    rule: super::l1::OutletRule,
) -> Option<L2Tile> {
    // ★ EACH POINT ERODES AS ITS OWN BED, THE HARD BEDS STAND AT THEIR OWN HOLD, AND THE ROCK LAW (rulings B202, B206, B211):
    // the game's solve reads the bed at every point's height; a hard bed over a soft one in a flat-lying stack stands at
    // Perne's slope under the rock mass's critical slope (`cliff_carve_design.md` §R.10); every link at its rock family's
    // failure-cycle slope and every point under its family's envelope (`hylands_port_sources.md`).
    let mut beds = super::refine::BedLaw::new(body, artifact.sea_m);
    beds.rock_by_kind = true;
    solve_l2_beds(body, lattice, artifact, book, key, rule, Some(&beds))
}

/// [`solve_l2_with`] with the beds stated: `None` erodes every point as its node's province (generator 28's 16 m form, the
/// bench's "today").
#[must_use]
pub fn solve_l2_beds(
    body: &BodyDefinition,
    lattice: &MacroLattice,
    artifact: &Artifact,
    book: &FineBook,
    key: super::l1::TileKey,
    rule: super::l1::OutletRule,
    beds: Option<&super::refine::BedLaw>,
) -> Option<L2Tile> {
    solve_l2_traced(body, lattice, artifact, book, key, rule, beds, None)
}

/// ★ [`solve_l2_beds`] ON THE BENCH (ruling B229): the steady form under the bench's switches, each pass read into
/// `bench` ([`super::refine::SteadyBench`]); `None` is the game's solve, byte for byte.
#[allow(
    clippy::too_many_arguments,
    reason = "the 16 m solve's own inputs and the bench's switches"
)]
#[must_use]
pub fn solve_l2_traced(
    body: &BodyDefinition,
    lattice: &MacroLattice,
    artifact: &Artifact,
    book: &FineBook,
    key: super::l1::TileKey,
    rule: super::l1::OutletRule,
    beds: Option<&super::refine::BedLaw>,
    bench: Option<&mut super::refine::SteadyBench>,
) -> Option<L2Tile> {
    solve_l2_rivers(body, lattice, artifact, book, key, rule, beds, bench, None)
}

/// ★ [`solve_l2_traced`] GIVEN THE RIVERS' LAWS (rulings B338–B341): under [`super::carve::RIVERS_HYDRAULICS`] the carve's channels
/// are the rivers' laws' ([`super::carve::channels_by_law`]) at the seasons' formative and mean flows; `None`, or the switch off,
/// is [`solve_l2_traced`] byte for byte.
#[allow(
    clippy::too_many_arguments,
    reason = "the 16 m solve's own inputs, the bench's switches and the rivers' laws"
)]
#[must_use]
pub fn solve_l2_rivers(
    body: &BodyDefinition,
    lattice: &MacroLattice,
    artifact: &Artifact,
    book: &FineBook,
    key: super::l1::TileKey,
    rule: super::l1::OutletRule,
    beds: Option<&super::refine::BedLaw>,
    mut bench: Option<&mut super::refine::SteadyBench>,
    rivers: Option<&super::hydraulics::RiverLaws<'_>>,
) -> Option<L2Tile> {
    let buffer_shift = bench
        .as_ref()
        .and_then(|b| (b.buffer_shift > 0).then_some(b.buffer_shift))
        .unwrap_or(BUFFER_SHIFT);
    let d = l2_domain_buffered(body, lattice, artifact, book, key, buffer_shift)?;
    if let Some(b) = bench.as_deref_mut()
        && b.refine_coarse
    {
        b.coarse_recv = Some(d.f1.recv.clone());
    }
    // ★ EACH POINT'S ROCK (the world move's S3, B229 item 1): its own column from the world's rock record by the outcrop rule
    // (`super::rock`); a world stored without the record reads each point's own 8 km node's province, as before.
    let grounds = match beds
        .and_then(|_| super::rock::point_columns(body, lattice, artifact, L2_RUNG, &d.s.cells))
    {
        Some(columns) => super::refine::Grounds::Columns(columns),
        None => super::refine::Grounds::Provinces(
            d.s.cells
                .iter()
                .map(|c| {
                    let (ni, nj) = lattice.node_of_cell(L2_RUNG, c.i, c.j);
                    Face::from_index(c.face)
                        .map(|face| lattice.index(face, ni, nj))
                        .and_then(|node| artifact.rows.get(node as usize))
                        .and_then(|row| crate::strata::Province::from_code(row.province))
                        .unwrap_or(crate::strata::DEFAULT_PROVINCE)
                })
                .collect(),
        ),
    };
    let (h, passes, _) = steady(
        &d.s,
        d.f1.h.len(),
        Gf::from_f64(TAN_REPOSE),
        Gf::from_f64(STEADY_SETTLE_M),
        STEADY_BOUND,
        None,
        beds.map(|b| (b, &grounds)),
        bench.as_deref_mut(),
    );
    // THE RASTER: the tile and half its buffer, cell centres at rung 4.
    let node4 = 1i32 << d.shift4;
    // The raster: the tile and half the level's own buffer (a bench's wider solve buffer keeps the level's raster).
    let half = (node4 >> BUFFER_SHIFT) >> 1;
    let rside = node4 + 2 * half;
    let sea = d.sea;
    let drawn_at = |c: &CellId| drawn(book, c, L2_RUNG, sea);
    let wet_rule = rule != super::l1::OutletRule::Today;
    // THE CARVE (the standing-water rule only): the channels of the settled drainage, read in the law's raster.
    let t = tree(&h, &d.s.outlet, &d.s.graph, &d.s.geom.len);
    // ★ THE WATER A CHANNEL CARRIES (the rivers' bench, B338 R0): the runoff under `RIVERS_RUNOFF`, else the rain (today's).
    let runoff = super::carve::rivers_bench() & super::carve::RIVERS_RUNOFF != 0;
    let q = accumulate(
        &t,
        if runoff && !d.s.runoff.is_empty() {
            &d.s.runoff
        } else {
            &d.s.water
        },
    );
    let cell_m = Gf::from_i64(1i64 << L2_RUNG);
    let by_law = super::carve::rivers_bench() & super::carve::RIVERS_HYDRAULICS != 0;
    let ch = match rivers.filter(|_| by_law) {
        // ★ THE RIVERS' LAWS (B338–B341): the seasons' formative and mean flows of the runoff, the channels and their water.
        Some(laws) => {
            let own = if d.s.runoff.is_empty() {
                &d.s.water
            } else {
                &d.s.runoff
            };
            let node_of = |p: usize| {
                let c = d.s.cells[p];
                let (ni, nj) = lattice.node_of_cell(L2_RUNG, c.i, c.j);
                Face::from_index(c.face).map(|f| lattice.index(f, ni, nj))
            };
            let flows = super::hydraulics::seasonal_flows(&t, own, &node_of, laws);
            let area = super::hydraulics::drainage_area(&t, &d.s.geom.area, &d.s.water, &d.s.rain);
            // A mouth's control: the 128 m level's standing water whole at its receiver's cell (the sea's or a lake's level).
            let control = |p: usize| {
                let c = d.s.cells[p];
                let f = Face::from_index(c.face)?;
                match book.water(f, L1_RUNG, L2_RUNG, c.i, c.j) {
                    super::read::FineWater::Held { level, wet } if wet == super::tile::WET_FULL => {
                        Some(f64::from(level) / 4.0)
                    }
                    _ => None,
                }
            };
            super::carve::channels_by_law(
                &t,
                &d.s.graph,
                &flows,
                &h,
                &area,
                &control,
                &d.s.inflow_slope,
                body.facts().gravity_mm_s2,
                cell_m,
            )
        }
        None => super::carve::channels(&t, &d.s.graph, &q, body.facts().gravity_mm_s2, cell_m),
    };
    let links = super::river_list::of_channels(&ch.law, &t.recv, &d.s.cells, &d.s.ks);
    // ★ THE BENCH'S LINKS (B337, the rivers' design): every link of the carve's drainage, for the channel list's size.
    if let Some(b) = bench
        && b.want_links
    {
        let own = if runoff && !d.s.runoff.is_empty() {
            &d.s.runoff
        } else {
            &d.s.water
        };
        b.order = t.order.clone();
        b.links = (0..t.recv.len())
            .filter(|&p| t.recv[p] != NONE)
            .map(|p| super::refine::BenchLink {
                point: p as u32,
                recv: t.recv[p],
                cell: d.s.cells[p],
                q_m3_yr: q[p].to_f64(),
                width_m: ch.width[p].to_f64(),
                link_m: t.link[p].to_f64(),
                bank_m: h[p].to_f64(),
                own_m3_yr: own[p].to_f64(),
                area_m2: d.s.geom.area[p].to_f64(),
            })
            .collect();
    }
    let r_m = Gf::from_f64(body.radius_m());
    let carve_at = |tri: [u32; 3], dir: &super::delaunay::Dir, z: Gf| {
        super::carve::carve_cell(&ch, &d.s.dirs, &t, &h, r_m, tri, dir, z, cell_m)
    };
    let (ri0, rj0) = ((key.tx << d.shift4) - half, (key.ty << d.shift4) - half);
    let (out, detail, banks, shares) = raster_carved(
        &d.s,
        &h,
        key.face,
        d.n4,
        d.down,
        (ri0, rj0, rside),
        &drawn_at,
        wet_rule.then_some(&carve_at as super::refine::CarveAt<'_>),
    )?;
    let quart = |z: Gf| (z * Gf::from_i64(4) + Gf::HALF).floor().to_i64_floor() as i32;
    let mut quarters: Vec<i32> = out.iter().map(|z| z.map_or(i32::MIN, quart)).collect();
    let rs = rside as usize;
    let (water, river_share) = if wet_rule {
        // Each cell's identity: the 128 m water whole at its place.
        let node_level: Vec<Option<i32>> = (0..rs)
            .flat_map(|b| (0..rs).map(move |a| (a, b)))
            .map(|(a, b)| {
                let c = super::points::chart_cell(key.face, ri0 + a as i32, rj0 + b as i32, d.n4)?;
                let f = Face::from_index(c.face)?;
                match book.water(f, L1_RUNG, L2_RUNG, c.i, c.j) {
                    super::read::FineWater::Held { level, wet } if wet == super::tile::WET_FULL => {
                        Some(level)
                    }
                    _ => None,
                }
            })
            .collect();
        // Each cell's REACH (W16, ruling B115): the 128 m water at its place by the column rule — a 16 m spread enters
        // only where the 128 m level holds the same water, so the finer shore refines the coarser one and never runs past it.
        let reach: Vec<i32> = (0..rs)
            .flat_map(|b| (0..rs).map(move |a| (a, b)))
            .map(|(a, b)| {
                super::points::chart_cell(key.face, ri0 + a as i32, rj0 + b as i32, d.n4)
                    .and_then(|c| {
                        let f = Face::from_index(c.face)?;
                        match book.shore_water(f, L1_RUNG, L2_RUNG, c.i, c.j) {
                            super::read::FineWater::Held { level, .. } => Some(level),
                            _ => None,
                        }
                    })
                    .unwrap_or(super::water::DRY)
            })
            .collect();
        // ★ THE COARSER GROUND KEEPS ITS SIDE OF THE WATER (rulings W6 and W16; the owner at the old lake's deltas,
        // 2026-10-20: *"Shores are not believable"* — walls of water along 128 m cell edges, rectangles and blue specks on
        // the delta plains): where the 128 m drawn ground at a cell stands at or over the water beside it (the column rule
        // names a level), the law's finer detail never carries the cell under that water's level — it is held at that
        // coarser ground, so the 16 m shore follows the 128 m ground's own crossing and never a sample's square. MEASURED before: a delta's top stands at its lake's level, so the
        // detail's dimples put half its cells under the water, the spread wet them up to the column rule's band and
        // stopped there beside dry ground under the same level.
        for b in 0..rs {
            for a in 0..rs {
                let k = b * rs + a;
                if quarters[k] == i32::MIN
                    || reach[k] == super::water::DRY
                    || quarters[k] >= reach[k]
                {
                    continue;
                }
                // The 128 m drawn ground at the cell: where it stands at or over that water, the finer detail may not
                // carry the cell under it (its own crossing of the level, never the 128 m samples' blocks).
                // Held at the coarser ground itself (never at the level, where a centimetre decides wet or dry).
                let coarse =
                    super::points::chart_cell(key.face, ri0 + a as i32, rj0 + b as i32, d.n4)
                        .and_then(|c| drawn_at(&c))
                        .map(quart)
                        .filter(|&z| z >= reach[k]);
                if let Some(z) = coarse {
                    quarters[k] = z;
                }
            }
        }
        let river: Vec<i32> = banks
            .iter()
            .map(|b| b.map_or(super::water::DRY, quart))
            .collect();
        let share: Vec<u8> = shares
            .iter()
            .map(|&g| (g.lesser(Gf::ONE) * Gf::from_i64(255) + Gf::HALF).to_i64_floor() as u8)
            .collect();
        (
            super::water::raster_water_within(&quarters, rs, &node_level, &river, Some(&reach)),
            share,
        )
    } else {
        (vec![super::water::DRY; rs * rs], vec![0u8; rs * rs])
    };
    let cm = |g: Gf| (g * Gf::from_i64(100)).floor().to_i64_floor();
    Some(L2Tile {
        side: rside as usize,
        water,
        river_share,
        links,
        quarters,
        points: d.s.dirs.len(),
        passes,
        detail_cm: [
            detail.get(detail.len() >> 1).map_or(0, |&g| cm(g)),
            detail.last().map_or(0, |&g| cm(g)),
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fine::l1::{TILE_NODES, TileKey, solve_l1};
    use crate::fine::level::{FineLevel, LevelGeom};
    use crate::fine::stitch::{Field, mean_levels};
    use crate::home::{HOME_SYSTEM_AGE_YR, home_moon, home_solve_words};
    use crate::solve::{Schedule, SolveWords};

    /// ★ ONE 16 m TILE OF THE WET MOON, END TO END (rulings B96, B97). The 16 m node at the corner where four 128 m tiles meet
    /// — (NegX, 6 … 7, 0 … 1), beside the tile the 128 m test's rule picks — whose flow (three nodes each way, and the
    /// 128 m curve's stencil a sample or two past them) reads all four; each 128 m tile held as its own raw square and
    /// that square's mean levels (the finish's stitch is the finish's own tests'; the shard holds the 3 × 3 finished tiles
    /// around a 16 m tile for the same reach). With none held the 16 m tile does not solve; with them it solves: the
    /// steady form within its passes, every raster cell given a height, and EVERY cell today's drawn 128 m ground plus at
    /// most the law's largest detail (and the raster's rounding) — the 16 m level refines today's ground and never departs
    /// from it by more than its own detail.
    #[test]
    fn the_wet_moon_16m_tile_solves_on_its_128m_ground() {
        let moon = home_moon();
        let words = SolveWords {
            water_km3: 3_000_000,
            ..home_solve_words()
        };
        let lattice = MacroLattice::of(&moon).expect("a lattice");
        let (state, facies, _) =
            crate::test_solves::solved(&moon, &words, Schedule::standard(HOME_SYSTEM_AGE_YR));
        let climate =
            crate::climate::climate(&moon, &lattice, &words, &state.z, Some(state.sea_view()));
        let artifact = Artifact::of(&state, &facies, &climate, true);
        let node = TileKey {
            face: Face::NegX,
            tx: 7 * TILE_NODES,
            ty: TILE_NODES,
        };
        let mut book =
            FineBook::new(FineLevel::L1, &moon, &lattice, artifact.sea_m).expect("a 128 m book");
        assert_eq!(
            solve_l2(&moon, &lattice, &artifact, &book, node).map(|t| t.side),
            None
        );
        // The four 128 m tiles around the node's corner, solved side by side, each held as its own square.
        let geom = LevelGeom::of(FineLevel::L1, &moon, &lattice).expect("the 128 m level");
        let keys: Vec<TileKey> = [(6, 0), (7, 0), (6, 1), (7, 1)]
            .into_iter()
            .map(|(tx, ty)| TileKey {
                face: node.face,
                tx,
                ty,
            })
            .collect();
        let squares: Vec<(TileKey, Vec<Vec<i32>>)> = std::thread::scope(|scope| {
            let handles: Vec<_> = keys
                .iter()
                .map(|&k| {
                    let (moon, lattice, artifact) = (&moon, &lattice, &artifact);
                    scope.spawn(move || {
                        let t = solve_l1(moon, lattice, artifact, k).expect("a 128 m tile solves");
                        let (w, m, n) = (t.side, geom.margin as usize, geom.side() as usize);
                        let v: Vec<i32> = (0..n)
                            .flat_map(|y| t.quarters[(m + y) * w + m..(m + y) * w + m + n].to_vec())
                            .collect();
                        let square = Field {
                            gx0: i64::from(k.tx) * geom.side(),
                            gy0: i64::from(k.ty) * geom.side(),
                            w: n,
                            h: n,
                            v,
                        };
                        let mut levels = vec![square.v.clone()];
                        levels.extend(
                            mean_levels(
                                &square,
                                square.gx0,
                                square.gy0,
                                n,
                                FineLevel::L1.mean_levels(),
                            )
                            .expect("the mean levels"),
                        );
                        (k, levels)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("a 128 m solve"))
                .collect()
        });
        for (k, levels) in squares {
            assert!(book.insert(k, levels));
        }
        let tile = solve_l2(&moon, &lattice, &artifact, &book, node).expect("the 16 m tile solves");
        // The tile (one node) and half its buffer each side, every cell given a height.
        let shift4 = cells_per_node_shift(&moon, &lattice, L2_RUNG).expect("nests") as i32;
        let half = (1i32 << shift4) >> (BUFFER_SHIFT + 1);
        let side = (1usize << shift4) + 2 * half as usize;
        assert_eq!((tile.side, tile.quarters.len()), (side, side * side));
        assert_eq!(tile.quarters.iter().filter(|&&q| q == i32::MIN).count(), 0);
        assert!((1..=STEADY_BOUND).contains(&tile.passes), "{}", tile.passes);
        assert!(tile.detail_cm[1] > 0, "{:?}", tile.detail_cm);
        // Every cell today's drawn ground plus at most the largest detail (its centimetre's floor, and the rounding).
        let sea = Gf::from_i32(i32::from(artifact.sea_m));
        let bound = Gf::from_i64((tile.detail_cm[1] + 1) * 4) / Gf::from_i64(100) + Gf::HALF;
        let (i0, j0) = ((node.tx << shift4) - half, (node.ty << shift4) - half);
        let mut beyond = 0usize;
        for b in 0..side {
            for a in 0..side {
                let cell = CellId {
                    face: node.face.index(),
                    i: i0 + a as i32,
                    j: j0 + b as i32,
                };
                let curve = drawn(&book, &cell, L2_RUNG, sea).expect("today's ground is held");
                let q = Gf::from_i64(i64::from(tile.quarters[b * side + a]));
                beyond += usize::from((q - curve * Gf::from_i64(4)).abs() > bound);
            }
        }
        assert_eq!(beyond, 0);
    }
}
