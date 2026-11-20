//! ★ THE PLATES' BOUNDARIES BY LAW (ruling B238, benched by B260; the study
//! `docs/investigation/2026-11-11/plate_boundary_shape_sources.md`). THE BENCH'S STAGE: the game's land still reads
//! [`super::boundary_of`]; the solve copy's land and belts read this behind their `edges` switch, and the game takes it
//! with generator 30 only if the bench and the owner's look pass.
//!
//! - **G1 — every plate a rigid rotation** (Euler; McKenzie & Parker 1967; Morgan 1968). The drift drawn at a plate's
//!   site is read as the least rotation that gives it there, `ω = s × v` (a stated reading: no new number is drawn), so
//!   plate `i` moves at `ω_i × p` at any point `p`, and two plates' relative motion `(ω_j − ω_i) × p` turns and grows
//!   along their boundary: one boundary changes kind along its length, as Pacific–North America does.
//! - **G2 — the nearest REAL edge.** The plates' cells are the spherical Voronoi partition of their sites; its vertices
//!   are the circumcentres of the site triples no other site is nearer to, and each edge is the arc of a pair's bisector
//!   between its two vertices ([`PlateEdges::of`]). A point's boundary is the nearest edge OF ITS OWN CELL, measured to
//!   the arc (its end a vertex), where [`super::boundary_of`] measures to the bisector plane of the SECOND-NEAREST site
//!   — which switches along a great circle straight into the plate from every triple junction (the notches seen from
//!   orbit) and extends each edge past its junction. MEASURED in the bench: how many nodes the two disagree on.
//! - **G3 — the kind read continuously.** The kind is the sign of the normal rate at the edge's nearest point, and every
//!   profile already scales with that rate, so a boundary fades from pushing through sliding to pulling with no step;
//!   the margin's width blends the kinds' published widths by the normal share of the motion
//!   ([`margin_width_by_motion`]). `TRANSFORM_SHARE`'s yes-or-no band retires with the adoption.
//!
//! **Example.** Two plates turn about poles of their own. Where their shared edge passes near the pole of their
//! relative motion they barely move against each other; 2 000 km along it they close at 60 mm/yr. Today's land gives
//! the whole edge one rate; here the belt rises where they close and fades out toward the pole, and the point the
//! junction's notch cut off reads the edge it really stands beside.

use super::{Boundary, Kind, Plate, dot, margin_width_m, normalise, scale, sub};
use crate::gf::Gf;

fn cross(a: [Gf; 3], b: [Gf; 3]) -> [Gf; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn neg(a: [Gf; 3]) -> [Gf; 3] {
    [-a[0], -a[1], -a[2]]
}

fn length(a: [Gf; 3]) -> Gf {
    dot(a, a).sqrt()
}

/// Two vertices closer than this (as unit vectors, a chord) are one vertex: the four-site circle a seed almost never
/// draws, read once.
const SAME_VERTEX: f64 = 1e-9;

/// ★ ONE EDGE of the plates' partition: the pair `a < b`, the bisector's unit normal from `a`'s site toward `b`'s, and
/// the arc's ends.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Edge {
    pub a: u8,
    pub b: u8,
    /// The bisector plane's unit normal, from `a`'s site toward `b`'s.
    pub normal: [Gf; 3],
    /// The arc: its two vertices and which of the two arcs between them is the edge; `None` on a body of two plates,
    /// whose one edge is the whole great circle.
    pub arc: Option<Arc>,
}

/// The arc of an edge between its two vertices.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Arc {
    pub ends: [[Gf; 3]; 2],
    /// A point on the edge's own arc, which says which of the two arcs it is (a body of three plates has two antipodal
    /// vertices and every arc is a half circle).
    pub inside: [Gf; 3],
}

impl Arc {
    /// Whether the foot `f` (a vector in the edge's plane) lies on the arc from `ends[0]` through `inside` to `ends[1]`.
    fn holds(&self, normal: [Gf; 3], f: [Gf; 3]) -> bool {
        // The angle about the normal from the first end, read by the sides of the half-planes: the arc is where the
        // foot lies on the same side of the first end as `inside` and of the second end as `inside`.
        let [v0, v1] = self.ends;
        let side = |x: [Gf; 3], y: [Gf; 3]| dot(cross(x, y), normal);
        let s0 = side(v0, self.inside);
        let s1 = side(self.inside, v1);
        if s0 * s1 > Gf::ZERO {
            // The arc is under a half circle on that orientation: both turns agree.
            side(v0, f) * s0 >= Gf::ZERO && side(f, v1) * s1 >= Gf::ZERO
        } else {
            // The arc is a half circle or more: the foot is on it unless it lies strictly inside the complement.
            let c0 = -s0;
            !(side(v0, f) * c0 > Gf::ZERO && side(f, v1) * c0 > Gf::ZERO)
        }
    }
}

impl Edge {
    /// A point on the edge's own arc: its middle (on a body of two plates any point of the great circle, which is the
    /// whole edge).
    #[must_use]
    pub fn middle(&self) -> [Gf; 3] {
        match &self.arc {
            Some(arc) => arc.inside,
            None => {
                let any = if self.normal[0].abs() < Gf::HALF {
                    [Gf::ONE, Gf::ZERO, Gf::ZERO]
                } else {
                    [Gf::ZERO, Gf::ONE, Gf::ZERO]
                };
                normalise(cross(self.normal, any))
            }
        }
    }
}

/// ★ THE PLATES' PARTITION AND MOTION ([`PlateEdges::of`]): each plate's rotation, the edges, each cell's edges.
#[derive(Clone, Debug, PartialEq)]
pub struct PlateEdges {
    /// Each plate's rotation vector `ω = s × v` (its drift's share per radian).
    pub omega: Vec<[Gf; 3]>,
    pub edges: Vec<Edge>,
    /// Each plate's edges, as indices into [`PlateEdges::edges`], in the edges' order.
    pub cells: Vec<Vec<u16>>,
    /// ★ B238's G4 and G5 ([`PlateEdges::shaped`]): each edge's curve from vertex to vertex where one stands
    /// ([`super::curves`]); all `None` under [`PlateEdges::of`].
    pub curves: Vec<Option<super::curves::EdgeCurve>>,
    /// ★ HOW FAR EACH CURVE STRAYS FROM ITS STRAIGHT ARC, a sine (nought for a straight edge): the most of its pieces' ends'
    /// and middles' distances to the arc, with a twentieth more and a hair for the pieces' insides. A point farther from the
    /// arc than that is on its Voronoi side of the curve, and its distance to the curve is at least its distance to the arc
    /// less it (`sin(a − b) ≥ sin a − sin b` under a quarter turn) — so the lookups read a curve only where it can matter,
    /// the same answers at a fraction of the work (MEASURED before: a G1–G5 land 357 s against G1–G3's 105 s).
    pub stray: Vec<Gf>,
}

/// The nearest site by a scan in index order (a tie keeps the smaller index): [`super::boundary_of`]'s own rule.
fn nearest_site(plates: &[Plate], d: [Gf; 3]) -> usize {
    let (mut best, mut best_dot) = (0usize, Gf::from_f64(-2.0));
    for (k, p) in plates.iter().enumerate() {
        let s = dot(d, p.site);
        if s > best_dot {
            best = k;
            best_dot = s;
        }
    }
    best
}

/// Whether `a` and `b` are among the nearest sites at `x`: no other site strictly nearer than both.
fn pair_nearest(plates: &[Plate], a: usize, b: usize, x: [Gf; 3]) -> bool {
    let r = dot(x, plates[a].site).lesser(dot(x, plates[b].site));
    plates
        .iter()
        .enumerate()
        .all(|(m, p)| (m == a) | (m == b) | (dot(x, p.site) <= r))
}

impl PlateEdges {
    /// ★ THE PARTITION of `plates`: every site triple's two circumcentres, each kept where no other site is nearer
    /// (a Voronoi vertex), gathered by pair into edges.
    #[must_use]
    pub fn of(plates: &[Plate]) -> PlateEdges {
        let n = plates.len();
        let omega = plates.iter().map(|p| cross(p.site, p.drift)).collect();
        let mut vertices: Vec<((usize, usize), [Gf; 3])> = Vec::new();
        for i in 0..n {
            for j in i + 1..n {
                for k in j + 1..n {
                    let (si, sj, sk) = (plates[i].site, plates[j].site, plates[k].site);
                    let c = normalise(cross(sub(sj, si), sub(sk, si)));
                    if length(c) == Gf::ZERO {
                        continue;
                    }
                    for v in [c, neg(c)] {
                        let r = dot(v, si);
                        let empty = plates
                            .iter()
                            .enumerate()
                            .all(|(m, p)| (m == i) | (m == j) | (m == k) | (dot(v, p.site) <= r));
                        if empty {
                            for pair in [(i, j), (i, k), (j, k)] {
                                vertices.push((pair, v));
                            }
                        }
                    }
                }
            }
        }
        let mut edges = Vec::new();
        for a in 0..n {
            for b in a + 1..n {
                let normal = normalise(sub(plates[b].site, plates[a].site));
                let mut ends: Vec<[Gf; 3]> = Vec::new();
                for &(pair, v) in &vertices {
                    let same = ends
                        .iter()
                        .any(|&e| length(sub(e, v)) < Gf::from_f64(SAME_VERTEX));
                    if (pair == (a, b)) & !same {
                        ends.push(v);
                    }
                }
                let arc = match ends.as_slice() {
                    [] if n == 2 => None,
                    [v0, v1] => {
                        // The two arcs' middles: the short one's, or a quarter turn from the first end when the ends
                        // stand opposite. The edge's arc is the one whose middle the pair is nearest at.
                        let mid = normalise([v0[0] + v1[0], v0[1] + v1[1], v0[2] + v1[2]]);
                        let mid = if length(mid) == Gf::ZERO {
                            normalise(cross(normal, *v0))
                        } else {
                            mid
                        };
                        let inside = if pair_nearest(plates, a, b, mid) {
                            mid
                        } else {
                            neg(mid)
                        };
                        Some(Arc {
                            ends: [*v0, *v1],
                            inside,
                        })
                    }
                    // Not an edge (no vertex), or a four-site circle read whole: the pair shares no arc.
                    _ => continue,
                };
                edges.push(Edge {
                    a: a as u8,
                    b: b as u8,
                    normal,
                    arc,
                });
            }
        }
        let mut cells = vec![Vec::new(); n];
        for (e, edge) in edges.iter().enumerate() {
            cells[usize::from(edge.a)].push(e as u16);
            cells[usize::from(edge.b)].push(e as u16);
        }
        let curves = vec![None; edges.len()];
        let stray = vec![Gf::ZERO; edges.len()];
        PlateEdges {
            omega,
            edges,
            cells,
            curves,
            stray,
        }
    }

    /// ★ THE PARTITION WITH ITS EDGES BENT (B238's G4 and G5, the bench's candidate `super::PlateLaw::Shaped`): each
    /// edge that opens anywhere between the ultraslow and the microplate rates its ridge–transform staircase, each edge
    /// that closes along its whole length its trench arc, on a body of seed `seed` and radius `radius_m`.
    #[must_use]
    pub fn shaped(plates: &[Plate], seed: u64, radius_m: f64) -> PlateEdges {
        let mut t = PlateEdges::of(plates);
        for (k, e) in t.edges.iter().enumerate() {
            let (a, b) = (usize::from(e.a), usize::from(e.b));
            let sites = [plates[a].site, plates[b].site];
            let omega = [t.omega[a], t.omega[b]];
            t.curves[k] = super::curves::staircase(e, sites, omega, seed, radius_m).or_else(|| {
                let under = super::curves::underthrusting(e, plates, omega);
                super::curves::trench_arc(e, sites, omega, under, seed, radius_m)
            });
        }
        for k in 0..t.edges.len() {
            if let Some(c) = &t.curves[k] {
                let mut most = Gf::ZERO;
                for x in c.probe_points() {
                    most = most.greater(t.reach(&t.edges[k], x).0);
                }
                t.stray[k] = most * Gf::from_f64(1.05) + Gf::from_f64(1e-9);
            }
        }
        t
    }

    /// The table a [`super::PlateLaw`] reads: bent ([`PlateEdges::shaped`]) under `Shaped`, straight otherwise.
    #[must_use]
    pub fn for_law(plates: &[Plate], law: super::PlateLaw, seed: u64, radius_m: f64) -> PlateEdges {
        if law == super::PlateLaw::Shaped {
            PlateEdges::shaped(plates, seed, radius_m)
        } else {
            PlateEdges::of(plates)
        }
    }

    /// ★ A POINT'S PLATE: its nearest site's, or — inside a bent edge's kite — the side of the curve it stands on.
    #[must_use]
    pub fn plate_at(&self, plates: &[Plate], d: [Gf; 3]) -> usize {
        let i = nearest_site(plates, d);
        for &e in &self.cells[i] {
            let e = usize::from(e);
            // ★ ONLY A POINT BETWEEN THE ARC AND ITS CURVE CHANGES PLATE — the lens never reaches farther from the arc's plane
            // than the curve strays (a plane's distance on the sphere peaks on the lens's own rim, away from its poles).
            // MEASURED without it: a staircase's bin plane, a great circle through the pair's pole, turns sign again past
            // that pole, and a point deep in its own plate's half of the kite read the other plate (an island no curve made).
            if let Some(c) = &self.curves[e]
                && dot(d, self.edges[e].normal).abs() <= self.stray[e]
                && c.kite(d).is_some()
            {
                let edge = &self.edges[e];
                return usize::from(if c.side_b(d) { edge.b } else { edge.a });
            }
        }
        i
    }

    /// The edge plates `a` and `b` share, if they share one.
    #[must_use]
    pub fn between(&self, a: u8, b: u8) -> Option<&Edge> {
        let (lo, hi) = (a.min(b), a.max(b));
        self.cells
            .get(usize::from(lo))?
            .iter()
            .map(|&e| &self.edges[usize::from(e)])
            .find(|e| (e.a == lo) & (e.b == hi))
    }

    /// Plate `i`'s velocity at the point `p`, a share per radian of the radius: `ω_i × p`.
    #[must_use]
    pub fn velocity(&self, i: usize, p: [Gf; 3]) -> [Gf; 3] {
        cross(self.omega[i], p)
    }

    /// The distance from `d` to edge `e` as the sine of its angle (the plane's where the foot falls on the arc, the
    /// nearer vertex's past its ends; a quarter turn or more reads one), and the edge's point nearest `d`.
    fn reach(&self, e: &Edge, d: [Gf; 3]) -> (Gf, [Gf; 3]) {
        let off = dot(d, e.normal);
        let foot = sub(d, scale(e.normal, off));
        let on = match &e.arc {
            None => true,
            Some(arc) => arc.holds(e.normal, foot),
        };
        if on {
            let q = normalise(foot);
            let q = if length(q) == Gf::ZERO { e.normal } else { q };
            return (off.abs(), q);
        }
        let Some(arc) = &e.arc else {
            return (off.abs(), normalise(foot));
        };
        let [v0, v1] = arc.ends;
        let v = if dot(d, v0) >= dot(d, v1) { v0 } else { v1 };
        let sine = if dot(d, v) >= Gf::ZERO {
            length(cross(d, v))
        } else {
            Gf::ONE
        };
        (sine, v)
    }

    /// The boundary of plate `i` along edge `e` at `d`: the plate across, the distance, and the kind, the convergence
    /// and the speed of the relative motion at the edge's point nearest `d`.
    fn along(&self, i: usize, k: usize, d: [Gf; 3]) -> Boundary {
        let e = &self.edges[k];
        // A bent edge (G4, G5): the distance to its curve, the motion read on the curve's own normal there.
        let (sine, q, toward_b) = match &self.curves[k] {
            Some(c) => c.reach(d),
            None => {
                let (sine, q) = self.reach(e, d);
                (sine, q, e.normal)
            }
        };
        let (j, n) = if usize::from(e.a) == i {
            (usize::from(e.b), toward_b)
        } else {
            (usize::from(e.a), neg(toward_b))
        };
        let dv = cross(sub(self.omega[j], self.omega[i]), q);
        let normal_rate = dot(dv, n);
        let kind = if normal_rate < Gf::ZERO {
            Kind::Convergent
        } else if normal_rate > Gf::ZERO {
            Kind::Divergent
        } else {
            Kind::Transform
        };
        Boundary {
            plate: i as u8,
            other: Some(j as u8),
            sine,
            kind,
            convergence: -normal_rate,
            speed: length(dv),
        }
    }

    /// A body of one plate: no boundary at all.
    fn lid(i: usize) -> Boundary {
        Boundary {
            plate: i as u8,
            other: None,
            sine: Gf::ONE,
            kind: Kind::None,
            convergence: Gf::ZERO,
            speed: Gf::ZERO,
        }
    }

    /// ★ THE BOUNDARY AT `d` BY LAW: its own plate (the nearest site) and the nearest edge of its own cell (a tie keeps
    /// the edge listed first).
    #[must_use]
    pub fn nearest(&self, plates: &[Plate], d: [Gf; 3]) -> Boundary {
        let i = self.plate_at(plates, d);
        // The least distance and, on a tie, the edge listed first: the straight edges read first (exact and cheap), a curve
        // only where its arc's distance less its stray could still win.
        let mut best: Option<(Gf, usize)> = None;
        let better = |s: Gf, pos: usize, best: Option<(Gf, usize)>| {
            best.is_none_or(|(bs, bp)| s < bs || (s == bs && pos < bp))
        };
        for (pos, &e) in self.cells[i].iter().enumerate() {
            let k = usize::from(e);
            if self.curves[k].is_none() {
                let s = self.reach(&self.edges[k], d).0;
                if better(s, pos, best) {
                    best = Some((s, pos));
                }
            }
        }
        for (pos, &e) in self.cells[i].iter().enumerate() {
            let k = usize::from(e);
            let Some(c) = &self.curves[k] else {
                continue;
            };
            let arc = self.reach(&self.edges[k], d).0;
            if arc < Gf::from_f64(0.999)
                && let Some((bs, _)) = best
                && arc - self.stray[k] > bs
            {
                continue;
            }
            let s = c.reach(d).0;
            if better(s, pos, best) {
                best = Some((s, pos));
            }
        }
        match best {
            Some((_, pos)) => self.along(i, usize::from(self.cells[i][pos]), d),
            None => Self::lid(i),
        }
    }

    /// ★ EVERY EDGE OF `d`'s CELL WITHIN `reach` (the sine of the widest profile's reach), nearest first (a tie keeps the
    /// edges' order), into `out`: the profiles beyond it are exact zeros and its ramps the plate's own terms, so the
    /// edges left out change nothing.
    pub fn near(&self, plates: &[Plate], d: [Gf; 3], reach: Gf, out: &mut Vec<Boundary>) {
        out.clear();
        let i = self.plate_at(plates, d);
        for &e in &self.cells[i] {
            let k = usize::from(e);
            // A curve whose arc lies past the reach by more than its stray lies past it too.
            if self.curves[k].is_some() {
                let arc = self.reach(&self.edges[k], d).0;
                if arc < Gf::from_f64(0.999) && arc - self.stray[k] > reach {
                    continue;
                }
            } else if self.reach(&self.edges[k], d).0 > reach {
                continue;
            }
            let b = self.along(i, k, d);
            if b.sine <= reach {
                out.push(b);
            }
        }
        out.sort_by(|x, y| {
            x.sine
                .partial_cmp(&y.sine)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }
}

/// ★ THE MARGIN'S WIDTH BY THE MOTION (G3): the kind's published width ([`margin_width_m`]) blended with the transform
/// margin's by the normal share of the relative motion, `σ = |c|/|Δv|` — a margin fades from Andean or rifted to a
/// transform's as the plates turn to slide past, with no step where the yes-or-no band stood.
#[must_use]
pub fn margin_width_by_motion(
    b: &Boundary,
    own: &Plate,
    cap_m: f64,
    freeboard: Gf,
    elastic_thickness_m: u32,
) -> Gf {
    let slide = margin_width_m(Kind::Transform, own, cap_m, freeboard, elastic_thickness_m);
    if b.speed <= Gf::ZERO {
        return match b.kind {
            Kind::None => Gf::ZERO,
            _ => slide,
        };
    }
    let share = (b.convergence.abs() / b.speed).clamp(Gf::ZERO, Gf::ONE);
    let kind = margin_width_m(b.kind, own, cap_m, freeboard, elastic_thickness_m);
    kind * share + slide * (Gf::ONE - share)
}

/// The widest reach any boundary profile has on a body, metres: the belt's half-width and every margin's width over
/// every plate, so [`PlateEdges::near`] leaves out only edges whose terms are exact zeros.
#[must_use]
pub fn profile_reach_m(
    plates: &[Plate],
    belt_width_m: Gf,
    cap_m: f64,
    freeboard: Gf,
    elastic_thickness_m: u32,
) -> Gf {
    let mut reach = belt_width_m;
    for p in plates {
        for kind in [Kind::Convergent, Kind::Divergent, Kind::Transform] {
            reach = reach.greater(margin_width_m(
                kind,
                p,
                cap_m,
                freeboard,
                elastic_thickness_m,
            ));
        }
    }
    reach
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Earth's relief cap, for the margins.
    const TEST_CAP_M: f64 = super::super::EARTH_RELIEF_CAP_M;

    fn gf(v: f64) -> Gf {
        Gf::from_f64(v)
    }

    fn unit(v: [f64; 3]) -> [Gf; 3] {
        normalise(v.map(gf))
    }

    fn plate(site: [f64; 3], drift: [f64; 3]) -> Plate {
        Plate {
            site: unit(site),
            drift: drift.map(gf),
            affinity: Gf::ZERO,
            age: Gf::HALF,
            crust_scatter: Gf::ONE,
        }
    }

    /// The four sites of a regular tetrahedron: four cells, six edges, every edge's arc a third of a turn.
    fn tetra() -> Vec<Plate> {
        vec![
            plate([1.0, 1.0, 1.0], [0.0, 0.0, 0.0]),
            plate([1.0, -1.0, -1.0], [0.0, 0.0, 0.0]),
            plate([-1.0, 1.0, -1.0], [0.0, 0.0, 0.0]),
            plate([-1.0, -1.0, 1.0], [0.0, 0.0, 0.0]),
        ]
    }

    #[test]
    fn the_tetrahedrons_partition_has_six_edges_of_two_vertices() {
        let edges = PlateEdges::of(&tetra());
        assert_eq!(edges.edges.len(), 6);
        assert!(edges.cells.iter().all(|c| c.len() == 3));
        for e in &edges.edges {
            let arc = e.arc.expect("a tetrahedron's edges are arcs");
            // Each vertex is a circumcentre: equidistant from the pair, on the bisector.
            for v in arc.ends {
                assert!(dot(v, e.normal).to_f64().abs() < 1e-12);
            }
            // The arc between them is the short one (the pair is nearest at its middle).
            assert!(dot(arc.ends[0], arc.ends[1]).to_f64() > -0.5);
        }
    }

    #[test]
    fn a_rotation_gives_the_drift_at_its_site() {
        let p = plate([0.0, 0.0, 1.0], [0.3, 0.0, 0.0]);
        let edges = PlateEdges::of(&[p, plate([0.0, 0.0, -1.0], [0.0, 0.0, 0.0])]);
        let v = edges.velocity(0, p.site);
        for (a, b) in v.iter().zip(p.drift) {
            assert!((a.to_f64() - b.to_f64()).abs() < 1e-12);
        }
        // A quarter turn along the drift's own great circle the plate still moves at the drift's speed, and at the
        // rotation's pole it stands still.
        let pole = normalise(edges.omega[0]);
        assert!(length(edges.velocity(0, pole)).to_f64() < 1e-12);
    }

    #[test]
    fn two_plates_share_the_whole_great_circle() {
        let pull = [
            plate([1.0, 0.0, 0.0], [0.0, -0.2, 0.0]),
            plate([-1.0, 0.0, 0.0], [0.0, -0.2, 0.0]),
        ];
        let edges = PlateEdges::of(&pull);
        assert_eq!(edges.edges.len(), 1);
        assert_eq!(edges.edges[0].arc, None);
        let b = edges.nearest(&pull, unit([0.6, 0.8, 0.0]));
        assert_eq!((b.plate, b.other), (0, Some(1)));
        assert!((b.sine.to_f64() - 0.6).abs() < 1e-12);
    }

    /// ★ THE NOTCH CURED (G2): a point whose second-nearest site is not across its cell's nearest edge. On a small
    /// patch round +x (tangent coordinates in twentieths of a radian): site 0 at (0, 0), site 1 at (0, 2) — its
    /// bisector the line v = 1 —, site 2 at (−8, 0) — its bisector u = −4 —, and the point at (−3.5, 0): site 1 is
    /// second-nearest (16.25 against 20.25, squared), yet the edge with site 2 is half as far (0.5 against 1).
    #[test]
    fn the_nearest_edge_is_not_always_the_second_nearest_sites() {
        let at = |u: f64, v: f64| unit([1.0, 0.05 * u, 0.05 * v]);
        let plates = vec![
            plate([1.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            plate([1.0, 0.0, 0.1], [0.0, 0.0, 0.0]),
            plate([1.0, -0.4, 0.0], [0.0, 0.0, 0.0]),
            plate([-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        ];
        let edges = PlateEdges::of(&plates);
        let d = at(-3.5, 0.0);
        let old = super::super::boundary_of(&plates, d);
        let new = edges.nearest(&plates, d);
        assert_eq!((old.plate, old.other), (0, Some(1)));
        assert_eq!((new.plate, new.other), (0, Some(2)));
        assert!(new.sine.to_f64() < 0.6 * old.sine.to_f64());
        // The law's distance is the cell's true boundary distance: the least plane distance over every other site
        // (a cell is convex).
        let least = (1..plates.len())
            .map(|j| -dot(d, normalise(sub(plates[j].site, plates[0].site))))
            .fold(Gf::ONE, Gf::lesser);
        assert!((new.sine.to_f64() - least.to_f64()).abs() < 1e-12);
    }

    /// ★ ONE BOUNDARY CHANGES KIND ALONG ITS LENGTH (G1, G3): two plates turning about a pole on their shared edge
    /// close on one side of it and open on the other, with the convergence passing through zero at the pole.
    #[test]
    fn a_boundary_changes_kind_along_its_length() {
        // Sites at ±x, plate 1 still; plate 0's drift at its site is 0.2 along +y, so it turns about +z (ω = 0.2 z) and
        // moves at 0.2 (−y, 0, 0) at a point (0, y, z) of the bisector x = 0: toward plate 1 where y > 0 (they close)
        // and away from it where y < 0 (they open).
        let plates = [
            plate([1.0, 0.0, 0.0], [0.0, 0.2, 0.0]),
            plate([-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        ];
        let edges = PlateEdges::of(&plates);
        let at = |y: f64| edges.nearest(&plates, unit([0.05, y, 0.3]));
        let (a, b) = (at(0.5), at(-0.5));
        assert_eq!(a.kind, Kind::Convergent);
        assert_eq!(b.kind, Kind::Divergent);
        assert!((a.convergence.to_f64() + b.convergence.to_f64()).abs() < 1e-12);
        // Toward the pole of the relative motion the rate falls continuously.
        assert!(at(0.05).convergence.abs() < a.convergence.abs());
    }

    #[test]
    fn the_margin_blends_by_the_normal_share() {
        let own = plate([1.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
        let te = 35_000;
        let width = |kind: Kind| margin_width_m(kind, &own, TEST_CAP_M, Gf::ONE, te).to_f64();
        let b = |convergence: f64, speed: f64, kind: Kind| Boundary {
            plate: 0,
            other: Some(1),
            sine: Gf::ZERO,
            kind,
            convergence: gf(convergence),
            speed: gf(speed),
        };
        let at = |x: Boundary| margin_width_by_motion(&x, &own, TEST_CAP_M, Gf::ONE, te).to_f64();
        assert!((at(b(0.4, 0.4, Kind::Convergent)) - width(Kind::Convergent)).abs() < 1e-6);
        assert!((at(b(0.0, 0.4, Kind::Transform)) - width(Kind::Transform)).abs() < 1e-6);
        let half = at(b(-0.2, 0.4, Kind::Divergent));
        let mean = 0.5 * (width(Kind::Divergent) + width(Kind::Transform));
        assert!((half - mean).abs() < 1e-6);
        assert_eq!(at(b(0.0, 0.0, Kind::None)), 0.0);
        assert!((at(b(0.0, 0.0, Kind::Divergent)) - width(Kind::Transform)).abs() < 1e-6);
    }

    /// ★ THE STRAY'S BOUND CHANGES NO DISTANCE: on the home planet's plates with every edge bent, the pruned lookups against
    /// the plain ones (every curve read at every point, the lens's rule the same) — at points spread over the globe and at
    /// points close beside every edge, where the curves matter.
    #[test]
    fn the_strays_bound_changes_no_answer() {
        let body = crate::home::home_planet();
        let words = crate::home::home_solve_words().land();
        let plates = super::super::draw_plates(
            body.seed(),
            super::super::plate_count(body.ladder().radius_m(), words.elastic_thickness_m),
        );
        let t = PlateEdges::shaped(&plates, body.seed(), body.ladder().radius_m());
        assert!(t.curves.iter().any(Option::is_some));
        let plain_plate = |d: [Gf; 3]| {
            let i = nearest_site(&plates, d);
            for &e in &t.cells[i] {
                let e = usize::from(e);
                if let Some(c) = &t.curves[e]
                    && dot(d, t.edges[e].normal).abs() <= t.stray[e]
                    && c.kite(d).is_some()
                {
                    let edge = &t.edges[e];
                    return usize::from(if c.side_b(d) { edge.b } else { edge.a });
                }
            }
            i
        };
        let plain_nearest = |d: [Gf; 3]| {
            let i = plain_plate(d);
            let mut best: Option<Boundary> = None;
            for &e in &t.cells[i] {
                let b = t.along(i, usize::from(e), d);
                if best.is_none_or(|x| b.sine < x.sine) {
                    best = Some(b);
                }
            }
            best.unwrap_or_else(|| PlateEdges::lid(i))
        };
        let reach = gf(0.05);
        let plain_near = |d: [Gf; 3]| {
            let i = plain_plate(d);
            let mut out: Vec<Boundary> = t.cells[i]
                .iter()
                .map(|&e| t.along(i, usize::from(e), d))
                .filter(|b| b.sine <= reach)
                .collect();
            out.sort_by(|x, y| {
                x.sine
                    .partial_cmp(&y.sine)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            out
        };
        // Points: a spread over the globe, and points close beside every curve's pieces.
        let mut points: Vec<[Gf; 3]> = Vec::new();
        let mut h = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            h ^= h << 13;
            h ^= h >> 7;
            h ^= h << 17;
            (h >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        };
        for _ in 0..4_000 {
            points.push(unit([next(), next(), next()]));
        }
        for c in t.curves.iter().flatten() {
            for x in c.probe_points() {
                for _ in 0..6 {
                    let jitter = [next(), next(), next()].map(|v| v * 0.01);
                    points.push(normalise([
                        x[0] + gf(jitter[0]),
                        x[1] + gf(jitter[1]),
                        x[2] + gf(jitter[2]),
                    ]));
                }
            }
        }
        let mut out = Vec::new();
        for &d in &points {
            assert_eq!(t.plate_at(&plates, d), plain_plate(d));
            assert_eq!(t.nearest(&plates, d), plain_nearest(d));
            t.near(&plates, d, reach, &mut out);
            assert_eq!(out, plain_near(d));
        }
    }

    #[test]
    fn near_lists_the_cells_edges_within_reach_nearest_first() {
        let plates = tetra();
        let edges = PlateEdges::of(&plates);
        let mut out = Vec::new();
        // At site 0 itself every edge of its cell is equally far; a reach of one holds all three.
        edges.near(&plates, plates[0].site, Gf::ONE, &mut out);
        assert_eq!(out.len(), 3);
        assert!(out.windows(2).all(|w| w[0].sine <= w[1].sine));
        edges.near(&plates, plates[0].site, gf(0.01), &mut out);
        assert!(out.is_empty());
        let reach = profile_reach_m(&plates, gf(1.0), TEST_CAP_M, Gf::ONE, 35_000);
        assert!(reach.to_f64() > 1.0);
    }
}
