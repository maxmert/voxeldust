//! ★ B238's G4 AND G5: AN EDGE BENT BETWEEN ITS TWO TRIPLE JUNCTIONS (ruling B260; the design
//! `docs/investigation/2026-11-18/edge_curves_design.md`; the sources read at
//! `docs/investigation/2026-11-18/plate_boundary_sources_read.md`). THE BENCH'S STAGE: read only under
//! `super::PlateLaw::Shaped`.
//!
//! An edge's straight arc between its two Voronoi vertices is replaced by a CURVE from vertex to vertex, which keeps three
//! rules (the design §1):
//!
//! 1. the curve starts and ends at the vertices, so the third plate's edges still meet it at the junction;
//! 2. membership flips only inside the edge's KITE (its two sites and its two vertices): between the bisector and the curve a
//!    point belongs to the other plate, and everywhere else to its Voronoi plate ([`EdgeCurve::kite`]);
//! 3. a point's distance is to the curve's nearest PIECE, and a piece's normal reads the motion there (G3): a ridge segment
//!    opens, a transform slides.
//!
//! - **G4, THE RIDGE–TRANSFORM STAIRCASE** ([`staircase`]): ridge segments on the meridians of the pair's relative pole, at
//!   right angles to the motion, and transforms on its small circles (Morgan 1968; Lachenbruch & Thompson 1972); the
//!   segments' spacing Sandwell 1986's `W = 6.28 Myr · v` ([`SANDWELL_W_OVER_V_YR`], `v` read as the FULL rate, the design's
//!   question 1), uniform in the Mercator coordinate `y = ln tan(θ/2)`, each segment's ends jittered within Sandwell's own
//!   observed maximum ([`SANDWELL_MAX_W_OVER_V_YR`]); only where the stretch opens between Dick, Lin & Schouten 2003's
//!   ultraslow rate and Naar & Hey 1989's microplate rate (both full rates).
//! - **G5, THE TRENCH ARC** ([`trench_arc`]), a MARKED interim (no law gives an arc's radius): a small circle through the two
//!   vertices, convex toward the underthrusting plate (Jarrard 1986: "virtually all arc curvatures are convex with respect
//!   to the underthrusting plate"), its radius drawn from Jarrard 1986's Table 1 by the convergence rate's class
//!   ([`ARC_RADII_SLOW_DEG`], [`ARC_RADII_FAST_DEG`]).
//!
//! **Example.** Two plates open at 50 mm/yr along a 2 000 km edge whose bisector runs 30° oblique to their motion: the
//! staircase holds about six ridge segments of ~310 km at right angles to the motion, offset by transforms of ~180 km, from
//! one triple junction to the other.

use super::Plate;
use super::edges::Edge;
use crate::gf::Gf;

fn dot(a: [Gf; 3], b: [Gf; 3]) -> Gf {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [Gf; 3], b: [Gf; 3]) -> [Gf; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn sub(a: [Gf; 3], b: [Gf; 3]) -> [Gf; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn add(a: [Gf; 3], b: [Gf; 3]) -> [Gf; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale(a: [Gf; 3], k: Gf) -> [Gf; 3] {
    [a[0] * k, a[1] * k, a[2] * k]
}

fn neg(a: [Gf; 3]) -> [Gf; 3] {
    [-a[0], -a[1], -a[2]]
}

fn length(a: [Gf; 3]) -> Gf {
    dot(a, a).sqrt()
}

fn unit(a: [Gf; 3]) -> [Gf; 3] {
    let l = length(a);
    if l > Gf::ZERO {
        scale(a, Gf::ONE / l)
    } else {
        a
    }
}

/// `cos x` by its series (|x| ≤ π here: a curve's radius), on the fence's arithmetic.
fn cos_series(x: Gf) -> Gf {
    let (mut term, mut sum) = (Gf::ONE, Gf::ONE);
    for k in 1..24i64 {
        term = -term * x * x / Gf::from_i64((2 * k - 1) * (2 * k));
        sum += term;
    }
    sum
}

/// ★ SANDWELL 1986's TRANSFORM SPACING over the spreading rate, years (JGR 91(B6):6405, [S-abs]): `W/v = 6.28 Myr`. Read on
/// the FULL rate (the design's question 1: the abstract does not say; the East Pacific Rise's 1 050 km segment would read
/// 14 Myr on the half rate, past his observed maximum).
pub const SANDWELL_W_OVER_V_YR: f64 = 6.28e6;
/// ★ SANDWELL's OBSERVED MAXIMUM of the ratio, years: the jitter's bound (`h = (10/6.28 − 1)/2`), so the longest segment is
/// his longest.
pub const SANDWELL_MAX_W_OVER_V_YR: f64 = 10.0e6;
/// ★ THE ULTRASLOW RATE, mm/yr full (Dick, Lin & Schouten 2003, Nature 426:405 [S-abs]): under it ridge segments link at any
/// angle and no staircase stands.
pub const ULTRASLOW_MM_YR: f64 = 12.0;
/// ★ THE MICROPLATE RATE, mm/yr full (Naar & Hey 1989 [S-abs]): over it no transform stands (microplates, propagating
/// rifts, overlapping centres).
pub const MICROPLATE_MM_YR: f64 = 145.0;
/// ★ JARRARD 1986's ARC RADII, degrees of Earth (Rev. Geophys. 24(2):217, Table 1 [S-full]), split at a convergence of
/// 5 cm/yr: the fifteen slower arcs (Aegean, Andaman, N Sulawesi, Philippine, Ryukyu, SW Japan, New Zealand, New Britain,
/// Palau, Yap, Alaska Peninsula, Cascades, Lesser Antilles, Tierra del Fuego, South Sandwich) …
pub const ARC_RADII_SLOW_DEG: [f64; 15] = [
    2.0, 7.0, 6.0, 18.0, 14.0, 4.0, 50.0, 6.0, 3.0, 4.5, 14.0, 90.0, 5.5, 7.0, 3.0,
];
/// … and the twenty-one faster (Sumatra, Java, Kermadec, Tonga, New Hebrides, Solomon, Marianas, Izu-Bonin, NE Japan,
/// Kurile, Kamchatka, C Aleutians, SW Mexico, SE Mexico, Middle America, Colombia, Ecuador, Peru, N Chile, C Chile, S Chile).
pub const ARC_RADII_FAST_DEG: [f64; 21] = [
    22.0, 39.0, 50.0, 45.0, 30.0, 12.0, 8.0, 85.0, 11.0, 15.0, 15.0, 14.0, 15.0, 15.0, 10.0, 173.0,
    6.0, 19.0, 140.0, 10.0, 55.0,
];
/// Jarrard's split, mm/yr.
pub const ARC_SPLIT_MM_YR: f64 = 50.0;
/// A degree of Earth's great circle, metres (Earth's mean radius 6 371 km): the radii are Earth's measured kilometres.
pub const EARTH_M_PER_DEG: f64 = 111_194.9;

/// The salts of the staircase's phase and jitter and the arc's radius draw.
const STAIR_SALT: u64 = 0x7374_6169_7273;
const ARC_SALT: u64 = 0x7472_656e_6368;

/// One piece of a curve, its normal oriented toward plate `b`'s side.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Piece {
    /// A great-circle arc from `from` to `to` (the shorter way) in the plane of unit normal `plane` (toward `b`).
    Great {
        plane: [Gf; 3],
        from: [Gf; 3],
        to: [Gf; 3],
    },
    /// A small-circle arc about `axis` at `cos_r` from `from` to `to` (the shorter way about the axis); `b` toward the axis
    /// or away from it.
    Small {
        axis: [Gf; 3],
        cos_r: Gf,
        from: [Gf; 3],
        to: [Gf; 3],
        b_toward_axis: bool,
    },
}

/// Whether `x` lies on the arc from `from` to `to` turning the shorter way about `axis` (all three on one circle round it).
fn on_turn(axis: [Gf; 3], from: [Gf; 3], to: [Gf; 3], x: [Gf; 3]) -> bool {
    let turn = dot(cross(from, to), axis);
    let a = dot(cross(from, x), axis);
    let b = dot(cross(x, to), axis);
    if turn == Gf::ZERO {
        return false;
    }
    a * turn >= Gf::ZERO && b * turn >= Gf::ZERO
}

/// The sine distance from `p` to the nearer of two ends (a quarter turn or more reads one), and that end.
fn to_ends(p: [Gf; 3], ends: [[Gf; 3]; 2]) -> (Gf, [Gf; 3]) {
    let v = if dot(p, ends[0]) >= dot(p, ends[1]) {
        ends[0]
    } else {
        ends[1]
    };
    let sine = if dot(p, v) >= Gf::ZERO {
        length(cross(p, v))
    } else {
        Gf::ONE
    };
    (sine, v)
}

impl Piece {
    /// The sine distance from `p`, the piece's point nearest it, and the piece's normal there (toward `b`).
    fn reach(&self, p: [Gf; 3]) -> (Gf, [Gf; 3], [Gf; 3]) {
        match *self {
            Piece::Great { plane, from, to } => {
                let off = dot(p, plane);
                let foot = unit(sub(p, scale(plane, off)));
                if length(foot) > Gf::ZERO && on_turn(plane, from, to, foot) {
                    return (off.abs(), foot, plane);
                }
                let (s, q) = to_ends(p, [from, to]);
                (s, q, plane)
            }
            Piece::Small {
                axis,
                cos_r,
                from,
                to,
                b_toward_axis,
            } => {
                let pc = dot(p, axis);
                let radial = unit(sub(p, scale(axis, pc)));
                let sin_r = (Gf::ONE - cos_r * cos_r).greater(Gf::ZERO).sqrt();
                let normal_at = |q: [Gf; 3]| {
                    let inward = unit(sub(axis, scale(q, dot(axis, q))));
                    if b_toward_axis { inward } else { neg(inward) }
                };
                if length(radial) > Gf::ZERO {
                    let q = add(scale(axis, cos_r), scale(radial, sin_r));
                    if on_turn(axis, from, to, q) {
                        let sin_p = (Gf::ONE - pc * pc).greater(Gf::ZERO).sqrt();
                        return ((sin_p * cos_r - pc * sin_r).abs(), q, normal_at(q));
                    }
                }
                let (s, q) = to_ends(p, [from, to]);
                (s, q, normal_at(q))
            }
        }
    }
}

/// How a point inside the kite picks its side.
#[derive(Clone, Debug, PartialEq)]
pub enum SideRule {
    /// The staircase: the point's bin by its Mercator coordinate about `pole`, and the bin's plane (toward `b`).
    Bins {
        pole: [Gf; 3],
        /// Each bin's upper end in `y`, ascending (the last the upper vertex's).
        y_ends: Vec<Gf>,
        planes: Vec<[Gf; 3]>,
        /// Each bin's pieces, `[start, end)` into [`EdgeCurve::pieces`] (its ridge and the transform after it).
        pieces: Vec<(usize, usize)>,
    },
    /// The arc: the overriding plate (`b` when `inside_b`) holds its own triangle of the kite and the inside of the circle about
    /// `centre` (over `cos_r`).
    Circle {
        centre: [Gf; 3],
        cos_r: Gf,
        inside_b: bool,
    },
}

/// ★ ONE EDGE'S CURVE from vertex to vertex, its kite and its side rule.
#[derive(Clone, Debug, PartialEq)]
pub struct EdgeCurve {
    /// The two vertices (the arc's ends) and the two sites (`a`'s, `b`'s): the kite.
    pub ends: [[Gf; 3]; 2],
    pub sites: [[Gf; 3]; 2],
    pub pieces: Vec<Piece>,
    pub rule: SideRule,
}

/// Whether `p` lies in the spherical triangle `(x, y, z)` (on its sides included).
fn in_triangle(p: [Gf; 3], x: [Gf; 3], y: [Gf; 3], z: [Gf; 3]) -> bool {
    let side = |u: [Gf; 3], v: [Gf; 3], w: [Gf; 3]| {
        let n = cross(u, v);
        dot(n, p) * dot(n, w) >= Gf::ZERO
    };
    dot(p, add(add(x, y), z)) > Gf::ZERO && side(x, y, z) && side(y, z, x) && side(z, x, y)
}

/// The Mercator coordinate `y = ln tan(θ/2)` of `p` about `pole`; `None` at the pole or its antipode.
fn mercator(pole: [Gf; 3], p: [Gf; 3]) -> Option<Gf> {
    let c = dot(p, pole);
    let s = (Gf::ONE - c * c).greater(Gf::ZERO).sqrt();
    if s <= Gf::from_f64(1e-12) || Gf::ONE + c <= Gf::from_f64(1e-12) {
        return None;
    }
    Some((s / (Gf::ONE + c)).ln())
}

/// `(cos θ, sin θ)` of a Mercator coordinate: `t = e^y`, `cos θ = (1 − t²)/(1 + t²)`, `sin θ = 2t/(1 + t²)`.
fn polar_of(y: Gf) -> (Gf, Gf) {
    let t = y.exp();
    let d = Gf::ONE + t * t;
    ((Gf::ONE - t * t) / d, Gf::TWO * t / d)
}

impl EdgeCurve {
    /// Which of the kite's two triangles holds `p`: `Some(0)` `a`'s, `Some(1)` `b`'s, `None` outside the kite.
    #[must_use]
    pub fn kite(&self, p: [Gf; 3]) -> Option<usize> {
        let [v0, v1] = self.ends;
        (0..2).find(|&k| in_triangle(p, self.sites[k], v0, v1))
    }

    /// Whether `p` stands on `b`'s side of the curve (read inside the kite).
    #[must_use]
    pub fn side_b(&self, p: [Gf; 3]) -> bool {
        match &self.rule {
            SideRule::Bins {
                pole,
                y_ends,
                planes,
                ..
            } => {
                let k = self.bin(*pole, y_ends, p);
                dot(p, planes[k]) >= Gf::ZERO
            }
            SideRule::Circle {
                centre,
                cos_r,
                inside_b,
            } => {
                // The arc bulges into the underthrusting plate's triangle only: the overriding plate's triangle is all its
                // own, and in the other a point inside the circle (between the bisector and the arc) is the overriding's.
                let over_triangle = usize::from(*inside_b);
                let over = self.kite(p) == Some(over_triangle) || dot(p, *centre) > *cos_r;
                over == *inside_b
            }
        }
    }

    /// The staircase's bin of `p` (clamped to the first or the last).
    fn bin(&self, pole: [Gf; 3], y_ends: &[Gf], p: [Gf; 3]) -> usize {
        let last = y_ends.len() - 1;
        match mercator(pole, p) {
            None => {
                if dot(p, pole) > Gf::ZERO {
                    0
                } else {
                    last
                }
            }
            Some(y) => y_ends.partition_point(|&e| e < y).min(last),
        }
    }

    /// ★ THE DISTANCE from `p` to the curve as a sine, its nearest point and the normal there (toward `b`): the pieces of
    /// `p`'s bin and the two bins each side (a staircase), or the one arc.
    #[must_use]
    pub fn reach(&self, p: [Gf; 3]) -> (Gf, [Gf; 3], [Gf; 3]) {
        let range = match &self.rule {
            SideRule::Bins {
                pole,
                y_ends,
                pieces,
                ..
            } => {
                let k = self.bin(*pole, y_ends, p);
                let lo = k.saturating_sub(2);
                let hi = (k + 2).min(pieces.len() - 1);
                pieces[lo].0..pieces[hi].1
            }
            SideRule::Circle { .. } => 0..self.pieces.len(),
        };
        let mut best = (Gf::from_f64(2.0), self.ends[0], [Gf::ZERO; 3]);
        for piece in &self.pieces[range] {
            let r = piece.reach(p);
            if r.0 < best.0 {
                best = r;
            }
        }
        best
    }

    /// The pieces' ends and middles: the points a curve's stray from its arc is read at.
    #[must_use]
    pub fn probe_points(&self) -> Vec<[Gf; 3]> {
        self.pieces
            .iter()
            .flat_map(|p| {
                let (from, to) = match *p {
                    Piece::Great { from, to, .. } | Piece::Small { from, to, .. } => (from, to),
                };
                let mid = match *p {
                    Piece::Great { .. } => unit(add(from, to)),
                    // A small circle's middle: the circle's point under the chord's middle.
                    Piece::Small { axis, cos_r, .. } => {
                        let m = unit(sub(add(from, to), scale(axis, dot(add(from, to), axis))));
                        let sin_r = (Gf::ONE - cos_r * cos_r).greater(Gf::ZERO).sqrt();
                        add(scale(axis, cos_r), scale(m, sin_r))
                    }
                };
                [from, mid, to]
            })
            .collect()
    }

    /// How many of the pieces' ends and middles stand outside the kite (MEASURED: a curve must stay inside it).
    #[must_use]
    pub fn exits(&self) -> usize {
        (0..self.pieces.len()).map(|k| self.piece_exits(k)).sum()
    }

    /// How many of piece `k`'s two ends and middle stand outside the kite.
    #[must_use]
    pub fn piece_exits(&self, k: usize) -> usize {
        let tol = Gf::from_f64(1e-9);
        let inside = |x: [Gf; 3]| {
            self.kite(x).is_some()
                || length(sub(x, self.ends[0])) < tol
                || length(sub(x, self.ends[1])) < tol
        };
        let (from, to) = match self.pieces[k] {
            Piece::Great { from, to, .. } | Piece::Small { from, to, .. } => (from, to),
        };
        let mid = unit(add(from, to));
        usize::from(!inside(from)) + usize::from(!inside(to)) + usize::from(!inside(mid))
    }
}

/// A unit draw from a hash: its top 53 bits over 2⁵³.
fn unit_draw(h: u64) -> Gf {
    Gf::from_i64((h >> 11) as i64) / Gf::from_i64(1i64 << 53)
}

/// The two plates' relative motion at `p` along the edge's normal toward `b`: `(ω_b − ω_a) × p · n̂`.
fn normal_rate(e: &Edge, rel: [Gf; 3], p: [Gf; 3]) -> Gf {
    dot(cross(rel, p), e.normal)
}

/// The bisector's point at colatitude `(c, s)` about `pole` nearest the edge's own arc (`inside`); `None` where the
/// bisector's great circle does not reach that colatitude.
fn bisector_at(normal: [Gf; 3], pole: [Gf; 3], inside: [Gf; 3], c: Gf, s: Gf) -> Option<[Gf; 3]> {
    let n_e = dot(normal, pole);
    let perp = sub(normal, scale(pole, n_e));
    let rho = length(perp);
    if rho <= Gf::ZERO || s <= Gf::ZERO {
        return None;
    }
    let e1 = scale(perp, Gf::ONE / rho);
    let e2 = cross(pole, e1);
    let k = -n_e * c / (s * rho);
    if k.abs() > Gf::ONE {
        return None;
    }
    let sk = (Gf::ONE - k * k).sqrt();
    let point = |sign: Gf| {
        let w = add(scale(e1, k), scale(e2, sk * sign));
        add(scale(pole, c), scale(w, s))
    };
    let (x, y) = (point(Gf::ONE), point(-Gf::ONE));
    Some(if dot(x, inside) >= dot(y, inside) {
        x
    } else {
        y
    })
}

/// The unit direction about `pole` (perpendicular to it) of the point `p`.
fn azimuth(pole: [Gf; 3], p: [Gf; 3]) -> [Gf; 3] {
    unit(sub(p, scale(pole, dot(p, pole))))
}

/// ★ G4: THE RIDGE–TRANSFORM STAIRCASE of edge `e` between plates `a` and `b` (rotations `omega_a`, `omega_b`), on a body
/// of radius `radius_m` and seed `seed` — `None` where no staircase stands: the edge is no arc, the pair do not move
/// against each other, the edge's colatitude about their pole is not monotonic (it runs along the motion: a transform),
/// it never opens between the ultraslow and the microplate rates, or it holds fewer than two segments.
#[must_use]
pub fn staircase(
    e: &Edge,
    sites: [[Gf; 3]; 2],
    omega: [[Gf; 3]; 2],
    seed: u64,
    radius_m: f64,
) -> Option<EdgeCurve> {
    let arc = e.arc?;
    let rel = sub(omega[1], omega[0]);
    let speed = length(rel);
    if speed <= Gf::ZERO {
        return None;
    }
    let pole = scale(rel, Gf::ONE / speed);
    // Monotonic colatitude: the edge's plane's points nearest and farthest from the pole are off the arc.
    let near = unit(sub(pole, scale(e.normal, dot(pole, e.normal))));
    let holds = |x: [Gf; 3]| length(x) > Gf::ZERO && on_turn(e.normal, arc.ends[0], arc.ends[1], x);
    if holds(near) || holds(neg(near)) {
        return None;
    }
    let v_mm = Gf::from_f64(crate::belts::PLATE_SPEED_PER_SHARE_MM_YR);
    let rate = |p: [Gf; 3]| {
        let c = dot(p, pole);
        speed * (Gf::ONE - c * c).greater(Gf::ZERO).sqrt() * v_mm
    };
    let (lo_mm, hi_mm) = (
        Gf::from_f64(ULTRASLOW_MM_YR),
        Gf::from_f64(MICROPLATE_MM_YR),
    );
    // The bins in y: uniform at Δy = (W/v) · V · |ω_rel| / R, jittered within Sandwell's maximum.
    let dy = Gf::from_f64(SANDWELL_W_OVER_V_YR) * v_mm / Gf::from_i64(1_000) * speed
        / Gf::from_f64(radius_m);
    let (mut lo_v, mut hi_v) = (arc.ends[0], arc.ends[1]);
    let (mut y_lo, mut y_hi) = (mercator(pole, lo_v)?, mercator(pole, hi_v)?);
    if y_lo > y_hi {
        std::mem::swap(&mut lo_v, &mut hi_v);
        std::mem::swap(&mut y_lo, &mut y_hi);
    }
    if dy <= Gf::ZERO || (y_hi - y_lo) / dy > Gf::from_i64(4_096) {
        return None;
    }
    let key = (u64::from(e.a) << 8) | u64::from(e.b);
    let h = (Gf::from_f64(SANDWELL_MAX_W_OVER_V_YR / SANDWELL_W_OVER_V_YR) - Gf::ONE) * Gf::HALF;
    let y0 = unit_draw(vd_seed::rng::child_seed(seed, STAIR_SALT, key << 32)) * dy;
    let m_lo = ((y_lo - y0) / dy).floor().to_i64_floor() - 1;
    let m_hi = ((y_hi - y0) / dy).floor().to_i64_floor() + 2;
    let mut cuts = Vec::new();
    for m in m_lo..=m_hi {
        let j = (unit_draw(vd_seed::rng::child_seed(
            seed,
            STAIR_SALT,
            (key << 32) | (m as u64 & 0xffff_ffff),
        )) * Gf::TWO
            - Gf::ONE)
            * h;
        let b = y0 + (Gf::from_i64(m) + j) * dy;
        if b > y_lo && b < y_hi {
            cuts.push(b);
        }
    }
    if cuts.is_empty() {
        return None;
    }
    let mut bounds = vec![y_lo];
    bounds.extend(cuts);
    bounds.push(y_hi);
    let bins = bounds.len() - 1;
    let toward_b = |plane: [Gf; 3]| {
        if dot(plane, e.normal) >= Gf::ZERO {
            plane
        } else {
            neg(plane)
        }
    };
    // Each bin's ridge piece: a meridian where it stands (opening between the two rates at the bin's middle, and not
    // `forced` back to the edge's own line), the bisector otherwise.
    let ridge_of = |k: usize, forced: bool| -> Option<(Piece, bool)> {
        let (c0, s0) = polar_of(bounds[k]);
        let (c1, s1) = polar_of(bounds[k + 1]);
        let (cm, sm) = polar_of((bounds[k] + bounds[k + 1]) * Gf::HALF);
        let mid = bisector_at(e.normal, pole, arc.inside, cm, sm)?;
        let r = rate(mid);
        let opens = normal_rate(e, rel, mid) > Gf::ZERO;
        let start = if k == 0 {
            lo_v
        } else {
            bisector_at(e.normal, pole, arc.inside, c0, s0)?
        };
        let end = if k + 1 == bins {
            hi_v
        } else {
            bisector_at(e.normal, pole, arc.inside, c1, s1)?
        };
        if !forced && opens && r >= lo_mm && r <= hi_mm {
            let w = if k == 0 {
                azimuth(pole, lo_v)
            } else if k + 1 == bins {
                azimuth(pole, hi_v)
            } else {
                azimuth(pole, mid)
            };
            let at = |c: Gf, s: Gf| add(scale(pole, c), scale(w, s));
            return Some((
                Piece::Great {
                    plane: toward_b(unit(cross(pole, w))),
                    from: if k == 0 { lo_v } else { at(c0, s0) },
                    to: if k + 1 == bins { hi_v } else { at(c1, s1) },
                },
                true,
            ));
        }
        Some((
            Piece::Great {
                plane: e.normal,
                from: start,
                to: end,
            },
            false,
        ))
    };
    // ★ THE STAIRCASE STANDS WHERE ITS KITE HOLDS IT (the design's rule 2): a bin whose ridge or transforms would leave the
    // kite — near a triple junction, where the kite narrows to its vertex — keeps the edge's own line, until no piece leaves
    // (MEASURED on the home planet: every exit stood at a staircase's end bins). Never cut at the kite's side.
    let mut forced = vec![false; bins];
    loop {
        let mut ridge: Vec<Piece> = Vec::with_capacity(bins);
        let mut any = false;
        for (k, &f) in forced.iter().enumerate() {
            let (piece, stair) = ridge_of(k, f)?;
            any |= stair;
            ridge.push(piece);
        }
        if !any {
            return None;
        }
        let planes: Vec<[Gf; 3]> = ridge
            .iter()
            .map(|p| match *p {
                Piece::Great { plane, .. } | Piece::Small { axis: plane, .. } => plane,
            })
            .collect();
        // The pieces in order: each bin's ridge and the transform to the next on the small circle between them.
        let mut spans = Vec::with_capacity(bins);
        let mut owner = Vec::with_capacity(2 * bins);
        let mut pieces = Vec::with_capacity(2 * bins);
        for k in 0..bins {
            let start = pieces.len();
            pieces.push(ridge[k]);
            owner.push((k, k));
            if k + 1 < bins {
                let (Piece::Great { to: from, .. }, Piece::Great { from: to, .. }) =
                    (ridge[k], ridge[k + 1])
                else {
                    return None;
                };
                if length(sub(from, to)) > Gf::from_f64(1e-12) {
                    let (c, _) = polar_of(bounds[k + 1]);
                    // `b`'s side of the transform: a point just toward the pole lies in bin `k` (lower in `y`), whose plane
                    // says the side.
                    let middle = unit(add(from, to));
                    let inward = unit(sub(pole, scale(middle, dot(pole, middle))));
                    let probe = unit(add(middle, scale(inward, Gf::from_f64(1e-6))));
                    pieces.push(Piece::Small {
                        axis: pole,
                        cos_r: c,
                        from,
                        to,
                        b_toward_axis: dot(probe, planes[k]) >= Gf::ZERO,
                    });
                    owner.push((k, k + 1));
                }
            }
            spans.push((start, pieces.len()));
        }
        let curve = EdgeCurve {
            ends: arc.ends,
            sites,
            pieces,
            rule: SideRule::Bins {
                pole,
                y_ends: bounds[1..].to_vec(),
                planes,
                pieces: spans,
            },
        };
        let mut moved = false;
        for (k, &(a, b)) in owner.iter().enumerate() {
            if curve.piece_exits(k) > 0 {
                for bin in [a, b] {
                    if !forced[bin] {
                        forced[bin] = true;
                        moved = true;
                    }
                }
            }
        }
        if !moved {
            return Some(curve);
        }
    }
}

/// ★ G5: THE TRENCH ARC of a convergent edge `e` (the MARKED interim): the small circle through its two vertices, convex
/// toward the underthrusting plate `under` (0: `a`, 1: `b`), its radius drawn from Jarrard's table by the convergence rate's
/// class — `None` where the edge is no arc, does not close along its whole length, or the drawn circle is shorter than
/// half its chord (no circle passes through both ends: the edge stays straight there).
#[must_use]
pub fn trench_arc(
    e: &Edge,
    sites: [[Gf; 3]; 2],
    omega: [[Gf; 3]; 2],
    under: usize,
    seed: u64,
    radius_m: f64,
) -> Option<EdgeCurve> {
    let arc = e.arc?;
    let rel = sub(omega[1], omega[0]);
    let [v0, v1] = arc.ends;
    if [v0, arc.inside, v1]
        .iter()
        .any(|&p| normal_rate(e, rel, p) >= Gf::ZERO)
    {
        return None;
    }
    let v_mm = crate::belts::PLATE_SPEED_PER_SHARE_MM_YR;
    let closing_mm = normal_rate(e, rel, arc.inside).abs().to_f64() * v_mm;
    let table: &[f64] = if closing_mm < ARC_SPLIT_MM_YR {
        &ARC_RADII_SLOW_DEG
    } else {
        &ARC_RADII_FAST_DEG
    };
    let key = (u64::from(e.a) << 8) | u64::from(e.b);
    let pick = vd_seed::rng::child_seed(seed, ARC_SALT, key) % table.len() as u64;
    let r = Gf::from_f64(table[pick as usize] * EARTH_M_PER_DEG / radius_m);
    let cos_r = cos_series(r);
    let cos_2beta = dot(v0, v1);
    // cos β of the half chord, β < π/2 for an edge under a half turn.
    let cos_beta = ((Gf::ONE + cos_2beta) * Gf::HALF).greater(Gf::ZERO).sqrt();
    if cos_beta <= Gf::ZERO || cos_r >= cos_beta || r >= Gf::from_f64(std::f64::consts::PI) {
        return None;
    }
    // The centre on the bisecting circle of the two ends, `δ` from the chord's middle toward the overriding plate.
    let middle = unit(add(v0, v1));
    let cos_delta = cos_r / cos_beta;
    if cos_delta.abs() > Gf::ONE {
        return None;
    }
    let sin_delta = (Gf::ONE - cos_delta * cos_delta).sqrt();
    let over_is_b = under == 0;
    let side = if over_is_b { e.normal } else { neg(e.normal) };
    let centre = unit(add(scale(middle, cos_delta), scale(side, sin_delta)));
    Some(EdgeCurve {
        ends: arc.ends,
        sites,
        pieces: vec![Piece::Small {
            axis: centre,
            cos_r,
            from: v0,
            to: v1,
            b_toward_axis: over_is_b,
        }],
        rule: SideRule::Circle {
            centre,
            cos_r,
            inside_b: over_is_b,
        },
    })
}

/// The underthrusting plate of a closing pair (0: `a`, 1: `b`): the oceanic one under a continent; between two oceans the
/// lower-indexed (the land's own trench rule, `super::uplift_m`); between two continents the incoming one, the faster toward
/// the other at the edge's middle (the belts' pro side).
#[must_use]
pub fn underthrusting(e: &Edge, plates: &[Plate], omega: [[Gf; 3]; 2]) -> usize {
    let (a, b) = (&plates[usize::from(e.a)], &plates[usize::from(e.b)]);
    let (ca, cb) = (a.affinity >= Gf::ZERO, b.affinity >= Gf::ZERO);
    match (ca, cb) {
        (true, false) => 1,
        (false, true) => 0,
        (false, false) => 0,
        (true, true) => {
            let m = e.middle();
            let a_toward = dot(cross(omega[0], m), e.normal);
            let b_toward = -dot(cross(omega[1], m), e.normal);
            usize::from(b_toward > a_toward)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::land::edges::PlateEdges;

    fn gf(v: f64) -> Gf {
        Gf::from_f64(v)
    }

    fn plate(site: [f64; 3], drift: [f64; 3], affinity: f64) -> Plate {
        Plate {
            site: unit(site.map(gf)),
            drift: drift.map(gf),
            affinity: gf(affinity),
            age: Gf::HALF,
            crust_scatter: Gf::ONE,
        }
    }

    #[test]
    fn cos_by_its_series() {
        for x in [0.0, 0.3, 1.0, 2.5, std::f64::consts::PI] {
            assert!((cos_series(gf(x)).to_f64() - x.cos()).abs() < 1e-12);
        }
    }

    /// Four plates round the equator and one at each pole; plates 0 and 1 pull apart obliquely.
    fn opening() -> Vec<Plate> {
        vec![
            plate([1.0, -0.4, 0.0], [0.0, -0.45, 0.2], -1.0),
            plate([1.0, 0.4, 0.0], [0.0, 0.45, 0.2], -1.0),
            plate([-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], -1.0),
            plate([0.0, 0.0, 1.0], [0.0, 0.0, 0.0], -1.0),
            plate([0.0, 0.0, -1.0], [0.0, 0.0, 0.0], -1.0),
        ]
    }

    #[test]
    fn a_staircase_runs_from_vertex_to_vertex_inside_its_kite() {
        let plates = opening();
        let t = PlateEdges::of(&plates);
        let e = t.between(0, 1).expect("the pair shares an edge");
        let curve = staircase(
            e,
            [plates[0].site, plates[1].site],
            [t.omega[0], t.omega[1]],
            7,
            6.371e6,
        )
        .expect("the pair opens fast enough");
        let arc = e.arc.expect("an arc");
        // The first piece starts at a vertex and the last ends at the other.
        let ends = |p: &Piece| match *p {
            Piece::Great { from, to, .. } | Piece::Small { from, to, .. } => (from, to),
        };
        let (first, _) = ends(&curve.pieces[0]);
        let (_, last) = ends(&curve.pieces[curve.pieces.len() - 1]);
        let at_vertex = |x: [Gf; 3]| arc.ends.iter().any(|v| length(sub(*v, x)).to_f64() < 1e-9);
        assert!(at_vertex(first) && at_vertex(last));
        assert!(curve.pieces.len() >= 3, "{}", curve.pieces.len());
        assert_eq!(curve.exits(), 0);
        // The sites stand on their own sides.
        assert!(!curve.side_b(plates[0].site));
        assert!(curve.side_b(plates[1].site));
        // Every ridge piece opens and every transform slides, under the pair's own motion.
        let rel = sub(t.omega[1], t.omega[0]);
        for p in &curve.pieces {
            let (from, to) = ends(p);
            let m = unit(add(from, to));
            let (_, q, n) = p.reach(m);
            let dv = cross(rel, q);
            let (normal, along) = (dot(dv, n).to_f64(), length(dv).to_f64());
            match p {
                Piece::Great { .. } => assert!(normal >= 0.0, "{normal}"),
                Piece::Small { .. } => assert!(normal.abs() < 1e-9 * along.max(1.0), "{normal}"),
            }
        }
    }

    #[test]
    fn a_trench_arc_bulges_toward_the_underthrusting_plate() {
        // A short edge on the plane y = 0 near +x between a continent (plate 0, at +y) and an ocean (plate 1, at −y) that
        // turns about +z at 0.9 of a share a radian: at the edge it moves 0.9·x toward +y, into the continent, at ~89 mm/yr
        // (Jarrard's faster class, every radius past the half chord).
        let (v0, v1) = (
            unit([gf(1.0), gf(0.0), gf(0.1)]),
            unit([gf(1.0), gf(0.0), gf(-0.1)]),
        );
        let e = Edge {
            a: 0,
            b: 1,
            normal: [gf(0.0), gf(-1.0), gf(0.0)],
            arc: Some(crate::land::edges::Arc {
                ends: [v0, v1],
                inside: [gf(1.0), gf(0.0), gf(0.0)],
            }),
        };
        let plates = vec![
            plate([1.0, 0.35, 0.0], [0.0, 0.0, 0.0], 1.0),
            plate([1.0, -0.35, 0.0], [0.0, 0.0, 0.0], -1.0),
        ];
        let omega = [[Gf::ZERO; 3], [gf(0.0), gf(0.0), gf(0.9)]];
        let under = underthrusting(&e, &plates, omega);
        assert_eq!(under, 1);
        for seed in 0..8 {
            let curve = trench_arc(
                &e,
                [plates[0].site, plates[1].site],
                omega,
                under,
                seed,
                6.371e6,
            )
            .expect("a faster arc's radius passes the half chord");
            // The arc's middle stands on the ocean's side (y < 0), and the arc runs from vertex to vertex inside its kite.
            let (_, q, _) = curve.reach([gf(1.0), gf(-0.05), gf(0.0)]);
            assert!(q[1].to_f64() < 0.0, "{q:?}");
            assert_eq!(curve.exits(), 0);
            // The continent's site is the continent's, the ocean's site the ocean's.
            assert!(!curve.side_b(plates[0].site));
            assert!(curve.side_b(plates[1].site));
        }
    }
}
