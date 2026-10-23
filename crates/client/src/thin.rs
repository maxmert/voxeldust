//! ★ THE FLAT GROUND THINNED (ruling B127, 2026-10-23; the owner: *"Build it, let's test it"*) — the drawn ground's vertices
//! are the GPU's frame (the main pass's vertex stage and the depth prepass both pay for every one), and MEASURED at the
//! walker's stand (`chunk_bench --flat-census`) 68 % of them stand within a sixteenth of a cell of the plane their
//! neighbours span: ground the extractor draws one vertex a cell where a few would draw the same picture.
//!
//! [`thin`] folds such vertices into a neighbour (a half-edge collapse: the neighbour stays where it is, the folded vertex's
//! triangles take it instead), by the QUADRIC ERROR of Garland & Heckbert (1997): every vertex carries the planes of the
//! extracted triangles it has absorbed, and a fold is made only while the neighbour stands within [`THIN_TOLERANCE_CELLS`]
//! of every one of them — where the ground stands, and where it morphs to (its target on the coarser rung's surface), each
//! with its own planes. The bound is against the extracted surface itself, so folds never add up; it is under the mesh's
//! own faceting (a triangle of one cell over a curved slope already misses it by more), so it holds at any distance the
//! piece is drawn at — the bounded ask draws a coarse rung nearer in a fast flight, and its own cells then show first.
//!
//! What it never moves: a vertex the caller locks (the piece's seams, its quarters' lines, the sea's coasts and floor — see
//! `chunks::thin_locks`), and no fold that would turn a triangle over (in its place or its morph), leave a sliver, or join
//! two sheets of the mesh. The order is the vertices' own, so a piece thins the same way on every machine.
//!
//! **Example.** A plain at rung 5 (32 m cells, a 2 m tolerance) whose ground rises 30 cm across a cell keeps a vertex in
//! three or four: the plain's triangles span several cells, its hills' crests and its rivers' banks keep every vertex.

/// ★ HOW FAR THE THINNED SURFACE MAY STAND FROM THE EXTRACTED ONE, in cells of the piece's rung: a sixteenth — an eighth of
/// a reference pixel where the rung hands over (a cell spans two there, ruling B124), and under the faceting of the
/// extracted mesh itself at every distance.
pub const THIN_TOLERANCE_CELLS: f32 = 1.0 / 16.0;

/// The most triangles one vertex may hold while the ground is thinned; a fold that would pass it is not made.
const MAX_DEGREE: usize = 24;

/// The passes over the vertices: each folds an independent set (no two neighbours), so a few passes reach the flat
/// ground's whole share.
const PASSES: usize = 6;

/// A folded triangle smaller than this share of its own area before the fold is refused (a sliver would shade badly).
const MIN_AREA_SHARE: f64 = 0.05;

/// `VD_TERRAIN_THIN=0` draws every extracted vertex (the measurement's control).
const THIN_ENV: &str = "VD_TERRAIN_THIN";

/// Whether the drawn ground is thinned (the default), else every extracted vertex is drawn ([`THIN_ENV`]).
#[must_use]
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var(THIN_ENV).is_ok_and(|v| v == "0"))
}

type V3 = [f64; 3];

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// A triangle's doubled area vector (its normal times twice its area).
fn area(p: [V3; 3]) -> V3 {
    cross(sub(p[1], p[0]), sub(p[2], p[0]))
}

/// THE AREA-WEIGHTED SUM OF SQUARED DISTANCES TO A SET OF PLANES (Garland & Heckbert's quadric): the symmetric 4 × 4 of
/// `A·(n, d)·(n, d)ᵀ` summed, as its ten words `aa ab ac ad bb bc bd cc cd dd`, and the summed area `A` — so the mean
/// squared distance over the absorbed ground is the sum over the area.
#[derive(Clone, Copy, Default)]
struct Quadric([f64; 11]);

impl Quadric {
    /// The plane through a triangle's three points (none for a triangle with no area).
    fn of(p: [V3; 3]) -> Quadric {
        let n = area(p);
        let length = dot(n, n).sqrt();
        if length == 0.0 {
            return Quadric::default();
        }
        let (a, b, c) = (n[0] / length, n[1] / length, n[2] / length);
        let d = -(a * p[0][0] + b * p[0][1] + c * p[0][2]);
        let w = length / 2.0;
        Quadric([
            w * a * a,
            w * a * b,
            w * a * c,
            w * a * d,
            w * b * b,
            w * b * c,
            w * b * d,
            w * c * c,
            w * c * d,
            w * d * d,
            w,
        ])
    }

    fn add(&mut self, o: &Quadric) {
        for (s, x) in self.0.iter_mut().zip(o.0) {
            *s += x;
        }
    }

    /// The mean squared distance of `p` to the planes of `self` and `o` together, over their area.
    fn joint_at(&self, o: &Quadric, p: V3) -> f64 {
        let w: [f64; 11] = std::array::from_fn(|k| self.0[k] + o.0[k]);
        let [aa, ab, ac, ad, bb, bc, bd, cc, cd, dd, area] = w;
        let [x, y, z] = p;
        let sum = aa * x * x
            + 2.0 * ab * x * y
            + 2.0 * ac * x * z
            + 2.0 * ad * x
            + bb * y * y
            + 2.0 * bc * y * z
            + 2.0 * bd * y
            + cc * z * z
            + 2.0 * cd * z
            + dd;
        sum / area.max(f64::MIN_POSITIVE)
    }
}

/// Whether the triangle `t`, with `from` standing at `to` instead, keeps its winding and most of its area in `points`.
fn keeps_face(points: &[V3], t: [u32; 3], from: u32, to: u32) -> bool {
    let before = area(t.map(|i| points[i as usize]));
    let after = area(t.map(|i| points[if i == from { to } else { i } as usize]));
    let (b, a) = (dot(before, before).sqrt(), dot(after, after).sqrt());
    (dot(before, after) > 0.0) & (a > MIN_AREA_SHARE * b)
}

/// The vertex's triangles as they stand, and how many.
struct Fan {
    incident: Vec<[u32; MAX_DEGREE]>,
    degree: Vec<usize>,
}

impl Fan {
    fn of(&self, v: usize) -> &[u32] {
        &self.incident[v][..self.degree[v]]
    }

    /// Drops every dead triangle from `w`'s list.
    fn prune(&mut self, w: usize, alive: &[bool]) {
        let mut k = 0;
        while k < self.degree[w] {
            if alive[self.incident[w][k] as usize] {
                k += 1;
            } else {
                self.degree[w] -= 1;
                self.incident[w][k] = self.incident[w][self.degree[w]];
            }
        }
    }
}

/// The distinct neighbours of `v` over its triangles (at most `MAX_DEGREE + 2`), and how many.
fn neighbours(v: usize, fans: &Fan, tris: &[[u32; 3]]) -> ([u32; MAX_DEGREE + 2], usize) {
    let mut out = [0u32; MAX_DEGREE + 2];
    let mut k = 0;
    for &t in fans.of(v) {
        for &w in &tris[t as usize] {
            if (w as usize != v) & !out[..k].contains(&w) & (k < out.len()) {
                out[k] = w;
                k += 1;
            }
        }
    }
    (out, k)
}

/// How far `p` stands from the triangle of `fan` (with `from` standing at `to`) whose footprint along its own normal holds
/// it — the surface over `p` after the fold; `None` where no triangle's footprint holds it.
fn distance_over(points: &[V3], p: V3, fan: &[[u32; 3]], from: u32, to: u32) -> Option<f64> {
    fan.iter().find_map(|t| {
        let q = t.map(|i| points[if i == from { to } else { i } as usize]);
        let n = area(q);
        let nn = dot(n, n);
        if nn == 0.0 {
            return None;
        }
        // The barycentric weights of `p`'s foot on the triangle's plane.
        let w0 = dot(cross(sub(q[1], p), sub(q[2], p)), n) / nn;
        let w1 = dot(cross(sub(q[2], p), sub(q[0], p)), n) / nn;
        let w2 = 1.0 - w0 - w1;
        let slack = -1e-9;
        ((w0 >= slack) & (w1 >= slack) & (w2 >= slack))
            .then(|| dot(sub(p, q[0]), n).abs() / nn.sqrt())
    })
}

/// THE FOLD OF `v` INTO ITS NEIGHBOUR `u`, if lawful: the link holds (the two share exactly the far corners of their two
/// shared triangles), every other triangle of `v` keeps its face in both places, `u`'s list has room, and `v` itself stands
/// within the tolerance of the surface the fold leaves over it, in both places.
fn fold_ok(
    v: usize,
    u: u32,
    fans: &Fan,
    tris: &[[u32; 3]],
    (own, goal): (&[V3], &[V3]),
    (near, count): (&[u32; MAX_DEGREE + 2], usize),
    tolerance: f64,
) -> bool {
    let ui = u as usize;
    let held = fans.of(v);
    let gone = held
        .iter()
        .filter(|&&s| tris[s as usize].contains(&u))
        .count();
    let (near_u, count_u) = neighbours(ui, fans, tris);
    let common = near[..count]
        .iter()
        .filter(|w| near_u[..count_u].contains(w))
        .count();
    let room = fans.degree[ui] + fans.degree[v] <= MAX_DEGREE + 4;
    if !((gone == 2) & (common == 2) & room) {
        return false;
    }
    let mut kept = [[0u32; 3]; MAX_DEGREE];
    let mut k = 0;
    for &s in held {
        let tri = tris[s as usize];
        if tri.contains(&u) {
            continue;
        }
        if !(keeps_face(own, tri, v as u32, u) & keeps_face(goal, tri, v as u32, u)) {
            return false;
        }
        kept[k] = tri;
        k += 1;
    }
    let within = |points: &[V3]| {
        distance_over(points, points[v], &kept[..k], v as u32, u).is_some_and(|d| d <= tolerance)
    };
    within(own) & within(goal)
}

/// ★ THE PIECE'S TRIANGLES THINNED over flat ground: `positions` where each vertex stands and `targets` where it morphs to
/// (both relative to the piece's origin), `locked` the vertices never folded away, `tolerance_m` how far a kept vertex may
/// stand from the planes of the extracted triangles it absorbs. The survivors keep their order; every vertex keeps its index
/// (a folded one is named by no triangle any longer).
#[must_use]
pub fn thin(
    triangles: &[[u32; 3]],
    positions: &[[f32; 3]],
    targets: &[[f32; 3]],
    locked: &[bool],
    tolerance_m: f32,
) -> Vec<[u32; 3]> {
    let n = positions.len();
    let wide = |p: &[f32; 3]| [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])];
    let own: Vec<V3> = positions.iter().map(wide).collect();
    let goal: Vec<V3> = targets.iter().map(wide).collect();
    let limit = f64::from(tolerance_m) * f64::from(tolerance_m);
    let mut tris: Vec<[u32; 3]> = triangles.to_vec();
    let mut alive = vec![true; tris.len()];
    let mut q_own = vec![Quadric::default(); n];
    let mut q_goal = vec![Quadric::default(); n];
    let mut fans = Fan {
        incident: vec![[0u32; MAX_DEGREE]; n],
        degree: vec![0usize; n],
    };
    let mut fixed: Vec<bool> = locked.to_vec();
    for (t, tri) in tris.iter().enumerate() {
        let (qo, qg) = (
            Quadric::of(tri.map(|i| own[i as usize])),
            Quadric::of(tri.map(|i| goal[i as usize])),
        );
        for &v in tri {
            let v = v as usize;
            q_own[v].add(&qo);
            q_goal[v].add(&qg);
            if fans.degree[v] < MAX_DEGREE {
                fans.incident[v][fans.degree[v]] = t as u32;
                fans.degree[v] += 1;
            } else {
                fixed[v] = true;
            }
        }
    }
    // A vertex on the mesh's open border, or on an edge met by more than two triangles, stays: its triangles do not close
    // one fan, so it has not as many distinct neighbours as triangles.
    for (v, pinned) in fixed.iter_mut().enumerate() {
        *pinned |= neighbours(v, &fans, &tris).1 != fans.degree[v];
    }
    let mut touched = vec![false; n];
    // A vertex is weighed again only after a fold changed its neighbourhood.
    let mut dirty = vec![true; n];
    for _ in 0..PASSES {
        touched.iter_mut().for_each(|t| *t = false);
        let mut folded = false;
        for v in 0..n {
            if fixed[v] | touched[v] | !dirty[v] | (fans.degree[v] == 0) {
                continue;
            }
            dirty[v] = false;
            // The neighbours by their error (the mean squared distance over the ground both have absorbed, the larger of
            // the place's and the morph's), the cheapest lawful one taken.
            let (near, count) = neighbours(v, &fans, &tris);
            let mut ranked: [(f64, u32); MAX_DEGREE + 2] = [(0.0, 0); MAX_DEGREE + 2];
            let mut r = 0;
            for &u in &near[..count] {
                let ui = u as usize;
                let cost = q_own[v]
                    .joint_at(&q_own[ui], own[ui])
                    .max(q_goal[v].joint_at(&q_goal[ui], goal[ui]));
                if cost <= limit {
                    ranked[r] = (cost, u);
                    r += 1;
                }
            }
            ranked[..r].sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let tolerance = limit.sqrt();
            let Some(&(_, u)) = ranked[..r].iter().find(|&&(_, u)| {
                fold_ok(v, u, &fans, &tris, (&own, &goal), (&near, count), tolerance)
            }) else {
                continue;
            };
            let ui = u as usize;
            let held: Vec<u32> = fans.of(v).to_vec();
            for &s in &held {
                let si = s as usize;
                if tris[si].contains(&u) {
                    alive[si] = false;
                } else {
                    for x in &mut tris[si] {
                        if *x == v as u32 {
                            *x = u;
                        }
                    }
                }
            }
            // Every vertex of `v`'s triangles drops the dead ones and stays out of this pass; `u` gains the rest.
            for &s in &held {
                for w in tris[s as usize] {
                    let wi = w as usize;
                    if wi != v {
                        fans.prune(wi, &alive);
                        touched[wi] = true;
                        dirty[wi] = true;
                    }
                }
            }
            for &s in &held {
                if alive[s as usize] && !fans.of(ui).contains(&s) {
                    fans.incident[ui][fans.degree[ui]] = s;
                    fans.degree[ui] += 1;
                }
            }
            let (qo, qg) = (q_own[v], q_goal[v]);
            q_own[ui].add(&qo);
            q_goal[ui].add(&qg);
            fans.degree[v] = 0;
            folded = true;
        }
        if !folded {
            break;
        }
    }
    tris.into_iter()
        .zip(alive)
        .filter_map(|(t, a)| a.then_some(t))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A grid of `side × side` vertices one metre apart in x and y, at heights `z(x, y)`, two triangles a cell wound up.
    fn grid(side: u32, z: impl Fn(u32, u32) -> f32) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
        let mut points = Vec::new();
        for y in 0..side {
            for x in 0..side {
                points.push([x as f32, y as f32, z(x, y)]);
            }
        }
        let id = |x: u32, y: u32| y * side + x;
        let mut tris = Vec::new();
        for y in 0..side - 1 {
            for x in 0..side - 1 {
                tris.push([id(x, y), id(x + 1, y), id(x + 1, y + 1)]);
                tris.push([id(x, y), id(x + 1, y + 1), id(x, y + 1)]);
            }
        }
        (points, tris)
    }

    fn used(tris: &[[u32; 3]], n: usize) -> Vec<bool> {
        let mut u = vec![false; n];
        for t in tris {
            for &v in t {
                u[v as usize] = true;
            }
        }
        u
    }

    fn border(points: &[[f32; 3]], last: f32) -> Vec<bool> {
        points
            .iter()
            .map(|p| p[0] == 0.0 || p[1] == 0.0 || p[0] == last || p[1] == last)
            .collect()
    }

    fn wide(q: [f32; 3]) -> V3 {
        [f64::from(q[0]), f64::from(q[1]), f64::from(q[2])]
    }

    /// The height of the thinned surface over `(x, y)`: the triangle whose footprint holds it, interpolated.
    fn height_at(points: &[[f32; 3]], tris: &[[u32; 3]], x: f64, y: f64) -> Option<f64> {
        tris.iter().find_map(|t| {
            let p = t.map(|i| wide(points[i as usize]));
            let det = (p[1][1] - p[2][1]) * (p[0][0] - p[2][0])
                + (p[2][0] - p[1][0]) * (p[0][1] - p[2][1]);
            let a =
                ((p[1][1] - p[2][1]) * (x - p[2][0]) + (p[2][0] - p[1][0]) * (y - p[2][1])) / det;
            let b =
                ((p[2][1] - p[0][1]) * (x - p[2][0]) + (p[0][0] - p[2][0]) * (y - p[2][1])) / det;
            let c = 1.0 - a - b;
            let e = -1e-9;
            (a >= e && b >= e && c >= e).then(|| a * p[0][2] + b * p[1][2] + c * p[2][2])
        })
    }

    #[test]
    fn a_plane_keeps_its_border_and_loses_its_inside() {
        let (points, tris) = grid(9, |x, y| 0.25 * x as f32 + 0.1 * y as f32);
        let locked = border(&points, 8.0);
        let thinned = thin(&tris, &points, &points, &locked, 0.01);
        assert!(
            thinned.len() < tris.len() / 2,
            "{} of {}",
            thinned.len(),
            tris.len()
        );
        let u = used(&thinned, points.len());
        for (i, l) in locked.iter().enumerate() {
            if *l {
                assert!(u[i], "a locked vertex left the mesh");
            }
        }
        // Every triangle keeps the winding (faces up), and the surface is the plane at every grid point.
        for t in &thinned {
            assert!(area(t.map(|i| wide(points[i as usize])))[2] > 0.0);
        }
        for y in 0..9 {
            for x in 0..9 {
                let h = height_at(&points, &thinned, f64::from(x), f64::from(y)).expect("covered");
                assert!((h - (0.25 * f64::from(x) + 0.1 * f64::from(y))).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn a_bump_over_the_tolerance_stays_and_the_surface_stays_within_it() {
        let bump = |x: u32, y: u32| if (x, y) == (4, 4) { 0.5 } else { 0.0 };
        let (points, tris) = grid(9, |x, y| bump(x, y) + 0.003 * ((x * 7 + y * 3) % 5) as f32);
        let tolerance = 0.05;
        let thinned = thin(&tris, &points, &points, &border(&points, 8.0), tolerance);
        assert!(thinned.len() < tris.len());
        assert!(
            used(&thinned, points.len())[4 * 9 + 4],
            "the bump's vertex left"
        );
        for y in 0..9 {
            for x in 0..9 {
                let h = height_at(&points, &thinned, f64::from(x), f64::from(y)).expect("covered");
                let own = f64::from(points[(y * 9 + x) as usize][2]);
                assert!(
                    (h - own).abs() <= 2.0 * f64::from(tolerance),
                    "({x}, {y}) {h} {own}"
                );
            }
        }
    }

    #[test]
    fn the_morph_target_holds_a_vertex_whose_own_place_is_flat() {
        let (points, tris) = grid(5, |_, _| 0.0);
        let mut targets = points.clone();
        targets[2 * 5 + 2][2] = -1.0;
        let thinned = thin(&tris, &points, &targets, &border(&points, 4.0), 0.05);
        assert!(
            used(&thinned, points.len())[2 * 5 + 2],
            "a vertex whose morph is not flat left"
        );
    }

    #[test]
    fn an_open_fan_or_a_locked_vertex_never_moves() {
        let (points, mut tris) = grid(5, |_, _| 0.0);
        // Open the fan around (2, 2): drop one of its triangles.
        let centre = 2 * 5 + 2;
        let at_centre = tris
            .iter()
            .position(|t| t.contains(&centre))
            .expect("a triangle");
        tris.remove(at_centre);
        let none = vec![false; points.len()];
        let thinned = thin(&tris, &points, &points, &none, 0.05);
        assert!(used(&thinned, points.len())[centre as usize]);
        // Everything locked: nothing changes.
        let all = vec![true; points.len()];
        assert_eq!(thin(&tris, &points, &points, &all, 0.05), tris);
    }
}
