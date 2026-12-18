//! ★ A PIECE'S CORNERS (2026-12-14, the far rungs' straight lines: a still's pieces drawn over it): for each `face,rung,x,y` on stdin,
//! the unit directions of its four corners and its centre in the home planet's frame, one line a piece.
//!
//! `echo "NegZ,12,0,28" | cargo run --release -p vd-bins --example piece_corners`

use std::io::BufRead as _;

use vd_seed::bend::Face;
use vd_terrain::chunk::CHUNK_EDGE;

fn main() {
    let body = vd_bins::home_body(vd_bins::DEV.universe_seed).expect("the home planet");
    for line in std::io::stdin().lock().lines() {
        let line = line.expect("a line");
        let f: Vec<&str> = line.trim().split(',').collect();
        // (`dir,x,y,z`: the node a direction stands over — its face, column and row.)
        if f.len() == 4 && f[0] == "dir" {
            let v: Vec<f64> = f[1..].iter().map(|x| x.parse().expect("a number")).collect();
            let d = [v[0], v[1], v[2]];
            let face = vd_seed::bend::face_of(d);
            let basis = vd_seed::bend::BASIS[face.index() as usize];
            let axis = |a: [i8; 3]| d[0] * f64::from(a[0]) + d[1] * f64::from(a[1]) + d[2] * f64::from(a[2]);
            let n = axis(basis.n);
            let edge = body.macro_lattice().expect("a lattice").edge;
            let i = vd_seed::ladder::index_of(vd_seed::bend::unbend(axis(basis.u) / n), edge);
            let j = vd_seed::ladder::index_of(vd_seed::bend::unbend(axis(basis.v) / n), edge);
            println!("{} {face:?} {i} {j}", line.trim());
            continue;
        }
        // (`node,face,i,j`: one node's direction, its cell's centre.)
        if f.len() == 4 && f[0] == "node" {
            let face = Face::ALL.into_iter().find(|x| format!("{x:?}") == f[1]).expect("a face");
            let edge = f64::from(body.macro_lattice().expect("a lattice").edge);
            let p = |c: f64| 2.0 * c / edge - 1.0;
            let (i, j): (f64, f64) = (f[2].parse().expect("i"), f[3].parse().expect("j"));
            let d = vd_seed::bend::direction(face, p(i + 0.5), p(j + 0.5));
            println!("{} {:.6} {:.6} {:.6}", line.trim(), d[0], d[1], d[2]);
            continue;
        }
        if f.len() != 4 {
            continue;
        }
        let face = Face::ALL.into_iter().find(|x| format!("{x:?}") == f[0]).expect("a face");
        let (rung, x, y): (u8, i32, i32) = (f[1].parse().expect("rung"), f[2].parse().expect("x"), f[3].parse().expect("y"));
        let n = f64::from(body.ladder().cells_per_edge(rung));
        let e = CHUNK_EDGE as f64;
        let p = |c: f64| (2.0 * c / n - 1.0).clamp(-1.0, 1.0);
        let at = |i: f64, j: f64| vd_seed::bend::direction(face, p(i), p(j));
        let (x0, y0) = (f64::from(x) * e, f64::from(y) * e);
        let pts = [at(x0, y0), at(x0 + e, y0), at(x0 + e, y0 + e), at(x0, y0 + e), at(x0 + e / 2.0, y0 + e / 2.0)];
        let s: Vec<String> = pts.iter().map(|d| format!("{:.6} {:.6} {:.6}", d[0], d[1], d[2])).collect();
        println!("{} {}", line.trim(), s.join(" "));
    }
}
