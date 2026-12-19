//! A 128 m tile's centre in the body's frame (metres, on the ladder's radius): `cargo run --example tile_centre -- f tx ty`.
use vd_seed::bend::Face;
fn main() {
    let a: Vec<i64> = std::env::args().skip(1).map(|v| v.parse().expect("a number")).collect();
    let body = vd_bins::home_body(vd_bins::DEV.universe_seed).expect("the home planet");
    let lattice = body.macro_lattice().expect("a lattice");
    let face = Face::from_index(a[0] as u8).expect("a face");
    let shift = vd_terrain::fine::level::FineLevel::L1.tile_nodes_shift();
    let node = lattice.index(face, ((a[1] as i32) << shift) + 4, ((a[2] as i32) << shift) + 4);
    let d = lattice.direction(node);
    let v = [d[0].raw() as f64, d[1].raw() as f64, d[2].raw() as f64];
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let r = body.ladder().radius_m();
    println!("{:.1},{:.1},{:.1}", v[0] / len * r, v[1] / len * r, v[2] / len * r);
}
