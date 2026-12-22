//! ★ WHICH STORED FINE TILES WERE SOLVED WITHOUT THE RIVERS' LAWS (found 2026-12-22). Until that day a planet's shard whose climate record
//! was computed again over a stored world (every change of the record's version) solved the tiles asked of it in those minutes without
//! the climate, and stored them under the same key as every other tile: channels carry the record's seasons' water, so such a tile has
//! other rivers than its neighbours. Its mark in the store: a raw solve by the laws keeps the list of its rivers' links wherever a
//! channel stands in it; a solve without them tints the same cells with a narrower river's share and keeps no list.
//!
//! Reads a realm store (the cluster down; a clone is enough) and prints, under every input word and level: the raw tiles, those with a
//! river list, those with neither list nor river (sea, a dry plain), and the marked ones; with a second argument the marked tiles are
//! written to that file, one `level face tx ty` a line; with a third every finished, far and far words' tile is written to that one,
//! one `form level face tx ty` a line, a 128 m tile with the directions of its four corner nodes after it (the ground solved whole,
//! the ground known from afar: what a far picture is drawn from).
//!
//! `VD_REALM_STORE=<home planet store> cargo run --release -p vd-bins --example raw_forms [-- <list file> [<held file>]]`

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicUsize, Ordering};

use vd_core::pose::RealmId;
use vd_seed::bend::Face;
use vd_sim::io::Store as _;
use vd_sim::stub::built_store::{
    FineAt, FineForm, decode_fine_part, fine_word_range, fine_words, read_fine_record,
};
use vd_terrain::fine::finish::block_keys;
use vd_terrain::fine::l1::TileKey;
use vd_terrain::fine::level::{FineLevel, LevelGeom};
use vd_terrain::fine::tile::{RIVER_RAW_FORM, WET_FULL, decode_raw_water};

const UNIVERSE: u64 = vd_bins::DEV.universe_seed;

/// How many reads wait for the disk at once (a store's reads are short and many; the solves' cores are not used).
const READERS: usize = 64;

/// `work` over `0..jobs`, [`READERS`] at a time; the answers in the jobs' order.
fn each<T: Send>(jobs: usize, work: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let mut out: Vec<(usize, T)> = std::thread::scope(|s| {
        let readers: Vec<_> = (0..READERS)
            .map(|_| {
                s.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let job = next.fetch_add(1, Ordering::Relaxed);
                        if job >= jobs {
                            return mine;
                        }
                        mine.push((job, work(job)));
                    }
                })
            })
            .collect();
        readers
            .into_iter()
            .flat_map(|r| r.join().expect("a reader ends"))
            .collect()
    });
    out.sort_by_key(|(job, _)| *job);
    out.into_iter().map(|(_, answer)| answer).collect()
}

/// Every tile stored under `input` in `form` at `level`, with the first byte of its record: one bounded read a tile, a face's
/// columns of tiles read side by side.
fn stored(
    store: &vd_io_prod::store::RedbStore,
    form: FineForm,
    input: u64,
    geom: LevelGeom,
) -> Vec<(TileKey, u8)> {
    let across = (geom.n >> geom.ts) as usize;
    each(6 * across, |job| {
        stored_in(
            store,
            form,
            input,
            geom.level.id(),
            (job / across) as u8,
            (job % across) as u32,
        )
    })
    .concat()
}

/// The tiles of one column of one face (see [`stored`]).
fn stored_in(
    store: &vd_io_prod::store::RedbStore,
    form: FineForm,
    input: u64,
    level: u8,
    face: u8,
    tx: u32,
) -> Vec<(TileKey, u8)> {
    let (mut from, _) = fine_word_range(form, input);
    from.extend_from_slice(&[level, face]);
    let mut to = from.clone();
    from.extend_from_slice(&tx.to_be_bytes());
    to.extend_from_slice(&(tx + 1).to_be_bytes());
    let at = from.len();
    let mut out = Vec::new();
    while let Some((key, value)) = store.range(&from, &to, 1).into_iter().next() {
        let ty = u32::from_be_bytes(key[at..at + 4].try_into().expect("ty"));
        let head = decode_fine_part(&value)
            .ok()
            .and_then(|p| p.bytes.first().copied())
            .unwrap_or(0);
        out.push((
            TileKey {
                face: Face::from_index(face).expect("a face"),
                tx: tx as i32,
                ty: ty as i32,
            },
            head,
        ));
        from.truncate(at);
        from.extend_from_slice(&(ty + 1).to_be_bytes());
    }
    out
}

/// What a raw tile's record says of its rivers.
enum Rivers {
    Listed,
    Dry,
    Unlisted,
    Refused,
}

fn main() {
    let list = std::env::args().nth(1);
    let held_list = std::env::args().nth(2);
    let body = vd_bins::home_body(UNIVERSE).expect("the home planet");
    let lattice = body.macro_lattice().expect("a lattice");
    let env = vd_bins::process_env();
    let store = vd_bins::open_realm_store(&env, RealmId::Planet(body.seed()))
        .expect("the store opens")
        .expect("VD_REALM_STORE names the home planet's store file");
    let mut lines = Vec::new();
    let mut held_lines = Vec::new();
    for word in fine_words(&store, FineForm::Raw).expect("the words") {
        for level in FineLevel::ALL {
            let geom = LevelGeom::of(level, &body, &lattice).expect("the level applies");
            let raws = stored(&store, FineForm::Raw, word, geom);
            if raws.is_empty() {
                continue;
            }
            let read = each(raws.len(), |i| {
                let (key, head) = raws[i];
                if head == RIVER_RAW_FORM {
                    return Rivers::Listed;
                }
                let at = FineAt {
                    form: FineForm::Raw,
                    input: word,
                    level: level.id(),
                    face: key.face.index(),
                    tx: key.tx as u32,
                    ty: key.ty as u32,
                };
                let planes = read_fine_record(&store, &at)
                    .ok()
                    .flatten()
                    .and_then(|b| decode_raw_water(&b, key, geom));
                match planes {
                    None => Rivers::Refused,
                    Some(p) if p[2].v.iter().any(|&w| w > 0 && w < WET_FULL) => Rivers::Unlisted,
                    Some(_) => Rivers::Dry,
                }
            });
            let count = |is: fn(&Rivers) -> bool| read.iter().filter(|r| is(r)).count();
            let marked: Vec<TileKey> = raws
                .iter()
                .zip(&read)
                .filter(|(_, r)| matches!(r, Rivers::Unlisted))
                .map(|((key, _), _)| *key)
                .collect();
            println!(
                "word {word:#018x} level {}: raw tiles {}, with a river list {}, no river at all {}, a river and NO list {}, \
                 refused {}",
                level.id(),
                raws.len(),
                count(|r| matches!(r, Rivers::Listed)),
                count(|r| matches!(r, Rivers::Dry)),
                marked.len(),
                count(|r| matches!(r, Rivers::Refused)),
            );
            // The finished tiles that read a marked raw tile (its 3 × 3 block), as they stand in the store.
            let near: BTreeSet<TileKey> = marked
                .iter()
                .flat_map(|&k| block_keys(k, geom).into_iter().flatten())
                .collect();
            for form in [FineForm::Finished, FineForm::Far, FineForm::FarWords] {
                let held: BTreeSet<TileKey> = stored(&store, form, word, geom)
                    .into_iter()
                    .map(|(k, _)| k)
                    .collect();
                println!(
                    "    {form:?}: {} stored, {} of them read a marked raw tile",
                    held.len(),
                    held.intersection(&near).count()
                );
                held_lines.extend(held.iter().map(|k| {
                    let (id, face) = (level.id(), k.face.index());
                    let corners = if level == FineLevel::L1 {
                        let shift = level.tile_nodes_shift();
                        let ends = |t: i32| [t << shift, ((t + 1) << shift) - 1];
                        let ([w, e], [s, n]) = (ends(k.tx), ends(k.ty));
                        [(w, s), (e, s), (e, n), (w, n)]
                            .map(|(u, v)| {
                                let d = lattice.direction(lattice.index(k.face, u, v));
                                let d = d.map(|x| x.raw() as f64);
                                let long = d.iter().map(|x| x * x).sum::<f64>().sqrt();
                                format!(" {:.7} {:.7} {:.7}", d[0] / long, d[1] / long, d[2] / long)
                            })
                            .concat()
                    } else {
                        String::new()
                    };
                    format!("{form:?} {id} {face} {} {}{corners}", k.tx, k.ty)
                }));
            }
            lines.extend(
                marked
                    .iter()
                    .map(|k| format!("{} {} {} {}", level.id(), k.face.index(), k.tx, k.ty)),
            );
        }
    }
    if let Some(path) = list {
        std::fs::write(&path, lines.join("\n") + "\n").expect("the list is written");
        println!("{} marked tiles written to {path}", lines.len());
    }
    if let Some(path) = held_list {
        std::fs::write(&path, held_lines.join("\n") + "\n").expect("the list is written");
        println!("{} held tiles written to {path}", held_lines.len());
    }
}
