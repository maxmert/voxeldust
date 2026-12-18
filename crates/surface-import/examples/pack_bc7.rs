//! ★ THE PACKS' TEXTURES TO BC7 (2026-12-13, the orbit film's client: 17 GB at the login, the 107 pack textures uncompressed
//! RGBA8 — a 4096² texture with its mips 85 MB on the GPU — 4.1 GB). Copies a pack library folder into a new one: every file as
//! it is, every RGBA8 KTX2 texture block-compressed to BC7 mip by mip (the file's own mips, sRGB kept sRGB, linear kept linear,
//! the alpha encoded where any texel's alpha is under 255 — the leaves' cut-outs), zstd-supercompressed; a quarter of the GPU's
//! bytes. Each texture's first mip is decoded back and its error reported (the mean and the largest absolute difference per
//! channel, in 8-bit levels), so the look's price is a number before any picture.
//!
//! `cargo run --release -p vd-surface-import --example pack_bc7 -- <pack folder> <new folder>`

use std::path::{Path, PathBuf};

use vd_surface_import::ktx2::{BC7_SRGB, BC7_UNORM, write_rect};

/// One texture's outcome: its path, its first mip's mean and largest difference (8-bit levels), its bytes before and after.
type Outcome = (PathBuf, f64, u8, u64, u64);

/// Every file under `dir`, recursively.
fn files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for e in entries.filter_map(Result::ok) {
        let p = e.path();
        if p.is_dir() {
            files(&p, out);
        } else {
            out.push(p);
        }
    }
}

/// One mip's RGBA8 texels padded to whole 4 × 4 blocks by wrapping (as the GPU reads only its own texels of a block).
fn padded(texels: &[u8], w: usize, h: usize) -> (Vec<u8>, usize, usize) {
    let (pw, ph) = (w.div_ceil(4) * 4, h.div_ceil(4) * 4);
    let mut out = vec![0u8; pw * ph * 4];
    for y in 0..ph {
        for x in 0..pw {
            let s = ((y % h) * w + x % w) * 4;
            out[(y * pw + x) * 4..(y * pw + x) * 4 + 4].copy_from_slice(&texels[s..s + 4]);
        }
    }
    (out, pw, ph)
}

/// One texture converted; `None` when it is not an RGBA8 KTX2 (copied as it is).
fn convert(src: &Path, dst: &Path) -> Result<Option<Outcome>, String> {
    let bytes = std::fs::read(src).map_err(|e| format!("{}: {e}", src.display()))?;
    let reader = ktx2::Reader::new(&bytes[..]).map_err(|e| format!("{}: {e:?}", src.display()))?;
    let header = reader.header();
    let srgb = match header.format {
        Some(ktx2::Format::R8G8B8A8_SRGB) => true,
        Some(ktx2::Format::R8G8B8A8_UNORM) => false,
        _ => return Ok(None),
    };
    if header.supercompression_scheme.is_some() || header.layer_count > 1 || header.face_count > 1 {
        return Ok(None);
    }
    let (w0, h0) = (header.pixel_width as usize, header.pixel_height.max(1) as usize);
    let levels: Vec<&[u8]> = reader.levels().map(|l| l.data).collect();
    // The alpha carries data where any texel of the first mip is under 255.
    let alpha = levels
        .first()
        .is_some_and(|l| l.chunks_exact(4).any(|t| t[3] < 255));
    let settings = if alpha {
        intel_tex_2::bc7::alpha_basic_settings()
    } else {
        intel_tex_2::bc7::opaque_basic_settings()
    };
    let mut out = Vec::with_capacity(levels.len());
    let (mut mean, mut worst) = (0.0f64, 0u8);
    for (k, data) in levels.iter().enumerate() {
        let (w, h) = ((w0 >> k).max(1), (h0 >> k).max(1));
        if data.len() < w * h * 4 {
            return Err(format!("{} mip {k}: {} bytes for {w}×{h}", src.display(), data.len()));
        }
        let (texels, pw, ph) = padded(data, w, h);
        let surface = intel_tex_2::RgbaSurface {
            width: pw as u32,
            height: ph as u32,
            stride: (pw * 4) as u32,
            data: &texels,
        };
        let blocks = intel_tex_2::bc7::compress_blocks(&settings, &surface);
        if k == 0 {
            // The first mip decoded back against its source, texel by texel.
            let per_row = pw / 4;
            let mut dec = [0u8; 64];
            let (mut sum, mut n) = (0u64, 0u64);
            for (b, block) in blocks.chunks_exact(16).enumerate() {
                bcdec_rs::bc7(block, &mut dec, 16);
                let (bx, by) = ((b % per_row) * 4, (b / per_row) * 4);
                for ty in 0..4 {
                    for tx in 0..4 {
                        let (x, y) = (bx + tx, by + ty);
                        if x < w && y < h {
                            for c in 0..4 {
                                let d = dec[(ty * 4 + tx) * 4 + c].abs_diff(texels[(y * pw + x) * 4 + c]);
                                sum += u64::from(d);
                                n += 1;
                                worst = worst.max(d);
                            }
                        }
                    }
                }
            }
            mean = sum as f64 / n.max(1) as f64;
        }
        out.push(blocks);
    }
    write_rect(
        dst,
        if srgb { BC7_SRGB } else { BC7_UNORM },
        (w0 as u32, h0 as u32),
        0,
        &out,
    )?;
    let after = std::fs::metadata(dst).map_or(0, |m| m.len());
    Ok(Some((src.to_path_buf(), mean, worst, bytes.len() as u64, after)))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (Some(from), Some(to)) = (args.first(), args.get(1)) else {
        eprintln!("usage: pack_bc7 <pack folder> <new folder>");
        std::process::exit(2);
    };
    let (from, to) = (PathBuf::from(from), PathBuf::from(to));
    assert!(!to.exists(), "the new folder must not exist: {}", to.display());
    let mut all = Vec::new();
    files(&from, &mut all);
    all.sort();
    let (textures, rest): (Vec<PathBuf>, Vec<PathBuf>) = all
        .into_iter()
        .partition(|p| p.extension().is_some_and(|x| x == "ktx2"));
    for p in &rest {
        let dst = to.join(p.strip_prefix(&from).expect("under the folder"));
        std::fs::create_dir_all(dst.parent().expect("a parent")).expect("the folder");
        std::fs::copy(p, &dst).expect("copied");
    }
    // Every core, one texture a thread at a time.
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let next = std::sync::atomic::AtomicUsize::new(0);
    let outcomes = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(p) = textures.get(i) else { break };
                    let dst = to.join(p.strip_prefix(&from).expect("under the folder"));
                    std::fs::create_dir_all(dst.parent().expect("a parent")).expect("the folder");
                    match convert(p, &dst) {
                        Ok(Some(o)) => outcomes.lock().expect("the list").push(o),
                        Ok(None) => {
                            std::fs::copy(p, &dst).expect("copied");
                        }
                        Err(e) => panic!("{e}"),
                    }
                }
            });
        }
    });
    let mut outcomes = outcomes.into_inner().expect("the list");
    outcomes.sort_by(|a, b| b.1.total_cmp(&a.1));
    let (before, after): (u64, u64) = outcomes.iter().fold((0, 0), |(b, a), o| (b + o.3, a + o.4));
    println!(
        "{} textures to BC7, {} other files copied; on disk {:.2} GB → {:.2} GB",
        outcomes.len(),
        rest.len(),
        before as f64 / 1e9,
        after as f64 / 1e9
    );
    for (p, mean, worst, _, _) in outcomes.iter().take(8) {
        println!("  {:.2} levels mean, {worst} largest: {}", mean, p.display());
    }
}
