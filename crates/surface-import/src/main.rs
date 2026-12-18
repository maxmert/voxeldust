//! `vd-surface-import --manifest M.json --library DIR --out DIR`: the ground materials' arrays from the library's scans
//! (`vd_surface_import`'s module doc). Writes `ground_color.ktx2`, `ground_normal.ktx2`, `ground_surface.ktx2` and the
//! sidecar `ground_materials.json` into the output folder. With `--relief-only` it writes only `relief.json`: each material's
//! relief measurements (R0, `vd_surface_import::relief`), no arrays. With `--reuse BUILT` every material whose manifest entry
//! a built library's sidecar holds word for word, its colour's contrast kept whole, takes that library's layer as it stands
//! (its blocks and its report), and only the others are imported — the heights' distributions are added afterwards by
//! `--height-cdf` as for any library.

use std::path::PathBuf;
use std::process::ExitCode;
use vd_surface_import::{ktx2, manifest};

fn arg(args: &[String], name: &str) -> Result<PathBuf, String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .map(PathBuf::from)
        .ok_or_else(|| {
            format!(
                "missing {name}; usage: vd-surface-import --manifest M.json --library DIR --out DIR"
            )
        })
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--height-cdf") {
        return height_cdf(&arg(&args, "--library")?, &arg(&args, "--out")?);
    }
    let manifest_path = arg(&args, "--manifest")?;
    let library = arg(&args, "--library")?;
    let out = arg(&args, "--out")?;
    let text = std::fs::read_to_string(&manifest_path)
        .map_err(|e| format!("{}: {e}", manifest_path.display()))?;
    let manifest: manifest::Manifest =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", manifest_path.display()))?;
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    if args.iter().any(|a| a == "--relief-only") {
        return relief_only(&manifest, &library, &out);
    }

    let mut colour: Vec<Vec<u8>> = Vec::new();
    let mut normal: Vec<Vec<u8>> = Vec::new();
    let mut surface: Vec<Vec<u8>> = Vec::new();
    let mut reports: Vec<serde_json::Value> = Vec::new();
    let mut side = None;
    let old = arg(&args, "--reuse").ok().map(|b| reused(&b)).transpose()?;
    for (i, m) in manifest.materials.iter().enumerate() {
        let started = std::time::Instant::now();
        let entry = serde_json::to_value(m).map_err(|e| e.to_string())?;
        if let Some((old_side, entries, arrays)) = &old
            && let Some(j) = entries
                .iter()
                .position(|e| e["material"] == entry && contrast_whole(e))
        {
            if *side.get_or_insert(*old_side as usize) != *old_side as usize {
                return Err(format!("{}: {old_side} against the array's {side:?}", m.id));
            }
            for (array, old) in [&mut colour, &mut normal, &mut surface]
                .into_iter()
                .zip(arrays)
            {
                if array.is_empty() {
                    array.resize(old.len(), Vec::new());
                }
                for (k, level) in old.iter().enumerate() {
                    let per = level.len() / entries.len();
                    array[k].extend_from_slice(&level[j * per..(j + 1) * per]);
                }
            }
            let mut report = entries[j].clone();
            report["layer"] = serde_json::json!(i);
            if let Some(o) = report.as_object_mut() {
                o.remove("height_cdf");
            }
            println!(
                "layer {i} {} ({}:{}) reused from the old library's layer {j}",
                m.kind, m.source, m.id
            );
            reports.push(report);
            continue;
        }
        let layer = manifest::import(&library, m, i)?;
        if *side.get_or_insert(layer.report.side) != layer.report.side {
            return Err(format!(
                "{}: {} against the array's {:?}",
                m.id, layer.report.side, side
            ));
        }
        for (array, mips) in [
            (&mut colour, layer.colour),
            (&mut normal, layer.normal),
            (&mut surface, layer.surface),
        ] {
            if array.is_empty() {
                array.resize(mips.len(), Vec::new());
            }
            for (k, blocks) in mips.into_iter().enumerate() {
                array[k].extend_from_slice(&blocks);
            }
        }
        let r = &layer.report;
        println!(
            "layer {i} {} ({}:{}) source mean {:.3?} kept {:.3?} deviations colour {:.4} normal {:.4} surface {:.4} in {:.1} s",
            m.kind,
            m.source,
            m.id,
            r.source_mean,
            r.contrast_kept,
            r.colour_deviation,
            r.normal_deviation,
            r.surface_deviation,
            started.elapsed().as_secs_f64()
        );
        reports.push(serde_json::to_value(&layer.report).map_err(|e| e.to_string())?);
    }
    let side = side.ok_or("the manifest names no material")? as u32;
    let layers = manifest.materials.len() as u32;
    ktx2::write(
        &out.join("ground_color.ktx2"),
        ktx2::BC7_SRGB,
        side,
        layers,
        &colour,
    )?;
    ktx2::write(
        &out.join("ground_normal.ktx2"),
        ktx2::BC5_UNORM,
        side,
        layers,
        &normal,
    )?;
    ktx2::write(
        &out.join("ground_surface.ktx2"),
        ktx2::BC7_UNORM,
        side,
        layers,
        &surface,
    )?;
    let sidecar = serde_json::to_string_pretty(&reports).map_err(|e| e.to_string())?;
    std::fs::write(out.join("ground_materials.json"), sidecar).map_err(|e| e.to_string())?;
    println!(
        "wrote {layers} layers of {side}² with {} mips into {}",
        colour.len(),
        out.display()
    );
    Ok(())
}

/// Whether an old layer's colour kept its whole contrast in every channel: only then is it what today's normalisation
/// makes again (one factor for the three channels since 2026-11-09; a layer whose contrast was cut is imported again).
fn contrast_whole(entry: &serde_json::Value) -> bool {
    entry["contrast_kept"]
        .as_array()
        .is_some_and(|k| k.iter().all(|v| v.as_f64().is_some_and(|v| (1.0 - v).abs() <= CONTRAST_WHOLE)))
}

/// ★ WHOLE WITHIN A THOUSANDTH (2026-12-18): a layer the older normalisation kept at 0.9999 of its contrast (a texel a hair over
/// one) is reused as it stands — its deviations a ten-thousandth smaller, far under a display level; before, every such layer
/// (thirty of built32's) was encoded again on each build, ~50 s each.
const CONTRAST_WHOLE: f64 = 1.0e-3;

/// A built library read back for `--reuse`: its side, its sidecar's entries and its three arrays' mips (colour, normal,
/// surface), each with every layer in order.
type Reused = (u32, Vec<serde_json::Value>, [Vec<Vec<u8>>; 3]);

fn reused(built: &std::path::Path) -> Result<Reused, String> {
    let path = built.join("ground_materials.json");
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let entries: Vec<serde_json::Value> =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut side = 0;
    let mut arrays = [Vec::new(), Vec::new(), Vec::new()];
    for (a, name) in arrays.iter_mut().zip([
        "ground_color.ktx2",
        "ground_normal.ktx2",
        "ground_surface.ktx2",
    ]) {
        let (s, layers, levels) = ktx2::read(&built.join(name))?;
        if layers as usize != entries.len() {
            return Err(format!(
                "{name}: {layers} layers against {} entries",
                entries.len()
            ));
        }
        side = s;
        *a = levels;
    }
    Ok((side, entries, arrays))
}

/// ★ THE HEIGHTS' DISTRIBUTIONS ALONE (`--height-cdf --library BUILT --out DIR`, ruling B217): a built library's arrays read
/// back, each layer's height distribution at every mip added to its sidecar entry (`height_cdf`), the sidecar written into
/// `DIR` and the three arrays hard-linked beside it (no array is encoded again).
fn height_cdf(built: &std::path::Path, out: &std::path::Path) -> Result<(), String> {
    let started = std::time::Instant::now();
    let cdfs = vd_surface_import::height::library_cdfs(&built.join("ground_color.ktx2"))?;
    let path = built.join("ground_materials.json");
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut entries: Vec<serde_json::Value> =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    if entries.len() != cdfs.len() {
        return Err(format!(
            "{} sidecar entries against {} array layers",
            entries.len(),
            cdfs.len()
        ));
    }
    for (entry, cdf) in entries.iter_mut().zip(&cdfs) {
        entry["height_cdf"] = serde_json::json!(cdf);
    }
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    for name in [
        "ground_color.ktx2",
        "ground_normal.ktx2",
        "ground_surface.ktx2",
    ] {
        let to = out.join(name);
        if !to.exists() {
            std::fs::hard_link(built.join(name), &to)
                .map_err(|e| format!("{}: {e}", to.display()))?;
        }
    }
    let sidecar = serde_json::to_string_pretty(&entries).map_err(|e| e.to_string())?;
    std::fs::write(out.join("ground_materials.json"), sidecar).map_err(|e| e.to_string())?;
    for (l, cdf) in cdfs.iter().enumerate() {
        let median = |m: &Vec<f32>| m.iter().position(|&c| c >= 0.5).unwrap_or(0);
        println!(
            "layer {l}: {} mips, the median height at mip 0 / 6 / 10: {} / {} / {} of 64",
            cdf.len(),
            median(&cdf[0]),
            cdf.get(6).map_or(0, median),
            cdf.get(10).map_or(0, median)
        );
    }
    println!(
        "the heights' distributions of {} layers in {:.1} s",
        cdfs.len(),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

/// ★ R0 alone (`--relief-only`): each material's relief measurements into `relief.json`, no arrays written.
fn relief_only(
    manifest: &manifest::Manifest,
    library: &std::path::Path,
    out: &std::path::Path,
) -> Result<(), String> {
    let mut all = Vec::new();
    for m in &manifest.materials {
        let started = std::time::Instant::now();
        let r = manifest::relief_only(library, m)?;
        println!(
            "{} ({}:{}, {} m) confirmed range {:.4} m, its own fit over it {:.2?}; the source's fits {:.4?}, correlation {:.2?}, axes {:.4?}, lean {:.3?}, μ {:.3}, swing {:.3} m{} in {:.1} s",
            m.kind,
            m.source,
            m.id,
            m.real_size_m,
            r.amplitude_m,
            r.confirmed_fit,
            r.fits.amplitude_mips_m,
            r.fits.correlation_mips,
            r.fits.amplitude_axes_m,
            r.fits.lean,
            r.height_mean,
            r.swing_m,
            if r.refused { " REFUSED" } else { "" },
            started.elapsed().as_secs_f64()
        );
        all.push(serde_json::json!({ "kind": m.kind, "id": m.id, "real_size_m": m.real_size_m, "relief": r }));
    }
    let text = serde_json::to_string_pretty(&all).map_err(|e| e.to_string())?;
    std::fs::write(out.join("relief.json"), text).map_err(|e| e.to_string())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("vd-surface-import: {e}");
            ExitCode::FAILURE
        }
    }
}
