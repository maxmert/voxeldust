//! `vd-surface-import --manifest M.json --library DIR --out DIR`: the ground materials' arrays from the library's scans
//! (`vd_surface_import`'s module doc). Writes `ground_color.ktx2`, `ground_normal.ktx2`, `ground_surface.ktx2` and the
//! sidecar `ground_materials.json` into the output folder. With `--relief-only` it writes only `relief.json`: each material's
//! relief measurements (R0, `vd_surface_import::relief`), no arrays.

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
    let mut reports = Vec::new();
    let mut side = None;
    for (i, m) in manifest.materials.iter().enumerate() {
        let started = std::time::Instant::now();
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
        reports.push(layer.report);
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
