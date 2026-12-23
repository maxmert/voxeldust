//! ★ THE SHADERS' CHECK: each named WESL shader composed as the game composes it (Bevy's own shader cache over this crate's files, the
//! vendored air and Bevy's libraries) and validated by the graphics library's own front end — no window, no card, a second. The files
//! are read when it runs, so an edited shader needs no build; without it a shader's fault shows only in a run's log.
//!
//! `cargo run --release -p vd-client-render --example shader_check -- [--def NAME | --uint NAME=N]... clouds_cover.wesl [more.wesl]...`
//! (a file's path under `crates/client-render/src`; `air/<path>` one of the vendored `bevy_pbr`'s; no file: every one of ours that
//! holds an entry point). `--print FILE` writes the last composed shader there. [`RENDERER_WORDS`] stand unless the call states them.

use std::path::{Path, PathBuf};

use bevy::asset::{AssetId, uuid::Uuid};
use bevy::shader::{
    Shader, ShaderCache, ShaderCacheError, ShaderCacheSource, ShaderDefVal, ValidateShader,
};
use wgpu::naga;

/// The words the renderer gives every pipeline's shaders: the engine's own limits and bindings, as its pipeline cache states them on
/// a card with storage buffers.
const RENDERER_WORDS: [(&str, u32); 8] = [
    ("AVAILABLE_STORAGE_BUFFER_BINDINGS", 8),
    ("MATERIAL_BIND_GROUP", 3),
    ("MAX_CASCADES_PER_LIGHT", 4),
    ("MAX_DIRECTIONAL_LIGHTS", 10),
    ("MAX_RECT_LIGHTS", 8),
    ("PER_OBJECT_BUFFER_BATCH_SIZE", 1),
    ("TONEMAPPING_LUT_SAMPLER_BINDING_INDEX", 2),
    ("TONEMAPPING_LUT_TEXTURE_BINDING_INDEX", 1),
];

/// Every `.wesl` file under `dir`, its path relative to it.
fn wesl_files(dir: &Path, under: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            wesl_files(&path, under, out);
        } else if path.extension().is_some_and(|e| e == "wesl")
            && let Ok(rel) = path.strip_prefix(under)
        {
            out.push(rel.to_path_buf());
        }
    }
}

/// The composed source, held as the cache's "module": the front end's word on it is taken apart from the composer's.
#[expect(clippy::unnecessary_wraps, reason = "the cache's own signature")]
fn keep(
    (): &(),
    source: ShaderCacheSource,
    _: &ValidateShader,
) -> Result<String, ShaderCacheError> {
    Ok(match source {
        ShaderCacheSource::Wgsl(text) => text,
        ShaderCacheSource::SpirV(_) => String::new(),
    })
}

/// The front end's and the validator's word on a composed shader: its entry points, or the fault with its lines.
fn judge(source: &str) -> Result<Vec<String>, String> {
    let module = naga::front::wgsl::parse_str(source).map_err(|e| e.emit_to_string(source))?;
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|e| e.emit_to_string(source))?;
    Ok(module
        .entry_points
        .iter()
        .map(|e| format!("{} ({:?})", e.name, e.stage))
        .collect())
}

fn main() {
    let here = Path::new(env!("CARGO_MANIFEST_DIR"));
    let root = here.join("../..");
    // The mesh shaders' own word beside the renderer's: their fragments read the instance.
    let mut defs = vec![ShaderDefVal::from("VERTEX_OUTPUT_INSTANCE_INDEX")];
    let mut words: Vec<(String, u32)> = RENDERER_WORDS.map(|(name, n)| (name.to_owned(), n)).into();
    let mut files = Vec::new();
    let mut print = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--def" => defs.push(ShaderDefVal::from(args.next().expect("--def NAME"))),
            "--uint" => {
                let word = args.next().expect("--uint NAME=N");
                let (name, value) = word.split_once('=').expect("--uint NAME=N");
                words.retain(|(stated, _)| stated != name);
                words.push((name.to_owned(), value.parse().expect("a number")));
            }
            "--print" => print = args.next(),
            _ => files.push(arg),
        }
    }
    defs.extend(
        words
            .into_iter()
            .map(|(name, n)| ShaderDefVal::UInt(name.into(), n)),
    );
    // The packages the game's shaders come from: this crate, the vendored `bevy_pbr`, and Bevy's crates of the version in use.
    let mut packages = vec![
        ("vd_client_render".to_owned(), here.join("src")),
        ("bevy_pbr".to_owned(), root.join("vendor/bevy_pbr/src")),
    ];
    let registry = std::env::var_os("CARGO_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::home_dir().map(|h| h.join(".cargo")))
        .expect("a home folder")
        .join("registry/src");
    let version = "-0.20.1";
    for index in std::fs::read_dir(&registry)
        .expect("cargo's registry")
        .flatten()
    {
        for package in std::fs::read_dir(index.path())
            .into_iter()
            .flatten()
            .flatten()
        {
            let name = package.file_name().to_string_lossy().into_owned();
            if let Some(stem) = name.strip_suffix(version)
                && stem.starts_with("bevy_")
                && stem != "bevy_pbr"
            {
                packages.push((stem.to_owned(), package.path().join("src")));
            }
        }
    }
    let mut cache: ShaderCache<String, ()> = ShaderCache::new((), keep);
    let mut ours = Vec::new();
    let mut count = 0u128;
    for (package, dir) in &packages {
        let mut found = Vec::new();
        wesl_files(dir, dir, &mut found);
        found.sort();
        for rel in found {
            let source = std::fs::read_to_string(dir.join(&rel)).expect("a shader's file");
            let entry = ["@compute", "@fragment", "@vertex"]
                .iter()
                .any(|w| source.contains(w));
            count += 1;
            let id: AssetId<Shader> = AssetId::Uuid {
                uuid: Uuid::from_u128(count),
            };
            let rel = rel.to_string_lossy().into_owned();
            cache.set_shader(
                id,
                Shader::from_wesl(source, format!("embedded://{package}/{rel}")),
            );
            let name = match package.as_str() {
                "vd_client_render" => rel,
                "bevy_pbr" => format!("air/{rel}"),
                _ => continue,
            };
            ours.push((name, id, entry));
        }
    }
    let mut faults = 0;
    for (name, id, entry) in &ours {
        let named = files.iter().any(|f| f == name);
        if !(named || files.is_empty() && *entry && !name.starts_with("air/")) {
            continue;
        }
        let word = cache
            .get(0, *id, &defs)
            .map_err(|e| e.to_string())
            .and_then(|source| {
                if let Some(path) = &print {
                    std::fs::write(path, source.as_bytes()).expect("the composed shader's file");
                }
                judge(&source)
            });
        match word {
            Ok(entries) => println!("OK    {name}: {}", entries.join(", ")),
            Err(fault) => {
                faults += 1;
                println!("FAULT {name}\n{fault}");
            }
        }
    }
    for f in files
        .iter()
        .filter(|f| !ours.iter().any(|(name, ..)| name == *f))
    {
        faults += 1;
        println!("NO SUCH SHADER {f}");
    }
    std::process::exit(i32::from(faults > 0));
}
