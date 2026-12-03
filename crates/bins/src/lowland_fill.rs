//! ★ THE ALLUVIAL FILL'S BENCH SWITCH (ruling B253; `docs/investigation/2026-11-15/lowland_fill_research.md` §3–§4): the
//! planet's shard solves its 128 m tiles with the fill (`vd_terrain::fine::l1::solve_l1_fill`) when `VD_BENCH_FILL` names a
//! column file of the solve copy (`substance_bench … column`'s `column.bin`, the world's own run). Unset: today's solve, byte
//! for byte. A bench's switch: the world the shard holds is a bench world put in with its column (`planet_stand store-put`),
//! nothing is shipped that the client does not already take (the tiles are the shard's, finished).
//!
//! **THE ACTIVE FILL** ([`thickness_from_column`]): each node's youngest formations of the land's and the sea's systems
//! (the rivers', the lakes' and the closed bodies' fills, the shelf's and the deep sea's rock), from the top down to the
//! first ejecta, talus or till — the rock the rivers and the sea laid and nothing has cut through since; its thickness is
//! the fill laid back over the bedrock (the bedrock view's row less it).

use std::sync::Arc;

use vd_terrain::artifact::Artifact;

/// The switch's variable: the column file's path.
pub const FILL_ENV: &str = "VD_BENCH_FILL";

/// ★ THE FILL'S SMOOTH TOP (`vd_terrain::fine::l1::AlluvialFill::smooth`): the top laid on the domain's Gaussian read of the
/// nodes' visible surface (the filled plains' rivers followed the lattice, 2026-11-16) — the game's with the world's own record
/// (the world move, B256), the bench's on `VD_BENCH_FILL_SMOOTH=1`; `VD_BENCH_FILL_SMOOTH=0` a run's control.
#[must_use]
pub fn smooth_top(record: bool) -> bool {
    static ENV: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    ENV.get_or_init(|| {
        std::env::var("VD_BENCH_FILL_SMOOTH")
            .ok()
            .map(|v| v.trim() == "1")
    })
    .unwrap_or(record)
}

/// ★ EACH NODE'S ACTIVE FILL, metres, FROM THE WORLD'S OWN RECORD (the world move, ruling B256: the fill joins the move): the
/// rule of [`thickness_from_column`] on each node's formations (`vd_terrain::structure`'s whole metres) — the run from the top
/// down of the land's systems no belt has folded. `None` for a world without the record.
#[must_use]
pub fn thickness_from_record(
    lattice: &vd_terrain::macro_lattice::MacroLattice,
    artifact: &Artifact,
    threads: usize,
) -> Option<Vec<f32>> {
    let decoded = vd_terrain::structure::Decoded::of(artifact, lattice, threads)?;
    Some(
        decoded
            .columns
            .iter()
            .map(|c| {
                let mut metres = 0i64;
                for f in c.formations.iter().rev() {
                    if (f.setting & SETTING_MASK > LAND_SETTINGS)
                        | (f.setting & PACKAGE_FOLDED != 0)
                    {
                        break;
                    }
                    metres += i64::from(f.thick_m.max(0));
                }
                metres as f32
            })
            .collect(),
    )
}
/// ★ THE 16 m LEVEL'S HILLSLOPE SWITCH (ruling B253's bench; `docs/investigation/2026-11-15/hillslope_creep_research.md`;
/// the creep ADOPTED by ruling B276): unset or `creep` — the game's 16 m solve (the rate read back with each link's
/// erodibility and the soil creep below the channel head); `k` — the read-back alone; `off` — the 16 m solve before B276,
/// a bench's control.
pub const HILLSLOPE_ENV: &str = "VD_BENCH_HILLSLOPE";

/// ★ The 16 m level's hillslope bits from [`HILLSLOPE_ENV`], set into the generator (`refine::set_hillslope_bench`) once a
/// process; [`vd_terrain::fine::refine::HILLSLOPE_GAME`] (the game's) for unset or an unknown word.
pub fn hillslope_bench() -> u32 {
    use vd_terrain::fine::refine::{HILLSLOPE_GAME, HILLSLOPE_READ_BACK_K, set_hillslope_bench};
    static BITS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *BITS.get_or_init(|| {
        let bits = match std::env::var(HILLSLOPE_ENV).as_deref().map(str::trim) {
            Ok("k") => HILLSLOPE_READ_BACK_K,
            Ok("off") => 0,
            _ => HILLSLOPE_GAME,
        };
        set_hillslope_bench(bits);
        if bits != HILLSLOPE_GAME {
            tracing::info!(
                bits,
                "THE HILLSLOPE BENCH: the 16 m level's switches set off the game's"
            );
        }
        bits
    })
}

/// ★ THE RIVERS' BENCH (rulings B338–B341, `docs/investigation/2026-12-01/rivers_design.md`): unset — the game's; `runoff` — the
/// 16 m channels carry the runoff; `law` — the 16 m channels by the rivers' laws (the runoff, the seasons' formative and mean flows
/// from the climate record, Parker's channel with Lamb & Venditti's bed, the water at the mean flow's surface). The 128 m level
/// keeps today's until the world move (its word is never salted).
pub const RIVERS_ENV: &str = "VD_BENCH_RIVERS";

/// ★ THE GAME'S RIVERS (the world move, ruling B350): both fine levels' channels by the rivers' laws (the runoff, the seasons'
/// formative discharge, Parker's channel and its bed, the stage, the water's surface; the rivers' design §13).
pub const RIVERS_GAME: u32 =
    vd_terrain::fine::carve::RIVERS_RUNOFF | vd_terrain::fine::carve::RIVERS_HYDRAULICS;

/// ★ The rivers' bits from [`RIVERS_ENV`], set into the generator (`fine::carve::set_rivers_bench`) once a process: the game's
/// laws ([`RIVERS_GAME`]) unless a run asks a control — `today` (the channels before the move) or `runoff`.
pub fn rivers_bench() -> u32 {
    use vd_terrain::fine::carve::{RIVERS_RUNOFF, set_rivers_bench};
    static BITS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *BITS.get_or_init(|| {
        let bits = match std::env::var(RIVERS_ENV).as_deref().map(str::trim) {
            Ok("runoff") => RIVERS_RUNOFF,
            Ok("today") => 0,
            _ => RIVERS_GAME,
        };
        set_rivers_bench(bits);
        if bits != RIVERS_GAME {
            tracing::info!(
                bits,
                "THE RIVERS' CONTROL: the fine levels' channels set off the game's laws"
            );
        }
        bits
    })
}

/// ★ A STORED TILE'S WORD UNDER THE BENCHES (as B214's try keys its own, `crate::asset_forms::salt`): the plain word with
/// neither bench (the hillslope switch at the game's), so the game's tiles and a bench's never share a key in the realm's
/// store. The fill changes both levels (the 16 m level reads the 128 m ground); the hillslope switch only the 16 m level
/// (`fine16`).
#[must_use]
pub fn salt(word: u64, fill: bool, fine16: bool) -> u64 {
    // ★ THE 128 m WORD STAYS THE PLAIN ONE (MEASURED 2026-11-15: salted, the views' wants named the plain word, so the shard
    // solved only the background pass's scattered tiles — 956 raw, 2 finished in 42 min — and the views stood on the
    // placeholder ground). A bench world's 128 m tiles are its own digest's, never the game's.
    if !fine16 {
        return word;
    }
    let word = if fill {
        vd_seed::digest::fnv1a_u64(word, 0x000B_2530_F111_0001_u64)
    } else {
        word
    };
    let word = match hillslope_bench() {
        vd_terrain::fine::refine::HILLSLOPE_GAME => word,
        bits => vd_seed::digest::fnv1a_u64(word, 0x000B_2530_C4EE_0000_u64 | u64::from(bits)),
    };
    // ★ The rivers' bench re-keyed when its tiles' records took their river list (B343; 2026-12-02 MEASURED: the savanna's law
    // tiles, solved before the list, were read back list-less under the old word — no creek drawn there).
    match rivers_bench() {
        RIVERS_GAME => word,
        bits => vd_seed::digest::fnv1a_u64(word, 0x000B_3431_A1E5_0000_u64 | u64::from(bits)),
    }
}

/// The column file's mark (`solve_copy::COLUMN_FORMATIONS_MAGIC`).
const COLUMN_MAGIC: u32 = u32::from_le_bytes(*b"COL2");
/// A package's setting's bits and the fold bit (the column's own: the land's formations 0, the sea's 3, ejecta 5, talus 6,
/// till 7; `vd_terrain::accommodation::column`).
const SETTING_MASK: u8 = 0x07;
/// The land's systems: the rivers' (the formations' land code), the lakes' and the closed basins' (S0's own codes).
const LAND_SETTINGS: u8 = 2;
const PACKAGE_FOLDED: u8 = 0x80;
/// A package's bytes in the file's first block: its thickness (i32 sixteenths), last pass (u16), setting and share (u8).
const PACKAGE_BYTES: usize = 8;
/// The column's sixteenths a metre.
const SIXTEENTHS_PER_M: f32 = 16.0;

/// ★ EACH NODE'S ACTIVE FILL, metres, from a column file (`solve_copy::Column::to_bytes`); `None` for a file of another form.
#[must_use]
pub fn thickness_from_column(bytes: &[u8]) -> Option<Vec<f32>> {
    let word = |at: usize| -> Option<u32> {
        bytes
            .get(at..at + 4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    if word(0)? != COLUMN_MAGIC {
        return None;
    }
    let n = word(4)? as usize;
    let counts_at = 8 + 4 * n;
    let mut counts = Vec::with_capacity(n);
    for k in 0..n {
        counts.push(word(counts_at + 4 * k)? as usize);
    }
    let mut at = counts_at + 4 * n;
    let mut out = Vec::with_capacity(n);
    for count in counts {
        let packages = bytes.get(at..at + count * PACKAGE_BYTES)?;
        at += count * PACKAGE_BYTES;
        // Oldest first: the active fill is the run from the top down of THE LAND'S FORMATIONS (the rivers', the lakes', the
        // closed basins'; the research's "youngest uncut river, lake and basin packages", `lowland_fill_research.md`) that no
        // belt has folded. ★ MEASURED on the world move's first column (2026-11-17, `s0f/front/home_gen30`): the rule that
        // took every system's package down to ejecta counted the raised sea floor's rock as fill — 55.8 % of the nodes, 5.3 %
        // over a kilometre, to 9.6 km — and drew a range as a sea arm with needles along its shore (m1038); the land's alone:
        // 12.0 %, 0.3 % over a kilometre.
        let mut sixteenths = 0i64;
        for p in packages.chunks_exact(PACKAGE_BYTES).rev() {
            if (p[6] & SETTING_MASK > LAND_SETTINGS) | (p[6] & PACKAGE_FOLDED != 0) {
                break;
            }
            sixteenths += i64::from(i32::from_le_bytes([p[0], p[1], p[2], p[3]]).max(0));
        }
        out.push(sixteenths as f32 / SIXTEENTHS_PER_M);
    }
    Some(out)
}

/// What [`bedrock_of`] kept: the lake nodes whose fill is their lake's own law, and the dry land nodes whose water word
/// sank with their row (those the lowered row alone would have put under their word).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WatersKept {
    pub lake_nodes: usize,
    pub kept_dry: usize,
}

/// ★ THE BEDROCK UNDER THE ACTIVE FILL, THE DRAWN WORLD'S WATERS KEPT: each row of the bedrock view `bed` less its node's
/// fill, except a node under a lake on `bed` — its laid rock is its lake's own law already (the bedrock view takes it off,
/// `delta_fans` lays it back; B122), so its fill is nought — and a dry node's water word sinks with its row, so every node
/// `bed` holds dry stays dry and every lake keeps its nodes: the solve's lakes are the lakes the shard's lake rounds read
/// (`fine_source`, on `bed`). A sea node's floor sinks under its fill and its water word stays: the sea's level is the
/// body's (`Waters::sea`, its facies), never laid rock's. MEASURED before (2026-11-15, the fourth render try): the rows
/// alone lowered left the water words standing over dry nodes beside the lakes; the solve read them as lake nodes the
/// shard's rounds did not know, so the plain solves reopened lakes 7702325, 7719351, 7692577 … about 1 600 times a second
/// and no 128 m tile finished in 52 minutes. Returns the bedrock and the fill it leaves each node.
#[must_use]
pub fn bedrock_of(
    lattice: &vd_terrain::macro_lattice::MacroLattice,
    bed: &Artifact,
    thickness: &[f32],
) -> (Artifact, Vec<f32>, WatersKept) {
    use vd_terrain::artifact::DRY_M;
    let none = std::collections::BTreeMap::new();
    let waters = vd_terrain::fine::l1::Waters::new(lattice, bed, &none);
    let mut bedrock = bed.clone();
    let mut fill = thickness.to_vec();
    let mut kept = WatersKept::default();
    for (k, (row, m)) in bedrock.rows.iter_mut().zip(fill.iter_mut()).enumerate() {
        if waters.under_lake(k as u32) {
            *m = 0.0;
            kept.lake_nodes += 1;
            continue;
        }
        let t = m.round() as i32;
        let sink =
            |v: i16| (i32::from(v) - t).clamp(i32::from(i16::MIN) + 1, i32::from(i16::MAX)) as i16;
        row.z_m = sink(row.z_m);
        if row.water_m == DRY_M || waters.sea(k as u32) {
            continue;
        }
        if i32::from(row.water_m) > i32::from(row.z_m) {
            kept.kept_dry += 1;
        }
        row.water_m = sink(row.water_m);
    }
    (bedrock, fill, kept)
}

/// A world's bedrock view and its fill's thickness per node in metres.
pub type BedrockAndFill = (Arc<Artifact>, Arc<Vec<f32>>);

/// ★ THE BEDROCK AND FILL OF A WORLD: the bench's column file where the switch names one ([`bench`]), else the world's own
/// record ([`thickness_from_record`], a generator-30 world), else none (a world without the record: today's solve). The
/// second value: whether the bench's file gave it (a bench keys its 16 m tiles apart, [`salt`]).
#[must_use]
pub fn of_world(
    lattice: &vd_terrain::macro_lattice::MacroLattice,
    bed: &Artifact,
    threads: usize,
) -> (Option<BedrockAndFill>, bool) {
    if std::env::var(FILL_ENV).is_ok() {
        return (bench(lattice, bed), true);
    }
    let Some(thickness) = thickness_from_record(lattice, bed, threads.max(1)) else {
        return (None, false);
    };
    let (bedrock, thickness, kept) = bedrock_of(lattice, bed, &thickness);
    let filled = thickness.iter().filter(|&&m| m >= 1.0).count();
    tracing::info!(
        filled,
        lake_nodes = kept.lake_nodes,
        kept_dry = kept.kept_dry,
        "THE ALLUVIAL FILL from the world's record: the 128 m tiles solved on the bedrock, the fill laid back"
    );
    (Some((Arc::new(bedrock), Arc::new(thickness))), false)
}

/// ★ THE BENCH'S BEDROCK AND FILL for the bedrock view `bed`, when the switch names a column of the same body; `None` (with
/// a line saying why) otherwise.
#[must_use]
pub fn bench(
    lattice: &vd_terrain::macro_lattice::MacroLattice,
    bed: &Artifact,
) -> Option<(Arc<Artifact>, Arc<Vec<f32>>)> {
    let path = std::env::var(FILL_ENV).ok()?;
    let thickness = match std::fs::read(&path).map(|b| thickness_from_column(&b)) {
        Ok(Some(t)) if t.len() == bed.rows.len() => t,
        Ok(Some(t)) => {
            tracing::warn!(%path, nodes = t.len(), rows = bed.rows.len(), "the fill's column is another body's: no fill");
            return None;
        }
        Ok(None) => {
            tracing::warn!(%path, "the fill's file is not a column of formations: no fill");
            return None;
        }
        Err(e) => {
            tracing::warn!(%path, error = %e, "the fill's column does not read: no fill");
            return None;
        }
    };
    let (bedrock, thickness, kept) = bedrock_of(lattice, bed, &thickness);
    let filled = thickness.iter().filter(|&&m| m >= 1.0).count();
    let total_km3: f64 = thickness.iter().map(|&m| f64::from(m)).sum::<f64>() * 64e6 / 1e9;
    tracing::info!(
        %path,
        filled,
        total_km3,
        lake_nodes = kept.lake_nodes,
        kept_dry = kept.kept_dry,
        "THE ALLUVIAL FILL'S BENCH: the 128 m tiles solved on the bedrock, the fill laid back"
    );
    Some((Arc::new(bedrock), Arc::new(thickness)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn column(stacks: &[&[(i32, u8)]]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&COLUMN_MAGIC.to_le_bytes());
        out.extend_from_slice(&(stacks.len() as u32).to_le_bytes());
        for _ in stacks {
            out.extend_from_slice(&0i32.to_le_bytes());
        }
        for s in stacks {
            out.extend_from_slice(&(s.len() as u32).to_le_bytes());
        }
        for &(thick, setting) in stacks.iter().flat_map(|s| s.iter()) {
            out.extend_from_slice(&thick.to_le_bytes());
            out.extend_from_slice(&7u16.to_le_bytes());
            out.push(setting);
            out.push(0);
        }
        for _ in stacks.iter().flat_map(|s| s.iter()) {
            out.extend_from_slice(&1u16.to_le_bytes());
            out.push(0);
        }
        out
    }

    /// ★ THE ACTIVE FILL: the top run of the land's unfolded formations (the rivers', lakes', basins'), stopped by the first
    /// package of the sea, a folded one, ejecta, talus or till; a node with no packages, or a talus on top, holds none.
    #[test]
    fn the_active_fill_is_the_top_run_of_laid_formations() {
        let bytes = column(&[
            &[(160, 0), (320, 6), (48, 3 | 0x80), (16, 1)],
            &[],
            &[(800, 2), (32, 6)],
        ]);
        assert_eq!(thickness_from_column(&bytes), Some(vec![1.0, 0.0, 0.0]));
        // The sea's formation and a folded land formation stop the run too.
        let sea = column(&[
            &[(800, 0), (160, 3)],
            &[(800, 0), (160, 0x80)],
            &[(800, 0), (160, 1)],
        ]);
        assert_eq!(thickness_from_column(&sea), Some(vec![0.0, 0.0, 60.0]));
        assert_eq!(thickness_from_column(&bytes[..10]), None);
        assert_eq!(thickness_from_column(b"COL1\0\0\0\0"), None);
    }

    /// ★ THE FILL FROM THE WORLD'S OWN RECORD (the world move, B256): the column rule on the record's formations — every
    /// node of the moon a shelf's 100 m under a river's 30 m (fill 30 m), every third row the river's folded (fill nought);
    /// a world without the record has none.
    #[test]
    fn the_record_gives_the_columns_fill() {
        use vd_terrain::accommodation::column::{Column, Package, SETTING_RIVER, SETTING_SHELF};
        use vd_terrain::artifact::{ARTIFACT_VERSION, Artifact, ROW_BYTES, Row};
        let moon = vd_terrain::home::home_moon();
        let lattice = vd_terrain::macro_lattice::MacroLattice::of(&moon).expect("a lattice");
        let n = lattice.node_count();
        let z16 = vec![500 * 16; n];
        let mut column = Column::start(&z16);
        let package = |thick: i32, setting: u8| Package {
            thick: thick * 16,
            age: 9,
            first: 2,
            setting,
            share: 100,
            evap: 0,
        };
        for (k, &z) in z16.iter().enumerate() {
            let (_, _, j) = lattice.split(k as u32);
            let folded = if j % 3 == 0 { PACKAGE_FOLDED } else { 0 };
            column.base[k] = z - 130 * 16;
            column.stack[k] = vec![
                package(100, SETTING_SHELF),
                package(30, SETTING_RIVER | folded),
            ];
        }
        column.belt = vec![false; n];
        column.boundary_m = vec![u32::MAX; n];
        let mut row = Row::from_bytes([0u8; ROW_BYTES]);
        row.z_m = 500;
        let world = Artifact {
            edge: lattice.edge,
            version: ARTIFACT_VERSION,
            sea_m: vd_terrain::artifact::DRY_M,
            rows: vec![row; n],
            pyramid: Vec::new(),
            pyramid_water: Vec::new(),
            coast: Vec::new(),
            lakes: Vec::new(),
            structure: Vec::new(),
        };
        assert_eq!(thickness_from_record(&lattice, &world, 2), None);
        let recorded = world.with_structure(&lattice, &column, 2);
        let fill = thickness_from_record(&lattice, &recorded, 2).expect("the record");
        for (k, m) in fill.iter().enumerate() {
            let (_, _, j) = lattice.split(k as u32);
            assert_eq!(*m, if j % 3 == 0 { 0.0 } else { 30.0 }, "node {k}");
        }
    }
}
