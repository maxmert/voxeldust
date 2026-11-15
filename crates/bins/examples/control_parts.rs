//! ★ THE COPY'S CONTROL, PART BY PART (2026-11-13; `docs/investigation/2026-11-13/graded_front.md` §4): the game's full
//! solve and the solve copy (`vd_bins::solve_copy`, default laws) on the home moon, their artifacts compared part by part —
//! every row field, the pyramids, the coast mask, the sea's level, the lakes' record — with the state and climate fields
//! behind them. What `solve_copy::tests::the_control_is_the_games_own_solve` checks by one digest, read where it differs, in
//! minutes on the short axis.
//!
//! `control_parts [dry | wet | wet-short]`: the moon's own words (dry, airless), the home planet's air and a 3 × 10⁶ km³ sea
//! on the game's axis (414 passes; the seasons' chain makes it hours), or the same on the column test's short axis (passes of
//! 500 Myr, 17 passes, minutes).
#![allow(clippy::too_many_lines, reason = "a bench's readings")]

use vd_bins::solve_copy::{Laws, artifact_of, solve_copy_on};
use vd_terrain::artifact::Artifact;
use vd_terrain::home::{HOME_SYSTEM_AGE_YR, home_moon, home_moon_solve_words, home_solve_words};
use vd_terrain::solve::{Schedule, SolveWords};

fn count<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x != y).count() + a.len().abs_diff(b.len())
}

fn main() {
    let which = std::env::args().nth(1).unwrap_or_else(|| "dry".into());
    let moon = home_moon();
    let words = if which.starts_with("wet") {
        SolveWords {
            water_km3: 3_000_000,
            ..home_solve_words()
        }
    } else {
        home_moon_solve_words()
    };
    let cores = vd_terrain::par::Cores(std::thread::available_parallelism().map_or(1, usize::from));
    let mut schedule = Schedule::standard(HOME_SYSTEM_AGE_YR);
    // `wet-short`: the column test's short axis (passes of 500 Myr), the same laws in a few minutes.
    if which.ends_with("short") {
        schedule.t_max_yr = 500_000_000;
        schedule.t_min_yr = 50_000_000;
    }
    let t = std::time::Instant::now();
    let (state, facies, report, climate) =
        vd_terrain::solve::solve_full_shipped_on(&moon, &words, schedule, cores).expect("a solve");
    eprintln!("the game's solve {:.1} s", t.elapsed().as_secs_f64());
    let t = std::time::Instant::now();
    let copy =
        solve_copy_on(&moon, &words, schedule, &Laws::default(), true, cores).expect("a copy");
    eprintln!("the copy {:.1} s", t.elapsed().as_secs_f64());
    let game = Artifact::of(&state, &facies, &climate, words.water_km3 > 0);
    let ours = artifact_of(&words, &copy);
    println!("digest game {:?} copy {:?}", game.digest(), ours.digest());
    println!(
        "z {} water_z {} receiver {} discharge {} facies {} report_eq {}",
        count(&state.z, &copy.state.z),
        count(&state.water_z, &copy.state.water_z),
        count(&state.receiver, &copy.state.receiver),
        count(&state.discharge, &copy.state.discharge),
        count(&facies, &copy.facies),
        report == copy.report
    );
    println!(
        "state: sea_z {} / {}; z_flood {} pit {} province {} ocean {} rain {} lake_records {} / {} (differ {}); lake_level {} \
         lake_since {} laid {} removed {} pending {} uplift {}",
        state.sea_z,
        copy.state.sea_z,
        count(&state.z_flood, &copy.state.z_flood),
        count(&state.pit, &copy.state.pit),
        count(&state.province, &copy.state.province),
        count(&state.ocean, &copy.state.ocean),
        count(&state.rain, &copy.state.rain),
        state.lake_records.len(),
        copy.state.lake_records.len(),
        state.lake_records != copy.state.lake_records,
        count(&state.lake_level, &copy.state.lake_level),
        count(&state.lake_since_yr, &copy.state.lake_since_yr),
        count(&state.laid, &copy.state.laid),
        count(&state.removed, &copy.state.removed),
        count(&state.pending, &copy.state.pending),
        count(&state.uplift, &copy.state.uplift),
    );
    let (a, b) = (&climate, &copy.climate);
    println!(
        "climate: temperature {} rain {} aridity {} pet {} runoff {} frost {} ela {} upwind {} lapse {} / {}",
        count(&a.temperature_dk, &b.temperature_dk),
        count(&a.rain_mm_yr, &b.rain_mm_yr),
        count(&a.aridity_q8, &b.aridity_q8),
        count(&a.pet_mm_yr, &b.pet_mm_yr),
        count(&a.runoff_mm_yr, &b.runoff_mm_yr),
        count(&a.frost_z, &b.frost_z),
        count(&a.ela_z, &b.ela_z),
        count(&a.upwind, &b.upwind),
        a.lapse_mk_km,
        b.lapse_mk_km
    );
    let rows = |f: fn(&vd_terrain::artifact::Row) -> u8| {
        game.rows
            .iter()
            .zip(&ours.rows)
            .filter(|(x, y)| f(x) != f(y))
            .count()
    };
    println!(
        "artifact: sea_m {} / {}; rows z {} water {} receiver_facies {} discharge {} temperature {} rain {} aridity {} \
         province {}; pyramid {} pyramid_water {} coast {} lakes {} / {}",
        game.sea_m,
        ours.sea_m,
        game.rows
            .iter()
            .zip(&ours.rows)
            .filter(|(x, y)| x.z_m != y.z_m)
            .count(),
        game.rows
            .iter()
            .zip(&ours.rows)
            .filter(|(x, y)| x.water_m != y.water_m)
            .count(),
        rows(|r| r.receiver_facies),
        rows(|r| r.discharge_log),
        rows(|r| r.temperature),
        rows(|r| r.rain),
        rows(|r| r.aridity),
        rows(|r| r.province),
        game.pyramid != ours.pyramid,
        game.pyramid_water != ours.pyramid_water,
        count(&game.coast, &ours.coast),
        game.lakes.len(),
        ours.lakes.len()
    );
    if let Some(i) =
        (0..game.rows.len()).find(|&i| game.rows[i].to_bytes() != ours.rows[i].to_bytes())
    {
        println!(
            "first row apart: node {i}: game {:?} copy {:?}",
            game.rows[i], ours.rows[i]
        );
    }
}
