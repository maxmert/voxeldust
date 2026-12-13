//! ★ THE EYE'S RULE AT A STILL STAND (ruling B27; the grass's flicker gate, B317): a recording of consecutive frames with the
//! eye and the ground still — so every pixel's ground stands where it stood, and the judge's reprojection is the identity — read by
//! the eye's rule (`vd_client_harness::eye`): each step of four frames (the middle two, the frames round them), every pixel of the
//! named rows judged as still ground, its patches and windows against Blackwell's thresholds through Crumey's law; a change the eye
//! sees half of the time has visibility one. Prints, over the recording's steps: how many steps hold a seen change, the seen patches
//! and windows by part (held, flicker), and the largest visibility with its area and contrast.
//!
//! Usage: `cargo run --release -p vd-bins --features dev-control --example still_eye -- <frames dir> [first row share] [fov_y deg]
//! [skip frames]` — the frames `*_rec-NNNN.png` of a `vdctl record --consecutive` (the display picture: the engine's dither in it).

use std::path::PathBuf;

use vd_client_harness::eye::{
    EyePair, Part, REFERENCE_DISPLAY, SEEN, StepReads, arcmin_per_px, patches_with_pixels, pops,
    windows,
};
use vd_client_harness::pop::{PixelClass, PixelRead};

/// A seen patch: its visibility, the frame of its step, its place, its area (square arcminutes), its contrast and its part.
type Seen = (f64, usize, (usize, usize), f64, f64, &'static str);

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = PathBuf::from(args.get(1).expect("the frames' folder"));
    let top: f64 = args.get(2).and_then(|a| a.parse().ok()).unwrap_or(0.5);
    let fov_deg: f64 = args.get(3).and_then(|a| a.parse().ok()).unwrap_or(45.0);
    let skip: usize = args.get(4).and_then(|a| a.parse().ok()).unwrap_or(8);
    let mut names: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("the frames' folder")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .and_then(|n| n.strip_suffix(".png"))
                .and_then(|n| n.rsplit_once("_rec-"))
                .is_some_and(|(_, k)| !k.is_empty() && k.bytes().all(|b| b.is_ascii_digit()))
        })
        .collect();
    names.sort();
    let frames: Vec<(Vec<u8>, usize, usize)> = names
        .iter()
        .skip(skip)
        .map(|p| {
            let im = image::open(p).expect("a frame").to_rgba8();
            let (w, h) = im.dimensions();
            (im.into_raw(), w as usize, h as usize)
        })
        .collect();
    let (w, h) = (frames[0].1, frames[0].2);
    let apx = arcmin_per_px(fov_deg.to_radians(), h);
    let y0 = (top * h as f64) as usize;
    let mut steps = 0usize;
    let mut steps_seen = 0usize;
    let mut seen = [(0usize, 0usize); 2];
    let mut worst: Option<(f64, f64, f64, &'static str)> = None;
    let mut strongest: Vec<Seen> = Vec::new();
    let mut step_max: Vec<(usize, f64)> = Vec::new();
    for k in 0..frames.len().saturating_sub(3) {
        let (f0, f1, f2, f3) = (
            &frames[k].0,
            &frames[k + 1].0,
            &frames[k + 2].0,
            &frames[k + 3].0,
        );
        let reads_of = |other: &[u8]| -> Vec<PixelRead> {
            let mut r = Vec::with_capacity(w * (h - y0));
            for y in y0..h {
                for x in 0..w {
                    let i = (y * w + x) * 4;
                    let step = (0..3)
                        .map(|c| f2[i + c].abs_diff(other[i + c]))
                        .max()
                        .unwrap_or(0);
                    r.push(PixelRead {
                        x,
                        y,
                        step,
                        class: PixelClass::Still,
                        matched: y * w + x,
                        place: [x as f64, y as f64],
                    });
                }
            }
            r
        };
        let (step, before, after) = (reads_of(f1), reads_of(f0), reads_of(f3));
        let pair = EyePair {
            first: f1,
            second: f2,
            before: Some(f0),
            after: Some(f3),
            width: w,
            height: h,
            arcmin_per_px: apx,
            display: REFERENCE_DISPLAY,
            dithered: true,
        };
        let reads = StepReads {
            step: &step,
            before: &before,
            after: &after,
        };
        let found = patches_with_pixels(&pair, &reads);
        let wins = windows(&pair, &reads);
        let sightings: Vec<_> = found.iter().map(|(s, _)| s.clone()).collect();
        let popped = pops(&sightings, &wins, apx);
        // (2026-12-12, rung_blend.md §7: each step's strongest change, patch or window, for the counts over a level.)
        step_max.push((
            k + 2,
            sightings
                .iter()
                .chain(wins.iter().map(|(s, _)| s))
                .map(|s| s.visibility)
                .fold(0.0, f64::max),
        ));
        steps += 1;
        if !popped.is_empty() {
            steps_seen += 1;
        }
        for s in sightings.iter().filter(|s| s.visibility >= SEEN) {
            seen[usize::from(s.part == Part::Flicker)].0 += 1;
        }
        for (s, n) in &wins {
            if s.visibility >= SEEN {
                seen[usize::from(s.part == Part::Flicker)].1 += *n as usize;
            }
        }
        for s in &sightings {
            if s.visibility >= SEEN {
                let part = if s.part == Part::Flicker {
                    "flicker"
                } else {
                    "held"
                };
                strongest.push((s.visibility, k + 2, s.at, s.area_arcmin2, s.contrast, part));
            }
        }
        for s in sightings.iter().chain(wins.iter().map(|(s, _)| s)) {
            if worst.is_none_or(|(v, ..)| s.visibility > v) {
                let part = if s.part == Part::Flicker {
                    "flicker"
                } else {
                    "held"
                };
                worst = Some((s.visibility, s.area_arcmin2, s.contrast, part));
            }
        }
    }
    println!(
        "{}: {} frames, {} steps read over rows {}..{} at {:.2}′ a pixel; steps holding a seen change {}; seen patches held {} \
         flicker {}; seen windows held {} flicker {}",
        dir.display(),
        frames.len(),
        steps,
        y0,
        h,
        apx,
        steps_seen,
        seen[0].0,
        seen[1].0,
        seen[0].1,
        seen[1].1
    );
    strongest.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (v, frame, at, area, c, part) in strongest.iter().take(8) {
        println!(
            "  seen patch: level {v:.1} ({part}) frame {frame} at {at:?}, {area:.1} square arcminutes, {:.1} % contrast",
            100.0 * c
        );
    }
    // ★ THE STEPS OVER A LEVEL (2026-12-12): how many steps' strongest change passes 10, 30 and 100, and the frames over 30.
    let over = |l: f64| step_max.iter().filter(|(_, v)| *v >= l).count();
    println!(
        "  steps whose strongest change passes level 10: {}, 30: {}, 100: {}; over 30 at frames {:?}",
        over(10.0),
        over(30.0),
        over(100.0),
        step_max
            .iter()
            .filter(|(_, v)| *v >= 30.0)
            .map(|(f, v)| (*f, (v * 10.0).round() / 10.0))
            .collect::<Vec<_>>()
    );
    let n = strongest.len().max(1) as f64;
    let small = strongest.iter().filter(|s| s.3 < 20.0).count() as f64;
    println!(
        "  seen patches under 20 square arcminutes (about three pixels): {:.1} %",
        100.0 * small / n
    );
    if let Some((v, a, c, part)) = worst {
        println!(
            "the most visible: level {v:.2} ({part}), {a:.1} square arcminutes at {:.2} % contrast",
            100.0 * c
        );
    }
}
