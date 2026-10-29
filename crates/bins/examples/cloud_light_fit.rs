//! ★ THE CLOUDS' LIGHT FITTED TO THE TWO-STREAM LAW (ruling B150, M-CLOUD-CAL): takram's march lights a cloud by single
//! scattering plus octaves of multiple scattering (Wrenninge et al. 2013: octave `i` contributes `aⁱ`, attenuates by `bⁱ`
//! and flattens the phase by `cⁱ`; takram's constants 0.5/0.5/0.5). This bench computes what those very terms give a
//! homogeneous plane-parallel cloud slab — its plane albedo and its diffuse transmission, over the view hemisphere — and fits
//! `(a, b, c)` to the δ-Eddington two-stream law for conservative scattering (Meador & Weaver 1980, the Eddington case;
//! Joseph, Wiscombe & Weinman 1976, the δ scaling) for water droplets (`g` = 0.85, Hansen & Travis 1974), over optical
//! depths 1–300 and suns from 0.2 to 1 in μ₀. Energy kept: the slab's reflection, diffuse and direct transmission never
//! sum past the light that enters.
//!
//! `cargo run --release -p vd-bins --example cloud_light_fit` prints takram's table, the fit, its table and the residuals.

use std::f64::consts::PI;

/// The droplets' asymmetry (Hansen & Travis 1974).
const G_DROPLETS: f64 = 0.85;
/// takram's dual lobe (`clouds_march.wgsl`'s `SCATTER_ANISOTROPY`, `SCATTER_ANISOTROPY_MIX`) and its octaves.
const LOBES: [f64; 2] = [0.7, -0.2];
const LOBE_MIX: f64 = 0.5;
const OCTAVES: i32 = 8;
const TAUS: [f64; 7] = [1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0];
const MU0S: [f64; 5] = [0.2, 0.4, 0.6, 0.8, 1.0];
const VIEW_MU: usize = 24;
const VIEW_PHI: usize = 36;

fn henyey_greenstein(g: f64, cos_theta: f64) -> f64 {
    let g2 = g * g;
    (1.0 - g2) / (4.0 * PI * (1.0 + g2 - 2.0 * g * cos_theta).max(1.0e-7).powf(1.5))
}

fn phase(cos_theta: f64, attenuation: f64) -> f64 {
    (1.0 - LOBE_MIX) * henyey_greenstein(LOBES[0] * attenuation, cos_theta)
        + LOBE_MIX * henyey_greenstein(LOBES[1] * attenuation, cos_theta)
}

/// The law: the plane albedo and the diffuse transmission of a slab of optical depth `tau` under a sun at `mu0`.
fn law(tau: f64, mu0: f64) -> (f64, f64) {
    law_g(tau, mu0, G_DROPLETS)
}

/// [`law`] for droplets of asymmetry `g`.
fn law_g(tau: f64, mu0: f64, g: f64) -> (f64, f64) {
    let f = g * g;
    let tau_d = (1.0 - f) * tau;
    let g_d = g / (1.0 + g);
    let gamma1 = 3.0 * (1.0 - g_d) / 4.0;
    let gamma3 = (2.0 - 3.0 * g_d * mu0) / 4.0;
    let r = (gamma1 * tau_d + (gamma3 - gamma1 * mu0) * (1.0 - (-tau_d / mu0).exp()))
        / (1.0 + gamma1 * tau_d);
    let t = 1.0 - r - (-tau / mu0).exp();
    (r, t.max(0.0))
}

/// The march's terms on the same slab: `(plane albedo, diffuse transmission)`.
fn model(tau: f64, mu0: f64, [a, b, c]: [f64; 3]) -> (f64, f64) {
    let s0 = (1.0 - mu0 * mu0).max(0.0).sqrt();
    let (mut r, mut t) = (0.0, 0.0);
    for i in 0..VIEW_MU {
        let mv = (i as f64 + 0.5) / VIEW_MU as f64;
        let sv = (1.0 - mv * mv).sqrt();
        for j in 0..VIEW_PHI {
            let phi = (j as f64 + 0.5) * 2.0 * PI / VIEW_PHI as f64;
            // The view ray going down into the slab from above, and up into it from below.
            let cos_r = -s0 * sv * phi.cos() - mu0 * mv;
            let cos_t = s0 * sv * phi.cos() + mu0 * mv;
            let (mut lr, mut lt) = (0.0, 0.0);
            for o in 0..OCTAVES {
                let (ai, bi, ci) = (a.powi(o), b.powi(o), c.powi(o));
                let k = bi / mu0;
                lr +=
                    ai * phase(cos_r, ci) * (1.0 - (-tau * (1.0 / mv + k)).exp()) / (1.0 + k * mv);
                let d = 1.0 - k * mv;
                let through = if d.abs() < 1.0e-9 {
                    tau / mv * (-tau / mv).exp()
                } else {
                    ((-k * tau).exp() - (-tau / mv).exp()) / d
                };
                lt += ai * phase(cos_t, ci) * through;
            }
            r += lr * mv;
            t += lt * mv;
        }
    }
    let w = (1.0 / VIEW_MU as f64) * (2.0 * PI / VIEW_PHI as f64) / mu0;
    (r * w, t * w)
}

/// ★ THE TWO-STREAM SOURCE (option two): the diffuse fluxes inside a conservative δ-Eddington slab (Meador & Weaver 1980,
/// solved for a black floor), `(F↑, F↓)` at δ-scaled depth `t` of `tau` (both δ-scaled), per unit of the beam's irradiance.
fn diffuse_fluxes(t: f64, tau: f64, mu0: f64) -> (f64, f64) {
    diffuse_fluxes_g(t, tau, mu0, G_DROPLETS)
}

/// [`diffuse_fluxes`] for droplets of asymmetry `g`.
fn diffuse_fluxes_g(t: f64, tau: f64, mu0: f64, g: f64) -> (f64, f64) {
    let g_d = g / (1.0 + g);
    let gamma = 3.0 * (1.0 - g_d) / 4.0;
    // The first scattering's split up and down: the droplets' δ-scaled asymmetry, or (`first-split takram`) the asymmetry
    // of takram's own single-scattering phase, so the diffuse field holds the first scattering the march draws.
    let g_first = if std::env::args().any(|a| a == "first-split") {
        (1.0 - LOBE_MIX) * LOBES[0] + LOBE_MIX * LOBES[1]
    } else {
        g_d
    };
    let gamma3 = (2.0 - 3.0 * g_first * mu0) / 4.0;
    let gamma4 = 1.0 - gamma3;
    let e_t = (-tau / mu0).exp();
    let r = (gamma * tau + (gamma3 - gamma * mu0) * (1.0 - e_t)) / (1.0 + gamma * tau);
    let e = (-t / mu0).exp();
    let n = r * mu0 + mu0 * (e - 1.0);
    let integral_n = r * mu0 * t + mu0 * (mu0 * (1.0 - e) - t);
    let m = r * mu0 + 2.0 * gamma * integral_n + (gamma4 - gamma3) * mu0 * (1.0 - e);
    ((m + n) / 2.0, (m - n) / 2.0)
}

/// The march with the two-stream source in place of the octaves past the first: `(plane albedo, diffuse transmission)`.
fn model_two_stream(tau: f64, mu0: f64) -> (f64, f64) {
    model_two_stream_with(tau, mu0, true)
}

/// ★ THE DROPLETS' PHASE (Jendersie & d'Eon 2023, "An Approximate Mie Scattering Function for Fog and Cloud Rendering",
/// SIGGRAPH '23 Talks, eqs. 2–7): Henyey–Greenstein's forward peak blended with Draine's phase, the four parameters fitted to
/// Mie scattering by water droplets of mean diameter `d` (µm, 5–50; log-normal, σ 0.25, averaged over 400–700 nm).
fn droplet_params(d: f64) -> (f64, f64, f64, f64) {
    let g_hg = (-0.0990567 / (d - 1.67154)).exp();
    let g_d = (-2.20679 / (d + 3.91029) - 0.428934).exp();
    let alpha = (3.62489 - 8.29288 / (d + 5.52825)).exp();
    let w_d = (-0.599085 / (d - 0.641583) - 0.665888).exp();
    (g_hg, g_d, alpha, w_d)
}

fn draine(g: f64, alpha: f64, cos_theta: f64) -> f64 {
    henyey_greenstein(g, cos_theta) * (1.0 + alpha * cos_theta * cos_theta)
        / (1.0 + alpha * (1.0 + 2.0 * g * g) / 3.0)
}

fn droplet_phase(d: f64, cos_theta: f64) -> f64 {
    let (g_hg, g_d, alpha, w_d) = droplet_params(d);
    (1.0 - w_d) * henyey_greenstein(g_hg, cos_theta) + w_d * draine(g_d, alpha, cos_theta)
}

/// The droplets' phase over the sphere (its integral, one when normalised) and its mean cosine, by the angle from the
/// forward direction on a grid crowded at the forward peak.
fn droplet_moments(d: f64) -> (f64, f64) {
    let n = 200_000;
    let (mut norm, mut mean) = (0.0, 0.0);
    for i in 0..n {
        let u = (i as f64 + 0.5) / n as f64;
        let theta = PI * u * u * u;
        let d_theta = 3.0 * PI * u * u / n as f64;
        let w = 2.0 * PI * theta.sin() * d_theta * droplet_phase(d, theta.cos());
        norm += w;
        mean += w * theta.cos();
    }
    (norm, mean)
}

/// ★ THE SINGLE SCATTERING BY THE DROPLETS' PHASE on the slab: `(plane albedo, diffuse transmission)` of the first scattering
/// alone, the leaving directions about the beam on a grid crowded at its forward peak (a peak a few tenths of a degree wide).
fn single_droplets(tau: f64, mu0: f64, d: f64, f: f64) -> (f64, f64) {
    // The beam the first scattering sees: `e^(−(1−f)·z/μ₀)` — with `f` the δ scaling's forward share (nought: the bare beam),
    // the light scattered into the droplets' forward peak still travelling along it.
    let k = (1.0 - f) / mu0;
    let s0 = (1.0 - mu0 * mu0).max(0.0).sqrt();
    let beam = [s0, 0.0, -mu0];
    let e1 = [mu0, 0.0, s0];
    let (nu, npsi) = (3000, 180);
    let (mut r, mut t) = (0.0, 0.0);
    for i in 0..nu {
        let u = (i as f64 + 0.5) / nu as f64;
        let theta = PI * u * u * u;
        let d_theta = 3.0 * PI * u * u / nu as f64;
        let p = droplet_phase(d, theta.cos());
        for j in 0..npsi {
            let psi = (j as f64 + 0.5) * 2.0 * PI / npsi as f64;
            let mz = theta.cos() * beam[2] + theta.sin() * psi.cos() * e1[2];
            let d_omega = theta.sin() * d_theta * 2.0 * PI / npsi as f64;
            if mz > 1.0e-9 {
                let l = p * (1.0 - (-tau * (k + 1.0 / mz)).exp()) / (1.0 + k * mz);
                r += l * mz * d_omega;
            } else if mz < -1.0e-9 {
                let mv = -mz;
                let l = if (1.0 - k * mv).abs() < 1.0e-9 {
                    p * tau / mv * (-tau / mv).exp()
                } else {
                    p * ((-k * tau).exp() - (-tau / mv).exp()) / (1.0 - k * mv)
                };
                t += l * mv * d_omega;
            }
        }
    }
    (r / mu0, t / mu0)
}

/// The march's terms on the slab with the two-stream source, the single scattering by takram's phase or (`single` false)
/// none: `(plane albedo, diffuse transmission)`.
fn model_two_stream_with(tau: f64, mu0: f64, single_on: bool) -> (f64, f64) {
    model_two_stream_g(tau, mu0, single_on, G_DROPLETS)
}

fn model_two_stream_g(tau: f64, mu0: f64, single_on: bool, g: f64) -> (f64, f64) {
    let f = g * g;
    let s0 = (1.0 - mu0 * mu0).max(0.0).sqrt();
    // Eight steps an optical depth at least: the light leaving a thick slab comes from its first few.
    let steps = (tau * 8.0).ceil().max(400.0) as usize;
    let (mut r, mut t) = (0.0, 0.0);
    for i in 0..VIEW_MU {
        let mv = (i as f64 + 0.5) / VIEW_MU as f64;
        let sv = (1.0 - mv * mv).sqrt();
        for j in 0..VIEW_PHI {
            let phi = (j as f64 + 0.5) * 2.0 * PI / VIEW_PHI as f64;
            let cos_r = -s0 * sv * phi.cos() - mu0 * mv;
            let cos_t = s0 * sv * phi.cos() + mu0 * mv;
            let (mut lr, mut lt) = (0.0, 0.0);
            for k in 0..steps {
                let z = (k as f64 + 0.5) / steps as f64 * tau;
                let dz = tau / steps as f64;
                let (up, down) = diffuse_fluxes_g((1.0 - f) * z, (1.0 - f) * tau, mu0, g);
                let i0 = (up + down) / (2.0 * PI);
                let i1 = 3.0 * (up - down) / (4.0 * PI);
                let single = if single_on { (-z / mu0).exp() } else { 0.0 };
                // Upward to an eye above (μ = +mv), downward to an eye below (μ = −mv); the full phase's first moment g.
                let source_r = single * phase(cos_r, 1.0) + i0 + g * mv * i1;
                let source_t = single * phase(cos_t, 1.0) + i0 - g * mv * i1;
                lr += source_r * (-z / mv).exp() * dz / mv;
                lt += source_t * (-(tau - z) / mv).exp() * dz / mv;
            }
            r += lr * mv;
            t += lt * mv;
        }
    }
    let w = (1.0 / VIEW_MU as f64) * (2.0 * PI / VIEW_PHI as f64) / mu0;
    (r * w, t * w)
}

/// The squared misfit over the grid, and the energy's excess (nought when kept).
fn misfit(p: [f64; 3]) -> (f64, f64) {
    let (mut e, mut excess) = (0.0, 0.0_f64);
    for &tau in &TAUS {
        for &mu0 in &MU0S {
            let (r, t) = model(tau, mu0, p);
            let (rl, tl) = law(tau, mu0);
            e += (r - rl).powi(2) + (t - tl).powi(2);
            excess = excess.max(r + t + (-tau / mu0).exp() - 1.0);
        }
    }
    (e, excess)
}

fn objective(p: [f64; 3]) -> f64 {
    if p.iter().any(|v| *v <= 0.0) || p[1] > 1.0 || p[2] > 1.0 {
        return f64::INFINITY;
    }
    let (e, excess) = misfit(p);
    e + 100.0 * excess.max(0.0).powi(2)
}

fn table(p: [f64; 3]) {
    for &tau in &TAUS {
        let row: Vec<String> = MU0S
            .iter()
            .map(|&mu0| {
                let (r, t) = model(tau, mu0, p);
                let (rl, tl) = law(tau, mu0);
                format!("μ₀ {mu0:.1}: R {r:.2}/{rl:.2} T {t:.2}/{tl:.2}")
            })
            .collect();
        println!("  τ {tau:>6}  {}", row.join(" | "));
    }
}

/// Nelder–Mead from `start`.
fn fit(start: [f64; 3]) -> [f64; 3] {
    let mut simplex: Vec<[f64; 3]> = vec![start];
    for k in 0..3 {
        let mut p = start;
        p[k] *= 1.2;
        simplex.push(p);
    }
    let mut values: Vec<f64> = simplex.iter().map(|p| objective(*p)).collect();
    for _ in 0..400 {
        let mut order: Vec<usize> = (0..4).collect();
        order.sort_by(|&i, &j| values[i].total_cmp(&values[j]));
        simplex = order.iter().map(|&i| simplex[i]).collect();
        values = order.iter().map(|&i| values[i]).collect();
        let centroid: [f64; 3] =
            std::array::from_fn(|k| (0..3).map(|i| simplex[i][k]).sum::<f64>() / 3.0);
        let along = |s: f64| -> [f64; 3] {
            std::array::from_fn(|k| centroid[k] + s * (simplex[3][k] - centroid[k]))
        };
        let reflected = along(-1.0);
        let fr = objective(reflected);
        if fr < values[0] {
            let expanded = along(-2.0);
            let fe = objective(expanded);
            (simplex[3], values[3]) = if fe < fr {
                (expanded, fe)
            } else {
                (reflected, fr)
            };
        } else if fr < values[2] {
            (simplex[3], values[3]) = (reflected, fr);
        } else {
            let contracted = along(0.5);
            let fc = objective(contracted);
            if fc < values[3] {
                (simplex[3], values[3]) = (contracted, fc);
            } else {
                for i in 1..4 {
                    simplex[i] = std::array::from_fn(|k| {
                        simplex[0][k] + 0.5 * (simplex[i][k] - simplex[0][k])
                    });
                    values[i] = objective(simplex[i]);
                }
            }
        }
    }
    let best = (0..4)
        .min_by(|&i, &j| values[i].total_cmp(&values[j]))
        .unwrap_or(0);
    simplex[best]
}

fn main() {
    println!("THE TWO-STREAM SOURCE (option two) against the law:");
    for &tau in &TAUS {
        let row: Vec<String> = MU0S
            .iter()
            .map(|&mu0| {
                let (r, t) = model_two_stream(tau, mu0);
                let (rl, tl) = law(tau, mu0);
                let all = r + t + (-tau / mu0).exp();
                format!("μ₀ {mu0:.1}: R {r:.2}/{rl:.2} T {t:.2}/{tl:.2} Σ {all:.2}")
            })
            .collect();
        println!("  τ {tau:>6}  {}", row.join(" | "));
    }
    if std::env::args().any(|a| a == "two-stream") {
        return;
    }
    if std::env::args().any(|a| a == "droplets") {
        for d in [10.0, 20.0, 30.0] {
            let (norm, mean) = droplet_moments(d);
            let (g_hg, g_d, alpha, w_d) = droplet_params(d);
            println!(
                "THE DROPLETS' PHASE at d {d} µm (g_HG {g_hg:.4}, g_D {g_d:.4}, α {alpha:.2}, w_D {w_d:.4}): ∫ {norm:.4}, \
                 mean cosine {mean:.4}"
            );
            let g = if std::env::args().any(|a| a == "own-g") {
                mean
            } else {
                G_DROPLETS
            };
            let f = if std::env::args().any(|a| a == "bare-beam") {
                0.0
            } else if std::env::args().any(|a| a == "peak-beam") {
                // The droplets' narrow forward peak alone (the fit's Henyey–Greenstein lobe: the diffraction peak).
                1.0 - w_d
            } else {
                g * g
            };
            println!("  the law's g {g:.4}, the beam's forward share {f:.4}");
            for &tau in &TAUS {
                let row: Vec<String> = MU0S
                    .iter()
                    .map(|&mu0| {
                        let (rs, ts) = single_droplets(tau, mu0, d, f);
                        let (rd, td) = model_two_stream_g(tau, mu0, false, g);
                        let (r, t) = (rs + rd, ts + td);
                        let (rl, tl) = law_g(tau, mu0, g);
                        let all = r + t + (-tau / mu0).exp();
                        format!("μ₀ {mu0:.1}: R {r:.2}/{rl:.2} T {t:.2}/{tl:.2} Σ {all:.2}")
                    })
                    .collect();
                println!("  τ {tau:>6}  {}", row.join(" | "));
            }
        }
        return;
    }
    let takram = [0.5, 0.5, 0.5];
    println!(
        "takram's constants {takram:?}: misfit {:.3}, energy excess {:.3}",
        misfit(takram).0,
        misfit(takram).1
    );
    table(takram);
    let mut best = takram;
    let mut best_value = objective(takram);
    for start in [
        [0.5, 0.5, 0.5],
        [0.9, 0.5, 0.5],
        [1.2, 0.4, 0.8],
        [0.8, 0.2, 0.9],
        [1.0, 0.6, 0.3],
    ] {
        let p = fit(start);
        let v = objective(p);
        println!("from {start:?}: {p:.4?} → {v:.4}");
        if v < best_value {
            (best, best_value) = (p, v);
        }
    }
    let (e, excess) = misfit(best);
    println!(
        "THE FIT: a {:.4}, b {:.4}, c {:.4}: misfit {e:.4}, energy excess {excess:.4}",
        best[0], best[1], best[2]
    );
    table(best);
}
