// ★ THE FALLING WATER'S LAWS (WP4 slice W4.2, the weather design §18): the drops' and the flakes' size spectra and fall
// speeds, one source for the clouds' march (`rain_here_now`: the kinds' mean fall speeds) and the near rain pass
// (`rain.wesl`: each drawn drop's size and speed). No bindings.
//
// THE DROPS: Marshall & Palmer 1948 — `N(D) = N₀·e^(−ΛD)`, N₀ = 8 000 m⁻³ mm⁻¹, Λ = 4.1·R^−0.21 mm⁻¹ (R mm/h); fall speed
// Atlas, Srivastava & Sekhon 1973, `v = 9.65 − 10.3·e^(−0.6D)` m/s (D mm, fitted to Gunn & Kinzer's sea-level air — a NAMED
// Earth calibration; on another air Beard 1976's law with the body's gravity and air, owed when a second body rains).
// THE FLAKES: Gunn & Marshall 1958 — N₀ = 3 800·R^−0.87 m⁻³ mm⁻¹, Λ = 2.55·R^−0.48 mm⁻¹ (D the melted diameter, R the water's
// rate); fall speed Locatelli & Hobbs 1974 for aggregates of unrimed dendrites, `v = 0.8·D^0.16` m/s (D the flake's largest
// size, mm). A flake's largest size over its melted diameter: `(ρ_water/ρ_flake)^(1/3)` at a flake's bulk density of
// 100 kg/m³ — a NAMED Earth reading (fresh aggregates hold 0.05–0.2 g/cm³; Magono & Nakamura 1965's size law owed).
// THE LEAST VISIBLE: drops under half a millimetre and flakes under a millimetre melted hold under a hundredth of a pixel's light
// at a metre over the eye's integration time — the streaks' own law (`rain.wesl`) gives them nothing to see (named).

const MP_N0: f32 = 8000.0;
const MP_LAMBDA: f32 = 4.1;
const MP_LAMBDA_EXPONENT: f32 = -0.21;
const GM_N0: f32 = 3800.0;
const GM_N0_EXPONENT: f32 = -0.87;
const GM_LAMBDA: f32 = 2.55;
const GM_LAMBDA_EXPONENT: f32 = -0.48;
const DROP_LEAST_MM: f32 = 0.5;
const FLAKE_LEAST_MM: f32 = 1.0;
// (1 000 / 100)^(1/3).
const FLAKE_SIZE: f32 = 2.1544347;

// The drops' slope Λ, mm⁻¹, at `rate` mm/h.
fn rain_lambda(rate: f32) -> f32 {
    return MP_LAMBDA * pow(max(rate, 1.0e-4), MP_LAMBDA_EXPONENT);
}

// The flakes' slope Λ, mm⁻¹ (melted), at `rate` mm/h of water.
fn snow_lambda(rate: f32) -> f32 {
    return GM_LAMBDA * pow(max(rate, 1.0e-4), GM_LAMBDA_EXPONENT);
}

// The visible drops a cubic metre at `rate` mm/h: `∫ N₀·e^(−ΛD) dD` from the least visible size.
fn rain_number(rate: f32) -> f32 {
    let lambda = rain_lambda(rate);
    return MP_N0 / lambda * exp(-lambda * DROP_LEAST_MM);
}

// The visible flakes a cubic metre at `rate` mm/h of water.
fn snow_number(rate: f32) -> f32 {
    let lambda = snow_lambda(rate);
    return GM_N0 * pow(max(rate, 1.0e-4), GM_N0_EXPONENT) / lambda * exp(-lambda * FLAKE_LEAST_MM);
}

// A drop's fall speed, m/s, at its diameter `d` mm (Atlas et al. 1973).
fn drop_speed(d: f32) -> f32 {
    return max(9.65 - 10.3 * exp(-0.6 * d), 0.0);
}

// A flake's fall speed, m/s, at its melted diameter `d` mm (Locatelli & Hobbs 1974 on its largest size).
fn flake_speed(d: f32) -> f32 {
    return 0.8 * pow(d * FLAKE_SIZE, 0.16);
}
