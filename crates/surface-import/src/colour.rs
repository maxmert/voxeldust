//! The colour's normalisation to its substance's colour, and the sRGB transfer.
//!
//! ★ THE MEAN IS THE SUBSTANCE'S (the surface design §6.1: "measure the colour map's mean; scale it to the kind's law
//! colour with a non-clipping remap for bright kinds"). Each channel is first scaled so its mean is the target; where a
//! texel would then leave [0, 1] (snow's bright scan scaled up, or a dark one pushed below nought), the colour is remapped
//! AFFINELY ABOUT THE TARGET by the largest factor `k ≤ 1` that keeps every texel of every channel inside — so the mean
//! stays exactly the target and nothing is clipped; only the contrast the range cannot hold is given up, and that factor is
//! reported. ★ ONE FACTOR FOR THE THREE CHANNELS (the owner, 2026-11-09): a texel's departure from the mean keeps its hue —
//! a factor per channel tinted a scan's dark and bright patches (an orange sandstone's red kept whole and its blue cut to
//! 0.46 drew purple streaks).

use crate::Img;

/// The factor the colour's contrast kept, once per channel and the same in each (1: none lost).
pub type Kept = Vec<f64>;

/// Moves each of the first three channels' mean onto `target` (linear albedo) without clipping, by one contrast factor for
/// the three; returns that factor for each channel.
pub fn normalise(img: &mut Img, target: [f64; 3]) -> Result<Kept, String> {
    let mean = img.mean();
    let mut scales = [0.0; 3];
    let mut k: f64 = 1.0;
    for (ch, &t) in target.iter().enumerate() {
        if !(0.0..=1.0).contains(&t) {
            return Err(format!(
                "the target's channel {ch} ({t}) is outside an albedo's range"
            ));
        }
        let m = mean[ch];
        if m <= 0.0 {
            return Err(format!("the scan's channel {ch} has no light (mean {m})"));
        }
        let scale = t / m;
        scales[ch] = scale;
        let (lo, hi) = img.data.iter().skip(ch).step_by(img.channels).fold(
            (f64::INFINITY, f64::NEG_INFINITY),
            |(lo, hi), v| {
                let s = f64::from(*v) * scale;
                (lo.min(s), hi.max(s))
            },
        );
        // The largest contrast factor that keeps this channel's [lo, hi] (about t) inside [0, 1]; the colour takes the
        // smallest of the three.
        if hi > 1.0 {
            k = k.min((1.0 - t) / (hi - t));
        }
        if lo < 0.0 {
            k = k.min(t / (t - lo));
        }
    }
    for (ch, (&t, &scale)) in target.iter().zip(&scales).enumerate() {
        for v in img.data.iter_mut().skip(ch).step_by(img.channels) {
            let s = f64::from(*v) * scale;
            *v = (t + (s - t) * k) as f32;
        }
    }
    Ok(vec![k; 3])
}

/// The sRGB encoding of a linear value in [0, 1].
pub fn linear_to_srgb(v: f32) -> f32 {
    let v = v.clamp(0.0, 1.0);
    if v <= 0.003_130_8 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// The linear value of an sRGB-encoded one in [0, 1].
pub fn srgb_to_linear(v: f32) -> f32 {
    let v = v.clamp(0.0, 1.0);
    if v <= 0.040_45 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp(side: usize, lo: f32, hi: f32) -> Img {
        let mut img = Img::new(side, 4);
        let n = side * side;
        for (i, texel) in img.data.chunks_exact_mut(4).enumerate() {
            let v = lo + (hi - lo) * i as f32 / (n - 1) as f32;
            texel.copy_from_slice(&[v, v * 0.9, v * 0.8, 1.0]);
        }
        img
    }

    #[test]
    fn a_dark_scan_takes_the_target_mean_by_scale_alone() {
        let mut img = ramp(8, 0.05, 0.35);
        let kept = normalise(&mut img, [0.30, 0.29, 0.27]).expect("a lawful target");
        let mean = img.mean();
        for (m, t) in mean.iter().zip([0.30, 0.29, 0.27]) {
            assert!((m - t).abs() < 1e-5, "{m} against {t}");
        }
        assert!(kept.iter().all(|k| (*k - 1.0).abs() < 1e-12), "{kept:?}");
    }

    #[test]
    fn a_bright_kind_keeps_its_mean_and_never_clips() {
        // A snow scan whose scaled peaks would pass one.
        let mut img = ramp(8, 0.3, 1.0);
        let kept = normalise(&mut img, [0.85, 0.87, 0.90]).expect("a lawful target");
        for (m, t) in img.mean().iter().zip([0.85, 0.87, 0.90]) {
            assert!((m - t).abs() < 1e-5, "{m} against {t}");
        }
        for (lo, hi) in img.range().into_iter().take(3) {
            assert!(lo >= -1e-6 && hi <= 1.0 + 1e-6, "{lo}..{hi}");
        }
        assert!(kept.iter().any(|k| *k < 1.0), "{kept:?}");
    }

    #[test]
    fn a_texels_departure_from_the_mean_keeps_its_hue() {
        // An orange scan whose red has room and whose blue would leave [0, 1]: one factor for the three channels, so
        // every texel's departure from the target stays in the scan's own proportion (no channel's contrast cut alone).
        let mut img = Img::new(2, 3);
        img.data.copy_from_slice(&[
            0.20, 0.10, 0.02, 0.60, 0.30, 0.40, 0.40, 0.20, 0.06, 0.40, 0.20, 0.12,
        ]);
        let before = img.data.clone();
        let target = [0.40, 0.20, 0.60];
        let kept = normalise(&mut img, target).expect("a lawful target");
        assert!(kept[0] < 1.0, "{kept:?}");
        assert_eq!(kept[0], kept[1]);
        assert_eq!(kept[1], kept[2]);
        let mean = [0.40, 0.20, 0.15];
        for (texel, src) in img.data.chunks_exact(3).zip(before.chunks_exact(3)) {
            for ch in 0..3 {
                let scaled = f64::from(src[ch]) * target[ch] / mean[ch];
                let want = target[ch] + (scaled - target[ch]) * kept[0];
                assert!((f64::from(texel[ch]) - want).abs() < 1e-6, "{texel:?}");
                assert!(
                    (0.0..=1.0 + 1e-6).contains(&f64::from(texel[ch])),
                    "{texel:?}"
                );
            }
        }
        for (m, t) in img.mean().iter().zip(target) {
            assert!((m - t).abs() < 1e-6, "{m} against {t}");
        }
    }

    #[test]
    fn the_srgb_transfer_round_trips() {
        for i in 0..=20 {
            let v = i as f32 / 20.0;
            assert!((srgb_to_linear(linear_to_srgb(v)) - v).abs() < 1e-5);
        }
    }
}
