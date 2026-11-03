//! The mip chain: each level the 2 × 2 box mean of the one above, in linear light. On a power-of-two square the box tiles
//! the level exactly (no edge, so a wrapping edge needs no special case), and every level's mean is the source's mean —
//! the property the far view's colour rests on (the surface design §6.4).

use crate::Img;

/// One level down: each texel the mean of its 2 × 2 block.
pub fn halve(img: &Img) -> Img {
    let side = (img.side / 2).max(1);
    let c = img.channels;
    let mut out = Img::new(side, c);
    if img.side == 1 {
        out.data.clone_from(&img.data);
        return out;
    }
    for y in 0..side {
        for x in 0..side {
            for ch in 0..c {
                let at = |xx: usize, yy: usize| img.data[(yy * img.side + xx) * c + ch];
                let sum = at(2 * x, 2 * y)
                    + at(2 * x + 1, 2 * y)
                    + at(2 * x, 2 * y + 1)
                    + at(2 * x + 1, 2 * y + 1);
                out.data[(y * side + x) * c + ch] = 0.25 * sum;
            }
        }
    }
    out
}

/// The whole chain, level 0 first, down to 1 × 1.
pub fn chain(img: &Img) -> Vec<Img> {
    let mut levels = vec![img.clone()];
    while levels.last().map_or(1, |l| l.side) > 1 {
        let next = halve(levels.last().unwrap_or(img));
        levels.push(next);
    }
    levels
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_level_keeps_the_mean_and_the_chain_ends_at_one_texel() {
        let mut img = Img::new(16, 2);
        for (i, v) in img.data.iter_mut().enumerate() {
            *v = ((i * 37) % 101) as f32 / 100.0;
        }
        let levels = chain(&img);
        assert_eq!(levels.len(), 5);
        assert_eq!(levels.last().map(|l| l.side), Some(1));
        let mean = img.mean();
        for level in &levels {
            for (a, b) in level.mean().iter().zip(&mean) {
                assert!((a - b).abs() < 1e-6, "{a} against {b}");
            }
        }
    }

    #[test]
    fn a_level_is_the_box_mean_of_its_block() {
        let img = Img {
            side: 2,
            channels: 1,
            data: vec![0.0, 1.0, 2.0, 5.0],
        };
        assert_eq!(halve(&img).data, vec![2.0]);
    }
}
