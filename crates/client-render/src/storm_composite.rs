//! ★ THE STORM'S CLOUD BY ITS PUBLISHED COMPOSITE (ruling B147 item 3, WP3; the weather design WL15): the cloud a midlatitude
//! cyclone draws around its centre, from the satellite composite of Field & Wood 2007 ("Precipitation and cloud structure in
//! midlatitude cyclones", J. Climate 20, 233–254; corrigendum p. 5208) — about 1 500 ocean cyclones of 2003–04, MODIS-Terra
//! daytime cloud seen from above, on a 4 000 × 4 000 km box at 100 km, east to the right and POLEWARD up (the southern
//! hemisphere's storms mirrored), not rotated or rescaled; the authors' own composite files (their four basins' mean,
//! `all4`), read as data (a research agent's extraction, 2026-10-27).
//!
//! - **A named Earth calibration** (B38 item 4; the weather design §3.4): the composite is the SHAPE of a storm's cloud — a
//!   high comma 0.7–0.9 of its radius east of the centre, the cold sector's low cloud to the south-west — measured on Earth.
//!   The law owed: a storm's cloud from its own conveyor belts (the warm conveyor belt's ascent, the dry intrusion).
//! - **Scaled by the storm's own radius**: the composite's size index has its mode at 400–500 km, which its authors read as
//!   an eighth of the baroclinic wavelength (3 200–4 000 km, beside the Eady wave's 3 500 km); the list's radius is a quarter
//!   of the wavelength, so the composite's [`COMPOSITE_RADIUS_KM`] is 900 km (8 × 450 km / 4).
//! - **The storm's own part**: the composite holds the storm track's mean cloudiness too (52–58 % on its poleward edge,
//!   57–67 % on its equatorward edge), which the planet's climate already gives; its background is the line fit by latitude
//!   of its outermost ring ([`background`]) and the storm draws the ratio of its clear sky to that background's
//!   ([`clear_ratio`]), eased to one over the box's outer half radius ([`TAPER_KM`]) so the box leaves no edge.
//!
//! **Example.** At the centre the composite reads 80 % against a background of 62 %: a full-strength storm turns a clear sky
//! of 70 % into 70 % × 20/38 = 37 %.

/// The composite's grid: 41 × 41 cells of 100 km, from −2 000 to +2 000 km each way.
pub(crate) const COMPOSITE_CELLS: usize = 41;
/// The composite's cell, km.
pub(crate) const COMPOSITE_CELL_KM: f64 = 100.0;
/// ★ THE COMPOSITE'S STORM RADIUS, km — a quarter of the wavelength its authors read off its size index (8 × 450 km / 4).
pub(crate) const COMPOSITE_RADIUS_KM: f64 = 900.0;
/// The ring the background is fitted on, km from the centre: the composite's outermost cells.
pub(crate) const RING_KM: (f64, f64) = (1_800.0, 2_000.0);
/// ★ THE TAPER, km from the centre: the storm's ratio eases to one over the composite's outer HALF RADIUS (its comma still
/// reads 9 points over the background at the box's east edge, so a narrower ease would draw the box's edge).
pub(crate) const TAPER_KM: (f64, f64) = (2_000.0 - COMPOSITE_RADIUS_KM / 2.0, 2_000.0);

/// ★ THE COMPOSITE: Field & Wood 2007's four-basin total cloud cover seen from above, in tenths of a percent, rows from
/// 2 000 km equatorward to 2 000 km poleward, each row from 2 000 km west to 2 000 km east.
#[rustfmt::skip]
pub(crate) const FW2007_TOTAL_TENTHS: [u16; COMPOSITE_CELLS * COMPOSITE_CELLS] = [
    580, 579, 579, 584, 586, 592, 590, 599, 606, 610, 607, 609, 608, 612, 621, 621, 613, 604, 608, 606, 625, 607, 612, 601, 598, 597, 593, 595, 587, 580, 570, 571, 573, 576, 582, 585, 593, 580, 574, 574, 571,
    576, 585, 589, 596, 597, 597, 597, 601, 600, 603, 616, 618, 621, 617, 615, 623, 619, 608, 617, 620, 631, 611, 625, 615, 613, 605, 608, 607, 595, 588, 581, 578, 577, 586, 591, 589, 591, 589, 575, 576, 583,
    599, 600, 608, 608, 613, 618, 624, 628, 622, 625, 623, 630, 632, 630, 631, 625, 630, 624, 621, 626, 650, 639, 639, 629, 630, 622, 622, 619, 611, 603, 604, 602, 600, 593, 603, 603, 599, 593, 595, 589, 586,
    629, 629, 630, 631, 636, 635, 629, 640, 639, 642, 638, 648, 644, 646, 658, 647, 643, 634, 635, 640, 667, 653, 647, 648, 653, 649, 646, 644, 639, 622, 619, 615, 614, 613, 613, 616, 609, 600, 606, 599, 594,
    648, 649, 650, 646, 644, 642, 648, 648, 646, 654, 652, 666, 663, 654, 658, 653, 659, 649, 652, 652, 671, 656, 659, 666, 670, 672, 657, 654, 648, 645, 634, 637, 633, 634, 631, 626, 620, 622, 613, 618, 612,
    654, 655, 659, 656, 650, 650, 654, 647, 656, 665, 671, 680, 666, 662, 660, 655, 667, 659, 654, 649, 672, 658, 667, 675, 679, 691, 678, 666, 663, 657, 660, 658, 650, 650, 653, 641, 638, 636, 630, 623, 622,
    654, 646, 654, 653, 651, 648, 651, 655, 668, 671, 676, 681, 679, 669, 675, 671, 669, 661, 655, 651, 679, 667, 673, 678, 675, 689, 691, 682, 687, 673, 675, 676, 669, 657, 667, 658, 648, 649, 642, 635, 637,
    662, 661, 655, 655, 655, 652, 668, 668, 676, 677, 687, 681, 682, 678, 680, 685, 682, 675, 671, 662, 684, 664, 677, 687, 695, 695, 692, 694, 699, 693, 690, 691, 685, 678, 674, 675, 664, 666, 658, 648, 647,
    671, 658, 655, 661, 657, 662, 670, 666, 675, 684, 682, 685, 683, 684, 684, 679, 685, 678, 681, 671, 696, 682, 688, 700, 708, 706, 707, 705, 713, 709, 705, 707, 701, 701, 687, 686, 678, 669, 665, 664, 657,
    666, 659, 663, 661, 665, 673, 674, 673, 682, 688, 687, 680, 683, 690, 687, 686, 683, 682, 680, 678, 709, 699, 699, 705, 708, 718, 727, 725, 728, 728, 718, 718, 714, 706, 709, 697, 690, 685, 679, 670, 668,
    660, 662, 665, 667, 670, 667, 680, 681, 683, 676, 689, 692, 690, 685, 686, 692, 688, 694, 690, 691, 722, 700, 703, 726, 721, 727, 735, 743, 744, 740, 724, 724, 733, 725, 722, 707, 700, 703, 690, 681, 675,
    671, 666, 664, 678, 679, 672, 672, 672, 679, 677, 688, 689, 688, 686, 693, 694, 693, 691, 691, 696, 729, 721, 721, 734, 729, 731, 740, 763, 757, 755, 744, 738, 735, 732, 730, 723, 716, 710, 694, 685, 683,
    672, 672, 673, 685, 677, 671, 671, 675, 680, 681, 687, 687, 689, 690, 694, 693, 693, 696, 698, 709, 746, 739, 741, 741, 742, 741, 757, 767, 772, 765, 758, 757, 755, 746, 743, 734, 726, 721, 705, 695, 683,
    672, 667, 671, 671, 681, 681, 680, 673, 670, 678, 677, 677, 681, 684, 693, 691, 696, 705, 707, 723, 759, 748, 758, 759, 758, 758, 766, 777, 783, 777, 770, 773, 770, 760, 754, 743, 738, 726, 712, 706, 685,
    677, 668, 671, 676, 679, 682, 676, 675, 665, 674, 675, 675, 678, 681, 690, 701, 711, 715, 727, 745, 771, 767, 773, 769, 773, 773, 772, 787, 791, 789, 787, 789, 783, 772, 763, 750, 744, 737, 715, 706, 688,
    669, 665, 660, 664, 670, 674, 671, 668, 664, 671, 675, 673, 672, 688, 698, 715, 732, 739, 750, 765, 788, 773, 773, 775, 774, 783, 781, 795, 795, 799, 795, 799, 792, 780, 772, 754, 747, 743, 721, 705, 690,
    662, 658, 647, 647, 657, 659, 663, 660, 672, 673, 674, 675, 672, 690, 707, 725, 745, 756, 775, 782, 801, 779, 773, 773, 776, 782, 787, 791, 797, 805, 808, 803, 796, 783, 775, 758, 747, 737, 721, 701, 686,
    651, 648, 647, 643, 643, 649, 660, 656, 663, 674, 676, 672, 680, 690, 714, 731, 746, 768, 780, 785, 806, 776, 771, 769, 771, 772, 775, 783, 799, 808, 803, 804, 794, 779, 779, 767, 749, 738, 724, 700, 683,
    652, 637, 634, 634, 639, 646, 654, 658, 668, 675, 673, 671, 675, 694, 713, 730, 747, 766, 779, 775, 797, 768, 764, 759, 766, 759, 770, 773, 788, 800, 798, 795, 786, 777, 770, 760, 754, 739, 716, 693, 680,
    641, 633, 625, 627, 640, 637, 645, 651, 653, 667, 672, 671, 677, 688, 703, 723, 745, 754, 759, 756, 789, 758, 749, 745, 754, 750, 754, 756, 773, 794, 788, 792, 781, 779, 773, 763, 751, 728, 714, 692, 676,
    669, 660, 648, 651, 659, 660, 670, 672, 672, 677, 690, 697, 693, 700, 724, 740, 765, 781, 784, 782, 801, 780, 772, 767, 776, 775, 778, 786, 801, 816, 817, 824, 815, 810, 806, 800, 781, 760, 742, 721, 708,
    641, 638, 627, 622, 637, 642, 643, 648, 640, 650, 664, 668, 666, 671, 694, 705, 725, 740, 746, 736, 770, 737, 728, 724, 732, 736, 731, 743, 767, 772, 775, 791, 787, 778, 772, 767, 751, 727, 704, 694, 674,
    627, 627, 619, 623, 631, 642, 647, 636, 635, 646, 651, 660, 661, 661, 678, 699, 714, 731, 724, 723, 752, 720, 711, 709, 726, 731, 731, 740, 759, 761, 774, 790, 784, 776, 764, 749, 737, 715, 692, 680, 664,
    616, 611, 610, 615, 618, 631, 640, 635, 625, 638, 645, 648, 650, 648, 663, 685, 699, 710, 711, 707, 736, 703, 711, 716, 719, 726, 731, 735, 747, 758, 770, 770, 766, 757, 738, 735, 723, 707, 683, 668, 658,
    607, 607, 602, 611, 614, 617, 629, 625, 631, 628, 631, 638, 640, 639, 650, 673, 675, 682, 690, 693, 722, 691, 700, 711, 717, 716, 720, 725, 739, 749, 755, 757, 752, 738, 720, 712, 697, 684, 671, 654, 651,
    602, 598, 600, 603, 608, 608, 613, 621, 623, 620, 624, 620, 615, 625, 632, 645, 655, 661, 673, 677, 703, 680, 697, 700, 705, 707, 713, 721, 732, 734, 740, 741, 732, 723, 710, 690, 675, 661, 652, 635, 636,
    594, 591, 594, 601, 600, 599, 600, 606, 613, 610, 610, 605, 601, 617, 621, 630, 639, 645, 652, 665, 694, 683, 697, 689, 696, 702, 709, 723, 723, 715, 722, 727, 716, 704, 690, 668, 657, 646, 635, 621, 613,
    587, 588, 582, 585, 590, 591, 583, 590, 596, 599, 600, 590, 591, 605, 604, 615, 632, 634, 640, 646, 690, 677, 682, 688, 689, 694, 705, 716, 704, 692, 699, 703, 695, 677, 661, 652, 645, 626, 623, 607, 600,
    589, 579, 578, 575, 579, 586, 586, 590, 584, 588, 593, 593, 593, 596, 596, 604, 617, 618, 622, 640, 684, 670, 667, 674, 682, 683, 689, 703, 697, 685, 688, 684, 664, 644, 638, 634, 624, 612, 595, 590, 595,
    584, 581, 568, 575, 579, 583, 583, 579, 589, 582, 588, 585, 591, 594, 588, 597, 600, 606, 626, 637, 678, 657, 652, 661, 669, 670, 680, 687, 686, 674, 663, 661, 645, 628, 616, 617, 609, 593, 582, 578, 582,
    574, 570, 568, 575, 573, 580, 587, 587, 591, 586, 591, 580, 582, 595, 594, 601, 600, 600, 611, 631, 661, 646, 646, 658, 659, 665, 667, 666, 674, 656, 639, 644, 628, 618, 619, 607, 599, 589, 577, 563, 565,
    561, 558, 562, 575, 585, 584, 587, 590, 587, 581, 581, 583, 579, 580, 583, 585, 583, 601, 603, 614, 639, 632, 630, 640, 650, 648, 650, 643, 646, 643, 620, 610, 610, 594, 591, 590, 585, 573, 564, 566, 557,
    567, 564, 563, 566, 574, 591, 589, 592, 591, 592, 587, 576, 565, 571, 578, 572, 576, 595, 602, 599, 635, 621, 629, 627, 637, 638, 634, 633, 633, 625, 609, 594, 594, 583, 589, 584, 568, 563, 557, 560, 547,
    565, 571, 556, 565, 578, 592, 592, 586, 584, 585, 588, 573, 566, 560, 576, 568, 570, 584, 591, 594, 625, 614, 623, 624, 628, 629, 630, 625, 621, 611, 597, 590, 584, 574, 576, 572, 570, 557, 558, 557, 547,
    562, 568, 566, 568, 579, 581, 580, 570, 569, 569, 582, 576, 563, 557, 565, 563, 568, 572, 591, 588, 619, 596, 607, 613, 612, 616, 610, 607, 598, 591, 584, 582, 572, 569, 563, 563, 555, 557, 554, 548, 547,
    563, 565, 568, 575, 571, 576, 573, 571, 562, 567, 569, 566, 559, 549, 559, 561, 564, 565, 568, 569, 598, 579, 588, 593, 593, 590, 590, 587, 579, 576, 570, 570, 559, 552, 545, 546, 538, 544, 544, 540, 540,
    564, 553, 565, 579, 566, 569, 575, 569, 564, 566, 558, 556, 551, 547, 553, 549, 557, 553, 550, 551, 575, 558, 561, 566, 569, 574, 571, 568, 567, 560, 551, 550, 550, 534, 534, 537, 541, 535, 524, 532, 528,
    559, 562, 562, 577, 571, 572, 573, 578, 568, 565, 559, 551, 542, 541, 545, 547, 544, 550, 541, 541, 565, 540, 550, 554, 558, 564, 559, 567, 563, 551, 540, 533, 539, 535, 534, 529, 528, 524, 515, 517, 519,
    549, 566, 559, 564, 571, 572, 567, 565, 558, 566, 563, 560, 545, 541, 536, 542, 544, 540, 540, 520, 552, 532, 537, 540, 550, 546, 537, 549, 553, 542, 537, 527, 526, 526, 529, 517, 518, 520, 507, 521, 513,
    549, 558, 562, 562, 566, 570, 568, 561, 562, 553, 559, 559, 551, 545, 532, 540, 535, 525, 520, 519, 551, 520, 528, 535, 530, 535, 524, 530, 546, 542, 531, 530, 523, 510, 511, 514, 511, 510, 513, 511, 519,
    554, 549, 568, 562, 564, 564, 572, 558, 560, 567, 561, 553, 549, 550, 541, 544, 540, 526, 520, 517, 552, 516, 523, 529, 523, 527, 518, 520, 541, 532, 522, 524, 524, 510, 514, 512, 507, 513, 519, 512, 516,
];

/// The composite's cover at cell (`i` east, `j` poleward), nought to one.
fn cover(i: usize, j: usize) -> f64 {
    f64::from(FW2007_TOTAL_TENTHS[j * COMPOSITE_CELLS + i]) / 1_000.0
}

/// The cell's offset from the centre, km.
fn offset(k: usize) -> f64 {
    (k as f64 - (COMPOSITE_CELLS / 2) as f64) * COMPOSITE_CELL_KM
}

/// ★ THE BACKGROUND: the least-squares line `a + b·y` (y poleward, km) through the composite's outermost ring — the storm
/// track's mean cloudiness, which the planet's climate gives; returns `(a, b)`.
#[must_use]
pub(crate) fn background() -> (f64, f64) {
    let (mut n, mut sy, mut sc, mut syy, mut syc) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for j in 0..COMPOSITE_CELLS {
        for i in 0..COMPOSITE_CELLS {
            let (x, y) = (offset(i), offset(j));
            let r = x.hypot(y);
            if (RING_KM.0..=RING_KM.1).contains(&r) {
                let c = cover(i, j);
                n += 1.0;
                sy += y;
                sc += c;
                syy += y * y;
                syc += y * c;
            }
        }
    }
    let b = (n * syc - sy * sc) / (n * syy - sy * sy);
    ((sc - b * sy) / n, b)
}

/// ★ THE STORM'S CLEAR-SKY RATIO at each cell: the composite's clear sky over its background's, `(1 − F)/(1 − B(y))`, eased
/// to one across the outermost ring (a smoothstep from its inner edge to the box's inscribed circle) and one beyond it — so a
/// full-strength storm multiplies the planet's own clear sky by it, and its box leaves no edge. Rows as the composite's.
#[must_use]
pub(crate) fn clear_ratio() -> Vec<f32> {
    let (a, b) = background();
    let mut out = Vec::with_capacity(COMPOSITE_CELLS * COMPOSITE_CELLS);
    for j in 0..COMPOSITE_CELLS {
        for i in 0..COMPOSITE_CELLS {
            let (x, y) = (offset(i), offset(j));
            let r = x.hypot(y);
            let t = ((TAPER_KM.1 - r) / (TAPER_KM.1 - TAPER_KM.0)).clamp(0.0, 1.0);
            let ease = t * t * (3.0 - 2.0 * t);
            let ratio = (1.0 - cover(i, j)) / (1.0 - (a + b * y));
            out.push((1.0 + (ratio - 1.0) * ease) as f32);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_composite_reads_its_published_shape_and_its_ratio_leaves_no_edge() {
        // The authors' readings: about 80 % at the centre, the storm-track background lower and cloudier equatorward.
        let centre = cover(COMPOSITE_CELLS / 2, COMPOSITE_CELLS / 2);
        assert!((0.75..0.85).contains(&centre), "{centre}");
        let (a, b) = background();
        assert!((0.55..0.68).contains(&a), "{a}");
        assert!(b < 0.0, "cloudier equatorward: {b}");
        let ratio = clear_ratio();
        assert_eq!(ratio.len(), COMPOSITE_CELLS * COMPOSITE_CELLS);
        // Cloudier than the background at the centre and east of it; one at the box's corners and edge midpoints.
        let at = |i: usize, j: usize| ratio[j * COMPOSITE_CELLS + i];
        assert!(at(20, 20) < 0.7, "{}", at(20, 20));
        assert!(at(28, 20) < at(12, 20) + 0.2);
        for (i, j) in [(0, 0), (40, 40), (0, 20), (20, 40), (40, 20), (20, 0)] {
            assert!((at(i, j) - 1.0).abs() < 1.0e-6, "({i}, {j}) {}", at(i, j));
        }
        assert!(ratio.iter().all(|r| *r > 0.0 && r.is_finite()));
    }
}
