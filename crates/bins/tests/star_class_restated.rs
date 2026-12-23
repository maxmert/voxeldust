//! ★ THE STARS' CLASSES RESTATED IN THE GENERATOR (ruling B425): the climate's cloud law reads a star's effective temperature
//! from the charter's class bits by its own table (the generator names no other crate) — the bits where the charter puts them,
//! and each class's temperature its taxonomy band's middle (the open O band its floor).

use vd_physics::taxonomy::SpectralClass;
use vd_terrain::seasons::cloud_heights::{STAR_CLASS_MASK, STAR_CLASS_SHIFT, STAR_CLASS_TEFF_K};

#[test]
fn the_cloud_laws_star_classes_are_the_charters_and_the_taxonomys() {
    assert_eq!(STAR_CLASS_SHIFT, vd_core::look::CHARTER_STAR_CLASS_SHIFT);
    assert_eq!(STAR_CLASS_MASK, vd_core::look::CHARTER_STAR_CLASS_MASK);
    for class in SpectralClass::ALL {
        let def = class.def();
        let code = usize::from(def.tag);
        let want = if def.teff_hi_k.is_finite() { 0.5 * (def.teff_lo_k + def.teff_hi_k) } else { def.teff_lo_k };
        assert_eq!(STAR_CLASS_TEFF_K[code], want, "{}", def.name);
    }
}
