//! ★ THE OUTCROP RULE (the world move's S2; rulings B229 item 1, B232, B259; the design
//! `docs/investigation/2026-11-11/world_move_outcrop_design.md` §4.1): the rock at any point and height of a body, read from
//! the rock record of the SIXTEEN NODES the rows' Catmull–Rom read takes there — the drawn ground's own stencil — so a
//! contact is as smooth as the ground and no node square, bilinear crease or province edge shows (B233).
//!
//! 1. **Isochrons.** For each age in the union of the sixteen columns (a formation's last pass), node `i`'s isochron is the
//!    top of its youngest formation laid at or before it, or its base where none was, where younger rock buries it; else
//!    the neighbours' extrapolation or the signed pinch-out ([`isochron_m`]), so a formation absent at a node PINCHES OUT
//!    between nodes. ★ AMENDED (2026-11-18, the generator-30 world's outcrop maps): the contact is the drawn ground
//!    `Z = Σ wᵢ zᵢ` (the rows' Catmull–Rom) plus its DEPARTURE read by the cubic B-spline, `H(t) = Z + Σ bᵢ (hᵢ(t) − zᵢ)`, and
//!    the same for the base `H_B` — the Catmull–Rom's negative lobes rang the departures across a contact's edge, and
//!    a positive kernel cannot (the outcrop changes only where the nodes' own signs do). A buried contact then follows the
//!    ground's shape between nodes by the two kernels' difference (tens of metres under rugged 8 km ground).
//! 2. **The fold's lift** on folded rock alone (the fold doc, `docs/investigation/2026-11-10/folded_belt_structure_sources.md`):
//!    `F = A · tri(φ) · e`, the chevron of limb dip `θ` (`cos θ = 1 − e_fold`, locked at 60°, Ramsay 1974) and of Biot's
//!    gravity wavelength `λ = 2π√(σH/(2ρg))` over the folded cover's thickness `H`; `A = (λ/4) tan θ`; `φ = d_b/λ` plus a
//!    phase, so the axes run along the plate boundary's strike; `e` the periclines' envelope along strike. The fold's
//!    shortening is the crust's Airy thickening under the belt's tectonic rise less the layer-parallel shortening. The base
//!    is a détachement and never folds.
//! 3. **Superposition.** The point stands in the YOUNGEST formation whose interval `(H(t_prev), H(t)]` holds it — where two
//!    contacts cross the younger wins, the geological reading. At or under `H_B` it is BASEMENT: basalt where the B-spline's
//!    oceanic indicator (the rift's and the new floor's province) is at least a half, granite under it (B232 Q7). Over the
//!    column's top it reads the top formation. A layer's system and fold bit are the B-spline's weight of ROCK per system
//!    over the nodes that hold the age ([`layer_words`]), never one dominant node (whose choice switched along the lines
//!    between nodes).
//!
//! Integers carry the heights (the rows' own words); the fold's law runs on [`Gf`] under the float fence — the same answer on
//! the shard and every client (SL10).
//!
//! **Example.** A valley crossing a sandstone over a shale that dip east: on the plateau the contact stands where the ground
//! meets it; in the valley, lower, the contact the ground meets lies farther east — the outcrop's V points down the dip.

use super::{BOUNDARY_STEP_M, NO_BOUNDARY, NodeColumn};
use crate::accommodation::column::{PACKAGE_FOLDED, SETTING_MASK};
use crate::artifact::{node_and_fraction, node_at};
use crate::body::BodyDefinition;
use crate::gf::Gf;
use crate::land::{
    CONTINENTAL_CRUST_DENSITY_KGM3, EARTH_CONTINENTAL_CRUST_M, EARTH_RELIEF_CAP_M,
    MANTLE_DENSITY_KGM3,
};
use crate::macro_lattice::{MacroLattice, STENCIL};
use crate::strata::Province;
use crate::units::{LENGTH_BITS, STEPS_PER_M};
use vd_recipe::Gi;
use vd_recipe::macro_field::catmull_rom_16;
use vd_recipe::noise::NOISE_BITS;
use vd_seed::bend::Face;

/// ★ THE FOLDS' STRESS, pascals — a NAMED EARTH CALIBRATION (the Zagros' 40 MPa, ruling B223 Q3): Biot's gravity wavelength's
/// stress.
pub const FOLD_STRESS_PA: f64 = 40.0e6;
/// The folded cover's density, kg/m³ — NAMED (the design §4.1 step 3).
pub const FOLD_DENSITY_KGM3: f64 = 2_500.0;
/// ★ THE LAYER-PARALLEL SHORTENING before the folds take any, a share — a NAMED EARTH CALIBRATION (the Valley and Ridge's 20 %,
/// Sak et al. 2012): `(1 − e) = (1 − e_LPS)(1 − e_fold)`.
pub const LAYER_PARALLEL_SHORTENING: f64 = 0.20;
/// ★ THE CHEVRON'S LOCK: the limb's cosine at 60° (Ramsay 1974) — past it the stack shortens by pure shear, the folds no
/// tighter. A law of the process, not a cap.
pub const LOCK_COS: f64 = 0.5;
/// ★ THE PERICLINES' ASPECT, axial length over half the wavelength — a NAMED EARTH CALIBRATION, MARKED (the buckle folds'
/// 5–10, Sattarzadeh et al. 2000; the Valley and Ridge's 10–16, Sak et al. 2012: the meeting of the two).
pub const PERICLINE_ASPECT: f64 = 10.0;
/// π, as a named number (the wavelength's `2π`).
const PI: f64 = std::f64::consts::PI;
/// The seed salts of the folds' envelope and phase fields.
const ENVELOPE_SALT: u64 = 0x6f75_7463_726f_7065;
const PHASE_SALT: u64 = 0x6f75_7463_726f_7068;

/// ★ THE BODY'S WORDS the outcrop rule reads (both hosts derive them from the body).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OutcropLaws {
    pub seed: u64,
    pub gravity_mm_s2: u32,
    pub radius_m: Gf,
    /// The continental crust's thickness before the belts thickened it, metres: Earth's 35 km in the body's relief cap's
    /// share of Earth's (the land law's own scaling, `land::isostatic_height_m`; the plate's named scatter not carried —
    /// the record holds no plate).
    pub crust_m: Gf,
}

impl OutcropLaws {
    /// The body's words.
    #[must_use]
    pub fn of(body: &BodyDefinition) -> OutcropLaws {
        OutcropLaws {
            seed: body.seed,
            gravity_mm_s2: body.facts().gravity_mm_s2,
            radius_m: Gf::from_f64(body.radius_m()),
            crust_m: Gf::from_f64(EARTH_CONTINENTAL_CRUST_M)
                * Gf::from_f64(crate::land::relief_cap_m(body))
                / Gf::from_f64(EARTH_RELIEF_CAP_M),
        }
    }
}

/// ★ WHAT A READER HOLDS: a node's row height (whole metres), its province code and its column; `None` where it holds none.
pub trait ColumnField {
    fn node(&self, node: u32) -> Option<(i16, u8, &NodeColumn)>;
}

/// ★ ONE LAYER at a point: its interval `(lower, upper]` in the rows' height words and its formation's words (the system and
/// fold bit with the most rock under the B-spline's weights; the shares and the first pass that system's means).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layer {
    pub lower: Gi,
    pub upper: Gi,
    pub age: u16,
    pub first: u16,
    pub setting: u8,
    pub share: u8,
    pub evap: u8,
}

/// ★ THE ROCK AT A POINT AND HEIGHT.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointRock {
    /// The basement under the cover: basalt (the oceanic crust's) or granite.
    Basement { basalt: bool },
    /// A formation of the cover.
    Formation(Layer),
}

/// ★ THE CONTACTS AT A POINT: computed once per point (its `x, y` do not change), then read at any height.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Contacts {
    /// The cover's base (the détachement), in the rows' height words.
    pub base: Gi,
    pub basalt: bool,
    /// The layers, YOUNGEST FIRST.
    pub layers: Vec<Layer>,
}

impl Contacts {
    /// ★ THE ROCK AT HEIGHT `h` (the rows' height words): basement at or under the base; else the youngest layer whose
    /// interval holds it, a height over the top read at the top; basement where no interval holds it.
    #[must_use]
    pub fn rock(&self, h: Gi) -> PointRock {
        let basement = PointRock::Basement {
            basalt: self.basalt,
        };
        if h <= self.base {
            return basement;
        }
        let h = match self.layers.first() {
            Some(top) if h > top.upper => top.upper,
            _ => h,
        };
        self.layers
            .iter()
            .find(|l| (l.lower < h) & (h <= l.upper))
            .map_or(basement, |l| PointRock::Formation(*l))
    }
}

impl Contacts {
    /// ★ THE SUPERPOSITION LAID OUT ONCE: the stretches over the cover's base ascending, each its top (the rows' height
    /// words) and the formation that holds it (`None` a gap: the basement), read as [`Contacts::rock`] reads a height — the
    /// youngest formation whose interval holds it; the last stretch's top the youngest formation's top (a height over it
    /// reads it). Empty where no formation lies over the base.
    #[must_use]
    pub fn stretches(&self) -> Vec<(Gi, Option<&Layer>)> {
        let Some(youngest) = self.layers.first() else {
            return Vec::new();
        };
        let mut cuts: Vec<Gi> = self
            .layers
            .iter()
            .flat_map(|l| [l.lower, l.upper])
            .filter(|&w| (w > self.base) & (w <= youngest.upper))
            .collect();
        cuts.push(youngest.upper);
        cuts.sort_unstable();
        cuts.dedup();
        // Each cut's FIRST layer in the list (youngest first) that holds it, `lower < w ≤ upper`: the layers taken in order,
        // each claiming the cuts in its interval no earlier layer claimed — `next` jumps over the claimed ones (path halving),
        // so the answer is the scan's own in about the layers' and the cuts' count, not their product (a deep basin's point
        // holds hundreds of layers; the scan was the fine solves' second cost).
        let n = cuts.len();
        let mut holder: Vec<Option<&Layer>> = vec![None; n];
        let mut next: Vec<usize> = (0..=n).collect();
        let find = |next: &mut Vec<usize>, mut i: usize| {
            while next[i] != i {
                next[i] = next[next[i]];
                i = next[i];
            }
            i
        };
        for layer in &self.layers {
            if layer.upper <= layer.lower {
                continue;
            }
            let start = cuts.partition_point(|&c| c <= layer.lower);
            let end = cuts.partition_point(|&c| c <= layer.upper);
            let mut i = find(&mut next, start);
            while i < end {
                holder[i] = Some(layer);
                next[i] = i + 1;
                i = find(&mut next, i + 1);
            }
        }
        cuts.into_iter().zip(holder).collect()
    }
}

/// ★ A FORMATION'S ROCKS AS THE DRAWING SHOWS THEM (S4): its coarse member, its fine member and the coarse member's share
/// (`0..=255`) — the clastic systems' sandstone over shale by the sand share, a closed basin's salt over its mud by the
/// evaporite share; crater ejecta as regolith, scree and till as gravel (MARKED: no member rock is named for breccia, scree or
/// till; the texture library holds those kinds).
#[must_use]
pub fn drawn_rocks(layer: &Layer) -> (crate::substance::Material, crate::substance::Material, u8) {
    use crate::accommodation::column::{SETTING_EJECTA, SETTING_TALUS, SETTING_TILL};
    use crate::substance::Material;
    match layer.setting & SETTING_MASK {
        SETTING_EJECTA => (Material::Regolith, Material::Regolith, 255),
        SETTING_TALUS | SETTING_TILL => (Material::Gravel, Material::Gravel, 255),
        _ if layer.evap > layer.share => (Material::Salt, Material::Shale, layer.evap),
        _ => (Material::Sandstone, Material::Shale, layer.share),
    }
}

/// The basement's rock as the drawing shows it: basalt or granite (B232 Q7).
#[must_use]
pub fn drawn_basement(basalt: bool) -> crate::substance::Material {
    if basalt {
        crate::substance::Material::Basalt
    } else {
        crate::substance::Material::Granite
    }
}

/// ★ A DRAWN TEXEL'S BANDS (S4, `docs/investigation/2026-11-18/s4_drawing_build.md` §2): the four contacts nearest its
/// ground, ascending, in the rows' height words — two under it and two over it where the column holds them, a sentinel
/// ([`BANDS_NONE_UNDER`], [`BANDS_NONE_OVER`]) past its last — and the five rocks between and beyond them (each its coarse
/// member, its fine member and the coarse share): the shader shows the band whose contacts bracket the pixel's own height.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bands {
    pub contacts: [Gi; 4],
    pub rocks: [(crate::substance::Material, crate::substance::Material, u8); 5],
    /// ★ Each band's AGE (the last pass of its topmost formation; nought for the basement): the units' key (S4c).
    pub ages: [u16; 5],
}

/// The sentinel contact under every height and over every height.
pub const BANDS_NONE_UNDER: Gi = Gi::new(i64::MIN / 4);
pub const BANDS_NONE_OVER: Gi = Gi::new(i64::MAX / 4);

impl Contacts {
    /// ★ THE BANDS round the ground height `ground` (the rows' height words; the drawn ground at the texel).
    #[must_use]
    pub fn bands(&self, ground: Gi) -> Bands {
        let basement = {
            let b = drawn_basement(self.basalt);
            (b, b, 255u8)
        };
        // The column's stretches from the bottom: the basement up to the base, then each stretch; a contact is each
        // stretch's bottom (the base, then each stretch's top) and the LAST stretch's top as well — the top formation's own
        // isochron, at the ground where it was laid and in the air over it where the ground was cut (S4c: the band holding the
        // ground is bracketed, so its units have a time coordinate; the band past it draws the same top rock, the rocks and
        // ages clamped to their last).
        let stretches = self.stretches();
        let mut contacts: Vec<Gi> = Vec::with_capacity(stretches.len() + 1);
        let mut rocks: Vec<(crate::substance::Material, crate::substance::Material, u8)> =
            Vec::with_capacity(stretches.len() + 1);
        let mut ages: Vec<u16> = Vec::with_capacity(stretches.len() + 1);
        rocks.push(basement);
        ages.push(0);
        if !stretches.is_empty() {
            contacts.push(self.base);
            for (top, layer) in &stretches {
                let rock = layer.map_or(basement, drawn_rocks);
                let age = layer.map_or(0, |l| l.age);
                // One rock over the next stretch's bottom: one band (its age the topmost formation's).
                if rocks.last() != Some(&rock) {
                    rocks.push(rock);
                    ages.push(age);
                } else {
                    contacts.pop();
                    if let Some(last) = ages.last_mut() {
                        *last = age;
                    }
                }
                contacts.push(*top);
            }
        }
        // The band holding the ground: the count of contacts under it (a height on a contact reads the band under it, as
        // `Contacts::rock` reads an interval's top as inside it).
        let at = contacts.partition_point(|&c| c < ground);
        let pick = |k: isize| -> Gi {
            if k < 0 {
                BANDS_NONE_UNDER
            } else {
                contacts.get(k as usize).copied().unwrap_or(BANDS_NONE_OVER)
            }
        };
        let rock = |k: isize| rocks[k.clamp(0, rocks.len() as isize - 1) as usize];
        let age = |k: isize| ages[k.clamp(0, ages.len() as isize - 1) as usize];
        let at = at as isize;
        Bands {
            contacts: [pick(at - 2), pick(at - 1), pick(at), pick(at + 1)],
            rocks: [
                rock(at - 2),
                rock(at - 1),
                rock(at),
                rock(at + 1),
                rock(at + 2),
            ],
            ages: [age(at - 2), age(at - 1), age(at), age(at + 1), age(at + 2)],
        }
    }
}

/// Whole metres as the rows' height words (`artifact::sample_z`'s own form).
fn words_of_m(m: i64) -> Gi {
    Gi::new(m * STEPS_PER_M) << LENGTH_BITS
}

/// Metres (a [`Gf`]) as the rows' height words, toward minus infinity.
fn words_of_gf(m: Gf) -> Gi {
    Gi::new((m * Gf::from_i64(STEPS_PER_M << LENGTH_BITS)).to_i64_floor())
}

/// A height word as metres.
fn gf_of_words(w: Gi) -> Gf {
    Gf::from_i64(w.raw()) / Gf::from_i64(STEPS_PER_M << LENGTH_BITS)
}

/// A weight at [`NOISE_BITS`] as a [`Gf`].
fn gf_of_weight(w: Gi) -> Gf {
    Gf::from_i64(w.raw()) / Gf::from_i64(1i64 << NOISE_BITS)
}

/// The chevron: −1 at the troughs, +1 at the crests, straight between.
fn tri(phi: Gf) -> Gf {
    let fr = phi - phi.floor();
    Gf::ONE - Gf::from_i64(4) * (fr - Gf::HALF).abs()
}

/// ★ THE FOLD'S LIFT at a point (metres; nought off a belt): from the folded cover's thickness `h_m`, the belt's tectonic
/// rise `u_m`, the boundary distance `d_m` and the point's direction `dir`.
fn fold_lift(laws: &OutcropLaws, h_m: Gf, u_m: Gf, d_m: Gf, dir: [Gf; 3]) -> Gf {
    if (h_m <= Gf::ZERO) | (u_m <= Gf::ZERO) {
        return Gf::ZERO;
    }
    let g = Gf::from_i64(i64::from(laws.gravity_mm_s2.max(1))) / Gf::from_i64(1_000);
    // Biot's gravity wavelength over the folded cover's thickness.
    let lambda = Gf::TWO
        * Gf::from_f64(PI)
        * (Gf::from_f64(FOLD_STRESS_PA) * h_m / (Gf::TWO * Gf::from_f64(FOLD_DENSITY_KGM3) * g))
            .sqrt();
    // The crust's Airy thickening under the tectonic rise; its shortening; the folds' share after the layer-parallel one.
    let rm = Gf::from_f64(MANTLE_DENSITY_KGM3);
    let thickening = u_m * rm / (rm - Gf::from_f64(CONTINENTAL_CRUST_DENSITY_KGM3));
    let e = thickening / (laws.crust_m + thickening);
    let e_fold = Gf::ONE - (Gf::ONE - e) / (Gf::ONE - Gf::from_f64(LAYER_PARALLEL_SHORTENING));
    if e_fold <= Gf::ZERO {
        return Gf::ZERO;
    }
    let c = (Gf::ONE - e_fold).greater(Gf::from_f64(LOCK_COS));
    let tan = (Gf::ONE - c * c).sqrt() / c;
    let amplitude = lambda / Gf::from_i64(4) * tan;
    // The periclines' envelope and the trains' phase: seamless fields in the body's own frame (chart-free, B176 Q13) at
    // the axial length.
    let axial = Gf::from_f64(PERICLINE_ASPECT) * lambda / Gf::TWO;
    let cells = laws.radius_m / axial;
    let at = dir.map(|c| c * cells);
    let envelope =
        Gf::HALF + Gf::HALF * crate::accommodation::gradient_noise(laws.seed ^ ENVELOPE_SALT, at);
    let phase = crate::accommodation::gradient_noise(laws.seed ^ PHASE_SALT, at);
    amplitude * envelope.clamp(Gf::ZERO, Gf::ONE) * tri(d_m / lambda + phase)
}

/// ★ THE CUBIC B-SPLINE'S FOUR WEIGHTS at fraction `t` (at [`NOISE_BITS`]), SIX TIMES OVER: `(1 − t)³`, `3t³ − 6t² + 4`,
/// `−3t³ + 3t² + 3t + 1`, `t³` — positive everywhere and summing to six exactly (the second is six less the others). A
/// positive kernel never rings: a read of words that are all at or over nought is at or over nought, so a contact's sign
/// against the ground changes only where its nodes' signs do (the variation-diminishing property, de Boor 1978).
fn spline_weights6(t: Gi) -> [Gi; 4] {
    let one = Gi::new(1i64 << NOISE_BITS);
    let t2 = t.mul_shr(t, NOISE_BITS);
    let t3 = t2.mul_shr(t, NOISE_BITS);
    let u = one - t;
    let w0 = u.mul_shr(u, NOISE_BITS).mul_shr(u, NOISE_BITS);
    let w2 = t2 * Gi::new(3) + t * Gi::new(3) + one - t3 * Gi::new(3);
    let w3 = t3;
    let w1 = Gi::new(6i64 << NOISE_BITS) - w0 - w2 - w3;
    [w0, w1, w2, w3]
}

/// The quintic words' shift: the six-by-six products are 14 400 times over at [`NOISE_BITS`]; fourteen bits down keeps a
/// weight × a 10 km thickness × a 16-bit word inside a word.
const QUINTIC_SHIFT: u32 = 14;

/// ★ THE QUINTIC B-SPLINE'S SIX WEIGHTS at fraction `t` (at [`NOISE_BITS`]), 120 TIMES OVER (the uniform basis, nodes
/// `−2 ..= 3`): `(1 − t)⁵`, `26 − 50t + 20t² + 20t³ − 20t⁴ + 5t⁵`, `66 − 60t² + 30t⁴ − 10t⁵`,
/// `26 + 50t + 20t² − 20t³ − 20t⁴ + 10t⁵`, `1 + 5t + 10t² + 10t³ + 5t⁴ − 5t⁵`, `t⁵` — positive, the third 120 less the
/// others. The first is nought as the point reaches the next node and the last as it leaves one: a block node enters and
/// leaves the read at weight nought.
fn quintic_weights120(t: Gi) -> [Gi; 6] {
    let one = Gi::new(1i64 << NOISE_BITS);
    let k = |c: i64| Gi::new(c << NOISE_BITS);
    let m = |a: Gi, b: Gi| a.mul_shr(b, NOISE_BITS);
    let t2 = m(t, t);
    let t3 = m(t2, t);
    let t4 = m(t3, t);
    let t5 = m(t4, t);
    let u = one - t;
    let u2 = m(u, u);
    let w0 = m(m(u2, u2), u);
    let w1 = k(26) - t * Gi::new(50) + t2 * Gi::new(20) + t3 * Gi::new(20) - t4 * Gi::new(20)
        + t5 * Gi::new(5);
    let w3 = k(26) + t * Gi::new(50) + t2 * Gi::new(20) - t3 * Gi::new(20) - t4 * Gi::new(20)
        + t5 * Gi::new(10);
    let w4 = k(1) + t * Gi::new(5) + t2 * Gi::new(10) + t3 * Gi::new(10) + t4 * Gi::new(5)
        - t5 * Gi::new(5);
    let w5 = t5;
    let w2 = k(120) - w0 - w1 - w3 - w4 - w5;
    [w0, w1, w2, w3, w4, w5]
}

/// The B-spline's read of sixteen node words (the stencil's order) under the sixteen products `s` of
/// [`spline_weights6`]'s two axes (thirty-six times over): their sum over thirty-six.
fn spline_16(z: &[Gi; 16], s: &[Gi; 16]) -> Gi {
    let mut sum = Gi::ZERO;
    for (v, w) in z.iter().zip(s) {
        sum += v.mul_shr(*w, NOISE_BITS);
    }
    Gi::new(sum.raw().div_euclid(36))
}

/// ★ ONE HOLDER of an age's rock in a block: its block slot, its system and fold bit as one key (`SETTING_MASK` low, the fold
/// bit at bit three), its thickness (never under nought) and its words — read once per block, so a point's vote chases no
/// column.
#[derive(Clone, Copy, Debug)]
struct Holder {
    slot: usize,
    key: usize,
    thick: i64,
    share: i64,
    evap: i64,
    first: i64,
}

impl Holder {
    fn of(nodes: &[(u32, i16, u8, &NodeColumn); 36], (slot, f): (usize, usize)) -> Holder {
        let form = &nodes[slot].3.formations[f];
        Holder {
            slot,
            key: usize::from(form.setting & SETTING_MASK)
                | (usize::from(form.setting & PACKAGE_FOLDED != 0) << 3),
            thick: i64::from(form.thick_m.max(0)),
            share: i64::from(form.share),
            evap: i64::from(form.evap),
            first: i64::from(form.first),
        }
    }
}

/// The layer an age's holders give wherever they agree on everything a vote reads (one system, one share, one evaporite share,
/// one first pass): the winner is that system and every weighted mean is that value exactly, `(v·T + ⌊T/2⌋) / T = v`.
fn uniform_layer(holders: &[Holder]) -> Option<(usize, i64, i64, i64)> {
    let h0 = holders.first()?;
    holders
        .iter()
        .all(|h| (h.key, h.share, h.evap, h.first) == (h0.key, h0.share, h0.evap, h0.first))
        .then_some((h0.key, h0.share, h0.evap, h0.first))
}

/// ★ A LAYER'S WORDS at a point from the block's nodes that hold its own rock (`holders`: block slot and formation): its
/// system and fold bit by the WEIGHT OF ROCK each holds — the quintic B-spline's weight `s` times the formation's
/// thickness, summed per system — so a facies boundary inside one formation is a smooth curve of the record's own field,
/// never the line between two nodes' squares (B233); its shares and first pass the means over that system's holders by the
/// same weights. Where no holder carries rock (whole-metre thicknesses of nought, or holders at the kernel's zero) the
/// weights alone, then the holders' count, decide. `None` where no node holds the age (the ages come from the block, so
/// never).
fn layer_words(
    s: &[Gi; 36],
    holders: &[Holder],
    uniform: Option<(usize, i64, i64, i64)>,
    lower: Gi,
    upper: Gi,
    age: u16,
) -> Option<Layer> {
    let layer = |winner: usize, share: i64, evap: i64, first: i64| Layer {
        lower,
        upper,
        age,
        first: u16::try_from(first).unwrap_or(u16::MAX),
        setting: (winner as u8 & SETTING_MASK) | if winner & 8 != 0 { PACKAGE_FOLDED } else { 0 },
        share: u8::try_from(share).unwrap_or(u8::MAX),
        evap: u8::try_from(evap).unwrap_or(u8::MAX),
    };
    if let Some((key, share, evap, first)) = uniform {
        return Some(layer(key, share, evap, first));
    }
    // The tiers: the weight of rock where any holder has some, else the kernel's weight where any is positive, else one each.
    let rock = |h: &Holder| s[h.slot] * Gi::new(h.thick);
    let tier = if holders.iter().any(|h| rock(h) > Gi::ZERO) {
        0
    } else if holders.iter().any(|h| s[h.slot] > Gi::ZERO) {
        1
    } else if holders.is_empty() {
        return None;
    } else {
        2
    };
    let weight = |h: &Holder| match tier {
        0 => rock(h),
        1 => s[h.slot],
        _ => Gi::new(1),
    };
    let mut votes = [Gi::ZERO; 16];
    for h in holders {
        votes[h.key] += weight(h);
    }
    let winner = (0..16).fold(0, |best, k| if votes[k] > votes[best] { k } else { best });
    let (mut total, mut share, mut evap, mut first) = (Gi::ZERO, Gi::ZERO, Gi::ZERO, Gi::ZERO);
    for h in holders.iter().filter(|h| h.key == winner) {
        let w = weight(h);
        total += w;
        share += w * Gi::new(h.share);
        evap += w * Gi::new(h.evap);
        first += w * Gi::new(h.first);
    }
    let mean = |v: Gi| (v.raw() + total.raw() / 2) / total.raw();
    Some(layer(winner, mean(share), mean(evap), mean(first)))
}

/// ★ THE CONTACTS AT THE CELL `(i, j)` of `face` at `rung` (the address `artifact::sample_z` reads): `None` where the field
/// holds no column for one of the sixteen nodes. [`BlockContacts::of`] then [`BlockContacts::at`]: every cell whose stencil
/// starts at the same node reads the same block.
#[must_use]
pub fn contacts_at(
    lattice: &MacroLattice,
    field: &dyn ColumnField,
    laws: &OutcropLaws,
    face: Face,
    rung: u8,
    i: i32,
    j: i32,
) -> Option<Contacts> {
    let (ni, ta) = node_and_fraction(lattice, rung, i);
    let (nj, tb) = node_and_fraction(lattice, rung, j);
    BlockContacts::of(lattice, field, face, ni, nj)?.at(laws, ta, tb)
}

/// One age's words over the stencil's sixteen nodes: each node's isochron's departure from its row and whether the rock
/// under it there is folded, and the block's nodes that hold the age's own rock (block slot, formation).
#[derive(Clone, Debug)]
struct AgeWords {
    age: u16,
    departure: [Gi; 16],
    folded: [Gi; 16],
    holders: Vec<Holder>,
    /// The layer its holders give wherever they agree ([`uniform_layer`]).
    uniform: Option<(usize, i64, i64, i64)>,
    /// Its departures are the previous age's (its spline is the previous age's, read once).
    repeats: bool,
    /// No stencil node holds it folded (its fold weight is nought).
    unfolded: bool,
}

/// ★ ONE BLOCK OF THE OUTCROP RULE: everything [`contacts_at`] reads that does not depend on where in the node the cell
/// stands — the six-by-six block of columns from `(ni − 2, nj − 2)`, its sixteen-node stencil's rows, the base's and every
/// age's departures, the fold's inputs — computed once for all the cells whose stencil starts at `(ni, nj)` (a 16 m tile
/// reads one block for thousands of points); [`BlockContacts::at`] the weights' part, the same arithmetic in the same order.
/// The block's tie to the columns it was read from (its holders copy what a point's vote reads).
type PhantomColumns<'a> = std::marker::PhantomData<&'a NodeColumn>;

#[derive(Clone, Debug)]
pub struct BlockContacts<'a> {
    columns: PhantomColumns<'a>,
    rows: [Gi; 16],
    base_departure: [Gi; 16],
    oceanic: [Gi; 16],
    folded_m: [Gi; 16],
    uplift: [Gi; 16],
    boundary_m: [Option<Gf>; 16],
    dirs: [[Gf; 3]; 16],
    ages: Vec<AgeWords>,
}

impl<'a> BlockContacts<'a> {
    /// The block of the stencil starting at node `(ni, nj)` of `face` (the cell's own node and fraction,
    /// `artifact::node_and_fraction`); `None` where the field holds no column for one of its nodes or their neighbours.
    #[must_use]
    pub fn of(
        lattice: &MacroLattice,
        field: &'a dyn ColumnField,
        face: Face,
        ni: i64,
        nj: i64,
    ) -> Option<BlockContacts<'a>> {
        // The BLOCK: the stencil's sixteen nodes and their own neighbours, six by six (`ni − 2 ..= ni + 3`). Every age a
        // weighted node's isochron reads lies in it, so the ages and the layers' words never change where the stencil
        // moves.
        let mut block: [(u32, i16, u8, &NodeColumn); 36] = [(0, 0, 0, &EMPTY); 36];
        for row in 0..6i64 {
            for col in 0..6i64 {
                let node = node_at(lattice, face, ni + col - 2, nj + row - 2);
                let (z, province, column) = field.node(node)?;
                block[(row * 6 + col) as usize] = (node, z, province, column);
            }
        }
        let nodes: [(u32, i16, u8, &NodeColumn); 16] =
            std::array::from_fn(|k| block[(k / 4 + 1) * 6 + k % 4 + 1]);
        let z_of = |k: usize| i64::from(nodes[k].1);
        let mut base_departure = [Gi::ZERO; 16];
        for (k, n) in nodes.iter().enumerate() {
            base_departure[k] = words_of_m(base_at(lattice, field, n.0, z_of(k), n.3)? - z_of(k));
        }
        let one = Gi::new(1i64 << NOISE_BITS);
        // The ages: every formation's last pass in the block's columns, oldest first.
        let mut ages: Vec<u16> = block
            .iter()
            .flat_map(|n| n.3.formations.iter().map(|f| f.age))
            .collect();
        ages.sort_unstable();
        ages.dedup();
        let mut words = Vec::with_capacity(ages.len());
        for &t in &ages {
            let mut departure = [Gi::ZERO; 16];
            let mut folded = [Gi::ZERO; 16];
            for (k, n) in nodes.iter().enumerate() {
                let col = n.3;
                let (top, under) = top_at(col, z_of(k), t);
                departure[k] = words_of_m(isochron_m(lattice, field, n.0, col, t, top)? - z_of(k));
                if under.is_some_and(|f| col.formations[f].setting & PACKAGE_FOLDED != 0) {
                    folded[k] = one;
                }
            }
            // The nodes of the block that hold the age's own rock: (block slot, formation).
            let holders: Vec<Holder> = block
                .iter()
                .enumerate()
                .filter_map(|(k, n)| {
                    let f = n.3.formations.iter().position(|f| f.age == t)?;
                    Some(Holder::of(&block, (k, f)))
                })
                .collect();
            let uniform = uniform_layer(&holders);
            // ★ THE SPEED (the same bytes): an age whose stencil departures are the previous age's reads the previous
            // age's spline (only the block's outer ring holds its rock), and an age no stencil node holds folded reads a
            // fold weight of nought — `spline_16` of those words is exactly that, so `at`'s sums never change.
            let repeats = words
                .last()
                .is_some_and(|w: &AgeWords| w.departure == departure);
            let unfolded = folded.iter().all(|&f| f == Gi::ZERO);
            words.push(AgeWords {
                age: t,
                departure,
                folded,
                holders,
                uniform,
                repeats,
                unfolded,
            });
        }
        Some(BlockContacts {
            columns: std::marker::PhantomData,
            rows: std::array::from_fn(|k| words_of_m(z_of(k))),
            base_departure,
            oceanic: std::array::from_fn(|k| {
                if nodes[k].2 == Province::RiftBasalt.code() {
                    one
                } else {
                    Gi::ZERO
                }
            }),
            folded_m: std::array::from_fn(|k| {
                words_of_m(
                    nodes[k]
                        .3
                        .formations
                        .iter()
                        .filter(|f| f.setting & PACKAGE_FOLDED != 0)
                        .map(|f| i64::from(f.thick_m))
                        .sum(),
                )
            }),
            uplift: std::array::from_fn(|k| {
                words_of_m(nodes[k].3.belt.map_or(0, |b| i64::from(b.uplift_m)))
            }),
            boundary_m: std::array::from_fn(|k| {
                nodes[k]
                    .3
                    .belt
                    .filter(|b| b.boundary_steps != NO_BOUNDARY)
                    .map(|b| Gf::from_i64(i64::from(b.boundary_steps) * i64::from(BOUNDARY_STEP_M)))
            }),
            dirs: std::array::from_fn(|k| crate::accommodation::node_dir(lattice, nodes[k].0)),
            ages: words,
        })
    }

    /// ★ THE DRAWN GROUND at the fractions `(ta, tb)`: the rows' Catmull–Rom, the very ground [`Self::at`] reads.
    #[must_use]
    pub fn ground(&self, ta: Gi, tb: Gi) -> Gi {
        catmull_rom_16(&self.rows, ta, tb)
    }

    /// ★ THE CONTACTS at the fractions `(ta, tb)` inside the block's node (`artifact::node_and_fraction`'s).
    #[must_use]
    pub fn at(&self, laws: &OutcropLaws, ta: Gi, tb: Gi) -> Option<Contacts> {
        // The ground: the rows' Catmull–Rom, the drawn ground's own read. Every contact is the ground plus its DEPARTURE
        // read by the cubic B-spline (positive weights, `s` thirty-six times over).
        let (sa, sb) = (spline_weights6(ta), spline_weights6(tb));
        let s: [Gi; 16] = std::array::from_fn(|k| sa[k % 4].mul_shr(sb[k / 4], NOISE_BITS));
        let ground = catmull_rom_16(&self.rows, ta, tb);
        let base = ground + spline_16(&self.base_departure, &s);
        let oceanic = spline_16(&self.oceanic, &s);
        // The words' weights over the block: the quintic B-spline's (six by six, nought at the block's entering and leaving
        // edges), shifted down so a weight times a thickness times a word stays inside a word.
        let (qa, qb) = (quintic_weights120(ta), quintic_weights120(tb));
        let q: [Gi; 36] =
            std::array::from_fn(|k| qa[k % 6].mul_shr(qb[k / 6], NOISE_BITS) >> QUINTIC_SHIFT);
        // The fold's inputs: the folded cover's thickness, the tectonic rise and the boundary distance at the point.
        let folded_m = spline_16(&self.folded_m, &s);
        let uplift = spline_16(&self.uplift, &s);
        let (mut d_sum, mut d_weight) = (Gf::ZERO, Gf::ZERO);
        for (k, b) in self.boundary_m.iter().enumerate() {
            if let Some(b) = b {
                let wk = gf_of_weight(s[k]);
                d_sum += wk * *b;
                d_weight += wk;
            }
        }
        let lift = if d_weight > Gf::ZERO {
            let mut dir = [Gf::ZERO; 3];
            for (k, d) in self.dirs.iter().enumerate() {
                let wk = gf_of_weight(s[k]);
                for (c, dc) in dir.iter_mut().zip(d) {
                    *c += wk * *dc;
                }
            }
            words_of_gf(fold_lift(
                laws,
                gf_of_words(folded_m),
                gf_of_words(uplift),
                d_sum / d_weight,
                dir,
            ))
        } else {
            Gi::ZERO
        };
        // Each age's isochron and its layer's words, oldest first; then youngest first.
        let mut layers = Vec::with_capacity(self.ages.len());
        let mut lower = base;
        let mut departure = Gi::ZERO;
        for a in &self.ages {
            let fold_weight = if a.unfolded {
                Gi::ZERO
            } else {
                spline_16(&a.folded, &s)
            };
            if !a.repeats {
                departure = spline_16(&a.departure, &s);
            }
            let fold = if fold_weight == Gi::ZERO {
                Gi::ZERO
            } else {
                lift.mul_shr(fold_weight, NOISE_BITS)
            };
            let upper = ground + departure + fold;
            layers.push(layer_words(&q, &a.holders, a.uniform, lower, upper, a.age)?);
            lower = upper;
        }
        layers.reverse();
        Some(Contacts {
            base,
            basalt: oceanic >= Gi::new(1i64 << (NOISE_BITS - 1)),
            layers,
        })
    }
}

/// A column's top over every formation laid at or before `t`, whole metres, and the youngest such formation. A BARE
/// column's top is its ground `z`: the record keeps its cover's base where the cover was stripped, standing over the ground
/// in the air (on the generator-30 world up to a kilometre over a plain at the sea), and read as the node's top every
/// contact there departed by that much — the B-spline then lifted the young contacts in a square round each bare node.
fn top_at(col: &NodeColumn, z: i64, t: u16) -> (i64, Option<usize>) {
    if col.formations.is_empty() {
        return (z, None);
    }
    let mut top = i64::from(col.base_m);
    let mut under = None;
    for (f, form) in col.formations.iter().enumerate() {
        if form.age > t {
            break;
        }
        top += i64::from(form.thick_m);
        under = Some(f);
    }
    (top, under)
}

/// Whether a column holds rock laid after `t` — its contact at `t` is then BURIED, known exactly (the formations' last
/// passes rise up the stack).
fn buried(col: &NodeColumn, t: u16) -> bool {
    col.formations.last().is_some_and(|f| f.age > t)
}

/// ★ NODE `node`'s ISOCHRON AT `t`, whole metres: the top of its rock laid at or before `t` (`top`) where rock laid after
/// `t` buries it; else that contact was ERODED there or never existed — the buried contacts of the node's own eight
/// neighbours give its height (their mean), so a dipping contact runs on into the air over a valley and the ground cuts it
/// (the rule of V's; an outlier on a hill, an inlier in a valley floor), and it stands at least the SIGNED PINCH-OUT over the
/// node's own top: the younger cover the neighbours hold, weighed as the B-spline weighs them at the node
/// ([`STRAIGHT_EDGE_WEIGHT`]), with its sign reversed. Without that margin a contact the ground meets at a node ties with the ground there, and the edge of the
/// younger rock ran through the node centres along the lattice's lines (MEASURED on the generator-30 world's outcrop maps:
/// node squares and steps, B233); with it the edge is the read's zero between a node that holds the younger rock and one
/// that does not — a smooth curve between them. The neighbours are the node's own, so the isochron is the same in every
/// stencil that holds the node: no seam at a node line. `None` where the field holds no column for a neighbour.
fn isochron_m(
    lattice: &MacroLattice,
    field: &dyn ColumnField,
    node: u32,
    col: &NodeColumn,
    t: u16,
    top: i64,
) -> Option<i64> {
    if buried(col, t) {
        return Some(top);
    }
    eroded_contact(lattice, field, node, top, &|c, z| {
        buried(c, t).then(|| top_at(c, z, t).0)
    })
}

/// ★ THE COVER'S BASE AT A NODE, whole metres: the record's own where the node holds cover (exact: the cover buries it);
/// where the cover is gone, an ERODED contact like any other ([`isochron_m`]'s rule, its top the node's ground) — the
/// covered neighbours' mean base, at least the signed pinch-out of their cover over the ground.
fn base_at(
    lattice: &MacroLattice,
    field: &dyn ColumnField,
    node: u32,
    z: i64,
    col: &NodeColumn,
) -> Option<i64> {
    if !col.formations.is_empty() {
        return Some(i64::from(col.base_m));
    }
    eroded_contact(lattice, field, node, z, &|c, _| {
        (!c.formations.is_empty()).then_some(i64::from(c.base_m))
    })
}

/// An eroded contact at `node` over its own top `top`: the mean of the contacts `buried_contact` gives at the node's eight
/// neighbours (`None` where the neighbour's contact is not buried), at least `top` plus the signed pinch-out (the buried
/// neighbours' cover over their contacts, weighed four an edge and one a corner, over [`STRAIGHT_EDGE_WEIGHT`]); `top` where
/// no neighbour's contact is buried.
fn eroded_contact(
    lattice: &MacroLattice,
    field: &dyn ColumnField,
    node: u32,
    top: i64,
    buried_contact: &dyn Fn(&NodeColumn, i64) -> Option<i64>,
) -> Option<i64> {
    let (mut sum, mut cover, mut count) = (0i64, 0i64, 0i64);
    for (m, (di, dj)) in lattice.neighbours(node).into_iter().zip(STENCIL) {
        if m == crate::macro_lattice::NO_NODE {
            continue;
        }
        let (z, _, c) = field.node(m)?;
        if let Some(contact) = buried_contact(c, i64::from(z)) {
            sum += contact;
            // The B-spline's weight of the neighbour at this node's centre: four an edge's, one a corner's.
            let weight = if (di == 0) | (dj == 0) { 4 } else { 1 };
            cover += weight * (c.top_m() - contact);
            count += 1;
        }
    }
    Some(if count > 0 {
        sum.div_euclid(count)
            .max(top + cover.div_euclid(STRAIGHT_EDGE_WEIGHT))
    } else {
        top
    })
}

/// ★ THE SIGNED PINCH-OUT'S DIVISOR: the B-spline's weight at a node's centre of the three neighbours one straight edge
/// gives it (an edge's four and two corners' one) — so along a straight edge of even cover `D` the node without it stands at
/// `+D` against `−D`, and the read's zero lies midway between the two rows of nodes; a lone node (an outlier, an inlier, a
/// bare one) keeps its own sign at its centre (its margin then outweighs its eight neighbours under the kernel).
const STRAIGHT_EDGE_WEIGHT: i64 = 6;

/// A column with nothing in it (the stencil's placeholder before it is filled).
static EMPTY: NodeColumn = NodeColumn {
    base_m: 0,
    formations: Vec::new(),
    belt: None,
};

/// ★ THE ROCK AT `(i, j)` of `face` at `rung` and height `h` (the rows' height words): [`contacts_at`], then
/// [`Contacts::rock`].
#[must_use]
#[allow(
    clippy::too_many_arguments,
    reason = "the reader, the body's words, the cell's address and the height: the design's one call"
)]
pub fn rock_at(
    lattice: &MacroLattice,
    field: &dyn ColumnField,
    laws: &OutcropLaws,
    face: Face,
    rung: u8,
    i: i32,
    j: i32,
    h: Gi,
) -> Option<PointRock> {
    Some(contacts_at(lattice, field, laws, face, rung, i, j)?.rock(h))
}

/// The samples along a node's side for its rock ([`node_rock_shares`]): eight by eight, a sample a kilometre on the home
/// planet's 8 km nodes — the S5 plan's measured choice is owed the renders (sixteen if they show a difference).
pub const NODE_ROCK_SIDE: u32 = 8;

/// ★ THE ROCK OF A NODE'S OWN GROUND (the world move's S5; rulings B227 — every rung the same view, only coarser — and B233):
/// the outcrop rule sampled `side × side` over the node's own square (half a node each way of its centre: the stencils of the
/// node and of its west and south neighbours, `BlockContacts`), each sample's rock at its drawn ground (the rows' Catmull–Rom)
/// split as the drawing names it — a formation into its coarse and fine members by its share ([`drawn_rocks`]), the basement
/// its own rock ([`drawn_basement`]) — as shares of [`crate::substance::SHARE_ONE`] summing to it exactly (the largest
/// remainders take the rounding). Integers only: the planet's shard folds it into the far shares, a client reads it for the
/// nodes it holds, the same bytes. `None` where the field lacks a column a stencil reads.
///
/// **Example.** A node on a valley side whose ground cuts a sandstone-rich river formation over a shale one: three quarters
/// of its samples stand in the river formation (share 192 of 255) and a quarter in the shale: sandstone 2 312, shale 1 784.
#[must_use]
pub fn node_rock_shares(
    lattice: &MacroLattice,
    field: &dyn ColumnField,
    laws: &OutcropLaws,
    node: u32,
    side: u32,
) -> Option<crate::substance::Shares> {
    node_rock_shares_in(lattice, field, laws, node, side, &mut NodeBlocks::default())
}

/// ★ THE STENCIL BLOCKS A READER KEEPS between nodes ([`node_rock_shares_in`]): a node's samples read four blocks, three of
/// them its neighbours' too, so a reader folding many nodes of one field builds each block once (a drawn piece's nodes:
/// MEASURED 438 µs a node alone).
#[derive(Default)]
pub struct NodeBlocks<'a> {
    blocks: std::collections::BTreeMap<(u8, i64, i64), Option<BlockContacts<'a>>>,
}

/// [`node_rock_shares`] reading and keeping its blocks in `blocks` (the same field's, the same answer).
#[must_use]
pub fn node_rock_shares_in<'a>(
    lattice: &MacroLattice,
    field: &'a dyn ColumnField,
    laws: &OutcropLaws,
    node: u32,
    side: u32,
    blocks: &mut NodeBlocks<'a>,
) -> Option<crate::substance::Shares> {
    use crate::substance::{MATERIALS, SHARE_ONE};
    let (face, i, j) = lattice.split(node);
    let side = i64::from(side.max(1));
    // A sample's stencil origin and fraction along one axis: the offset `(2k + 1 − side) / (2·side)` of a node from its
    // centre, under nought read on the previous origin's stencil.
    let along = |n: i32, k: i64| -> (i64, Gi) {
        let num = 2 * k + 1 - side;
        let den = 2 * side;
        if num < 0 {
            (i64::from(n) - 1, Gi::new(((den + num) << NOISE_BITS) / den))
        } else {
            (i64::from(n), Gi::new((num << NOISE_BITS) / den))
        }
    };
    let mut counts = [0u64; MATERIALS];
    for b in 0..side {
        let (nj, tb) = along(j, b);
        for a in 0..side {
            let (ni, ta) = along(i, a);
            let block = blocks
                .blocks
                .entry((face.index(), ni, nj))
                .or_insert_with(|| BlockContacts::of(lattice, field, face, ni, nj))
                .as_ref()?;
            let contacts = block.at(laws, ta, tb)?;
            match contacts.rock(block.ground(ta, tb)) {
                PointRock::Basement { basalt } => counts[drawn_basement(basalt).index()] += 255,
                PointRock::Formation(layer) => {
                    let (coarse, fine, share) = drawn_rocks(&layer);
                    counts[coarse.index()] += u64::from(share);
                    counts[fine.index()] += u64::from(255 - share);
                }
            }
        }
    }
    let total: u64 = counts.iter().sum();
    let one = u64::from(SHARE_ONE);
    let mut out = [0u16; MATERIALS];
    let mut rest: Vec<(u64, usize)> = Vec::with_capacity(MATERIALS);
    let mut given = 0u64;
    for (m, &c) in counts.iter().enumerate() {
        let q = c * one / total;
        out[m] = q as u16;
        given += q;
        rest.push((c * one % total, m));
    }
    rest.sort_by(|x, y| y.0.cmp(&x.0).then(x.1.cmp(&y.1)));
    for &(_, m) in rest.iter().take((one - given) as usize) {
        out[m] += 1;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::accommodation::column::{SETTING_EJECTA, SETTING_RIVER, SETTING_SHELF};

    /// ★ THE BANDS READ AS THE CONTACTS DO: at every height within the bands' window the band's rock is the rock
    /// `Contacts::rock` gives there, round a ground at every height of a column with crossing contacts and a gap.
    #[test]
    fn the_bands_read_as_the_contacts_do() {
        let w = |m: i64| words_of_m(m);
        let layer = |lower: i64, upper: i64, age: u16, share: u8| Layer {
            lower: w(lower),
            upper: w(upper),
            age,
            first: age,
            setting: SETTING_RIVER,
            share,
            evap: 0,
        };
        let contacts = Contacts {
            base: w(40),
            basalt: false,
            layers: vec![
                layer(120, 160, 9, 200),
                layer(100, 140, 7, 50),
                layer(80, 100, 5, 0),
                layer(40, 60, 3, 120),
            ],
        };
        let want = |h: Gi| match contacts.rock(h) {
            PointRock::Basement { basalt } => {
                let b = drawn_basement(basalt);
                (b, b, 255)
            }
            PointRock::Formation(l) => drawn_rocks(&l),
        };
        for ground in 0..200i64 {
            let b = contacts.bands(w(ground));
            assert!(b.contacts.windows(2).all(|p| p[0] <= p[1]), "{b:?}");
            for h in 0..200i64 {
                let hw = w(h);
                if hw <= b.contacts[0] && b.contacts[0] != BANDS_NONE_UNDER {
                    continue;
                }
                if hw > b.contacts[3] && b.contacts[3] != BANDS_NONE_OVER {
                    continue;
                }
                let band = b.contacts.partition_point(|&c| c < hw);
                assert_eq!(b.rocks[band], want(hw), "ground {ground} m, height {h} m");
            }
        }
    }
    use crate::structure::{BeltWords, Decoded, Formation};

    /// A formation of `thick_m` metres laid last at pass `age`.
    fn form(thick_m: i32, age: u16, setting: u8, share: u8) -> Formation {
        Formation {
            thick_m,
            age,
            first: age.saturating_sub(2),
            setting,
            share,
            evap: 0,
        }
    }

    /// The moon's lattice with a made world on its first face: `f(i, j)` gives each node's row height, province and column
    /// at its place from the face's middle (every other face bare at nought).
    struct World {
        lattice: MacroLattice,
        laws: OutcropLaws,
        field: Decoded,
    }

    fn world(f: impl Fn(i32, i32) -> (i16, u8, NodeColumn)) -> World {
        let moon = crate::home::home_moon();
        let lattice = MacroLattice::of(&moon).expect("a lattice");
        let mid = (lattice.edge / 2) as i32;
        let (mut rows, mut columns) = (Vec::new(), Vec::new());
        for node in 0..lattice.node_count() as u32 {
            let (face, i, j) = lattice.split(node);
            let (z, p, c) = if face == Face::PosX {
                f(i - mid, j - mid)
            } else {
                (0, 0, NodeColumn::default())
            };
            rows.push((z, p));
            columns.push(c);
        }
        World {
            laws: OutcropLaws::of(&moon),
            lattice,
            field: Decoded { rows, columns },
        }
    }

    impl World {
        /// The contacts at `x`, `y` QUARTER NODES from the face's middle, at rung 0.
        fn contacts(&self, x: i32, y: i32) -> Contacts {
            let size = self.lattice.cells_per_node as i32;
            let mid = (self.lattice.edge / 2) as i32 * size + size / 2;
            contacts_at(
                &self.lattice,
                &self.field,
                &self.laws,
                Face::PosX,
                0,
                mid + x * size / 4,
                mid + y * size / 4,
            )
            .expect("the field holds every node")
        }

        /// The age of the formation at the ground (the top isochron) there, or nought for basement.
        fn surface_age(&self, x: i32, y: i32) -> u16 {
            let c = self.contacts(x, y);
            match c.rock(c.layers.first().map_or(c.base, |l| l.upper)) {
                PointRock::Formation(l) => l.age,
                PointRock::Basement { .. } => 0,
            }
        }
    }

    /// Two formations in a column of base `base` under the ground `z`: the older (age 10, the shelf's) to the contact `c`
    /// or the ground, the younger (age 20, the rivers') from the contact to the ground where the ground stands over it.
    fn two(z: i32, c: i32, base: i32) -> (i16, u8, NodeColumn) {
        let mut formations = vec![form(z.min(c) - base, 10, SETTING_SHELF, 0)];
        if z > c {
            formations.push(form(z - c, 20, SETTING_RIVER, 200));
        }
        (
            z as i16,
            0,
            NodeColumn {
                base_m: base,
                formations,
                belt: None,
            },
        )
    }

    /// The first quarter node along `y` (from `x0`, eastward) where the ground reads the younger formation.
    fn first_younger(w: &World, y: i32) -> i32 {
        (-40..120)
            .find(|&x| w.surface_age(x, y) == 20)
            .expect("the younger formation crops out")
    }

    /// ★ THE RULE OF V's (the design §4.1's first test): a contact dipping east (700 − 25 m a node) under a plateau at 600 m
    /// crossed by a valley at 400 m along the row: the younger formation crops out from about four nodes east on the plateau
    /// and from farther east in the valley — the outcrop's V points down the dip.
    #[test]
    fn a_valley_across_a_dipping_contact_points_its_v_down_dip() {
        let w = world(|i, j| {
            let z = match j.abs() {
                0 => 400,
                1 => 500,
                _ => 600,
            };
            let c = 700 - 25 * i;
            two(z, c, c - 2_000)
        });
        let plateau = first_younger(&w, 20);
        let valley = first_younger(&w, 0);
        assert!(
            (12..=20).contains(&plateau),
            "the plateau's contact at {plateau} quarters"
        );
        assert!(
            valley > plateau + 8,
            "the valley's contact at {valley} quarters, the plateau's {plateau}"
        );
    }

    /// ★ A NODE'S ROCK FOLDED OVER ITS OWN GROUND (S5): on a plain wholly in the rivers' formation the node's rock is that
    /// formation's two members by its share, summing to one exactly; under a hill capped by the younger formation over a
    /// shelf plain, the hill's node mixes both (its square reaches the plain's older rock) and a plain node far off reads the
    /// shelf's alone; a node whose stencil the field lacks answers nothing.
    #[test]
    fn a_nodes_rock_is_the_fold_of_its_own_ground() {
        let mid = |w: &World| {
            let m = (w.lattice.edge / 2) as i32;
            w.lattice.index(Face::PosX, m, m)
        };
        let plain = world(|_, _| two(600, 500, -1_000));
        let n = mid(&plain);
        let shares = node_rock_shares(&plain.lattice, &plain.field, &plain.laws, n, NODE_ROCK_SIDE)
            .expect("the field holds the stencil");
        assert_eq!(
            shares.iter().map(|&s| u32::from(s)).sum::<u32>(),
            u32::from(crate::substance::SHARE_ONE)
        );
        let PointRock::Formation(top) = plain.contacts(0, 0).rock(words_of_m(600)) else {
            panic!("the plain stands in a formation");
        };
        let (coarse, fine, share) = drawn_rocks(&top);
        assert_eq!(share, 200);
        assert_eq!(
            shares[coarse.index()],
            3_213,
            "200 of 255, the largest remainder"
        );
        assert_eq!(shares[fine.index()], 883);
        // The same fold on one sample: the node's centre only.
        let one =
            node_rock_shares(&plain.lattice, &plain.field, &plain.laws, n, 1).expect("one sample");
        assert_eq!(one, shares);
        let hill = world(|i, j| two(if (i, j) == (0, 0) { 700 } else { 450 }, 500, -1_000));
        let h = node_rock_shares(
            &hill.lattice,
            &hill.field,
            &hill.laws,
            mid(&hill),
            NODE_ROCK_SIDE,
        )
        .expect("the hill's node");
        assert!(
            (1..3_213).contains(&h[coarse.index()]),
            "the hill mixes both formations: {h:?}"
        );
        let far = hill.lattice.index(
            Face::PosX,
            (hill.lattice.edge / 2) as i32 + 6,
            (hill.lattice.edge / 2) as i32,
        );
        let f = node_rock_shares(&hill.lattice, &hill.field, &hill.laws, far, NODE_ROCK_SIDE)
            .expect("a plain node");
        assert_eq!(f[coarse.index()], 0, "the shelf's formation alone: {f:?}");
        assert_eq!(
            f.iter().map(|&s| u32::from(s)).sum::<u32>(),
            u32::from(crate::substance::SHARE_ONE)
        );
        // No column for a stencil node: nothing.
        let none = World {
            field: Decoded::default(),
            ..world(|_, _| two(600, 500, -1_000))
        };
        assert_eq!(
            node_rock_shares(&none.lattice, &none.field, &none.laws, mid(&none), 2),
            None
        );
    }

    /// ★ AN OUTLIER ON A HILL AND AN INLIER IN A VALLEY: a level contact at 500 m — a 700 m hill over a 450 m plain keeps the
    /// younger rock on its top alone; a 300 m valley floor in a 600 m plain shows the older rock alone.
    #[test]
    fn an_outlier_caps_a_hill_and_an_inlier_floors_a_valley() {
        let hill = world(|i, j| two(if (i, j) == (0, 0) { 700 } else { 450 }, 500, -1_000));
        assert_eq!(hill.surface_age(0, 0), 20);
        assert_eq!(hill.surface_age(12, 0), 10);
        assert_eq!(hill.surface_age(0, -12), 10);
        let valley = world(|i, j| two(if (i, j) == (0, 0) { 300 } else { 600 }, 500, -1_000));
        assert_eq!(valley.surface_age(0, 0), 10);
        assert_eq!(valley.surface_age(12, 0), 20);
    }

    /// ★ A PINCH-OUT BETWEEN TWO NODES: a 100 m formation laid west of the middle and none east of it thins from node to node
    /// and is gone short of the next node (its thickness the signed pinch-out's, below nought where it is absent), and
    /// gone where no node of the block holds it.
    #[test]
    fn a_formation_pinches_out_between_two_nodes() {
        let w = world(|i, _| {
            let (z, mut c) = (if i <= 0 { 600 } else { 500 }, NodeColumn::default());
            c.base_m = 0;
            c.formations.push(form(500, 10, SETTING_SHELF, 0));
            if i <= 0 {
                c.formations.push(form(100, 20, SETTING_RIVER, 200));
            }
            (z as i16, 0, c)
        });
        let thick = |x: i32| {
            w.contacts(x, 0)
                .layers
                .iter()
                .find(|l| l.age == 20)
                .map(|l| l.upper.raw() - l.lower.raw())
        };
        let (west, near, far) = (thick(-8), thick(1), thick(3));
        // The kernel's weights sum to one within their rounding (the drawn ground's own).
        assert!((west.expect("held") - words_of_m(100).raw()).abs() < words_of_m(1).raw() / 1_000);
        assert!(near.expect("held") > 0);
        assert!(far.expect("held") < 0, "gone at three quarters of a node");
        assert_eq!(thick(16), None);
    }

    /// ★ A BARE NODE'S BASE STANDS IN THE AIR AND LIFTS NOTHING: a flat plain at 100 m under 90 m of the shelf's rock and 10 m
    /// of the rivers', and one node stripped to its basement whose record keeps its cover's base a kilometre over the ground
    /// (the generator-30 world holds such nodes on a plain at the sea). The basement crops out at the bare node; one node
    /// away the rivers' rock is at the ground. Read as that node's top, the base lifted every contact round it by a sixth
    /// of a kilometre and drew the older rock in a square there.
    #[test]
    fn a_bare_nodes_base_in_the_air_lifts_no_contact_round_it() {
        let w = world(|i, j| {
            let column = if (i, j) == (0, 0) {
                NodeColumn {
                    base_m: 1_100,
                    formations: Vec::new(),
                    belt: None,
                }
            } else {
                NodeColumn {
                    base_m: 0,
                    formations: vec![
                        form(90, 10, SETTING_SHELF, 0),
                        form(10, 20, SETTING_RIVER, 200),
                    ],
                    belt: None,
                }
            };
            (100, 0, column)
        });
        assert_eq!(w.surface_age(0, 0), 0);
        for (x, y) in [(4, 0), (0, 4), (-4, 0), (4, 4), (8, 0)] {
            assert_eq!(w.surface_age(x, y), 20, "at ({x}, {y}) quarters");
        }
    }

    /// ★ THE YOUNGER ROCK'S EDGE LIES BETWEEN THE NODES: a flat plain at 500 m, the rivers' 50 m over the shelf's 450 m west of
    /// the middle and the shelf's 500 m east of it. The ground reads the rivers' rock at the middle node and the shelf's at
    /// the next node east, and the edge between them lies short of that node — with the contact tied to the ground at the
    /// node that lacks the younger rock, the edge ran through that node's centre, along the lattice's lines.
    #[test]
    fn the_younger_rocks_edge_lies_between_the_nodes() {
        let w = world(|i, _| {
            let formations = if i <= 0 {
                vec![
                    form(450, 10, SETTING_SHELF, 0),
                    form(50, 20, SETTING_RIVER, 200),
                ]
            } else {
                vec![form(500, 10, SETTING_SHELF, 0)]
            };
            (
                500,
                0,
                NodeColumn {
                    base_m: 0,
                    formations,
                    belt: None,
                },
            )
        });
        assert_eq!(w.surface_age(0, 0), 20);
        assert_eq!(w.surface_age(4, 0), 10);
        let edge = (0..=4)
            .find(|&x| w.surface_age(x, 0) == 10)
            .expect("the shelf crops out by the next node");
        assert!((1..4).contains(&edge), "the edge at {edge} quarters");
        // The same at every row: the edge runs along the data's own line, the same distance from the nodes.
        for y in [-3, 2, 5] {
            assert_eq!(
                (0..=4).find(|&x| w.surface_age(x, y) == 10),
                Some(edge),
                "row {y}"
            );
        }
    }

    /// ★ SUPERPOSITION WHERE THE CONTACTS CROSS: a height in two layers' intervals reads the younger; under both the older;
    /// at or under the base the basement, its rock by the province.
    #[test]
    fn where_contacts_cross_the_younger_wins() {
        let layer = |lower: i64, upper: i64, age: u16| Layer {
            lower: words_of_m(lower),
            upper: words_of_m(upper),
            age,
            first: age,
            setting: SETTING_RIVER,
            share: 0,
            evap: 0,
        };
        let c = Contacts {
            base: words_of_m(50),
            basalt: true,
            layers: vec![layer(100, 200, 20), layer(50, 150, 10)],
        };
        let age = |h: i64| match c.rock(words_of_m(h)) {
            PointRock::Formation(l) => l.age,
            PointRock::Basement { basalt } => u16::from(basalt) * 1_000,
        };
        assert_eq!(age(120), 20);
        assert_eq!(age(80), 10);
        assert_eq!(age(50), 1_000);
        assert_eq!(age(900), 20);
    }

    /// ★ THE FOLD'S WAVELENGTH IS BIOT'S AND ITS LIMBS LOCK: over 1 km of folded cover at Earth's gravity the lift repeats
    /// every `2π√(σH/(2ρg))` (5.67 km) along the boundary distance; under a huge rise its amplitude is the chevron locked at
    /// 60° (`λ√3/4` at the most); where the shortening is all layer-parallel no fold.
    #[test]
    fn the_fold_repeats_at_biots_wavelength_and_locks_at_sixty_degrees() {
        let laws = OutcropLaws {
            seed: 7,
            gravity_mm_s2: 9_810,
            radius_m: Gf::from_i64(6_371_000),
            crust_m: Gf::from_i64(35_000),
        };
        let dir = [Gf::from_f64(0.6), Gf::from_f64(0.0), Gf::from_f64(0.8)];
        let h = Gf::from_i64(1_000);
        let lambda = Gf::TWO
            * Gf::from_f64(PI)
            * (Gf::from_f64(FOLD_STRESS_PA) * h
                / (Gf::TWO * Gf::from_f64(FOLD_DENSITY_KGM3) * Gf::from_f64(9.81)))
            .sqrt();
        assert!((lambda > Gf::from_i64(5_660)) & (lambda < Gf::from_i64(5_690)));
        let u = Gf::from_i64(3_000);
        for k in 0..8 {
            let d = Gf::from_i64(1_000 * k + 37);
            let a = fold_lift(&laws, h, u, d, dir);
            let b = fold_lift(&laws, h, u, d + lambda, dir);
            assert!((a - b).abs() < Gf::from_f64(1.0e-6), "{a:?} against {b:?}");
        }
        let locked = (0..64)
            .map(|k| fold_lift(&laws, h, Gf::from_i64(100_000), Gf::from_i64(100 * k), dir).abs())
            .fold(Gf::ZERO, Gf::greater);
        let chevron = lambda * Gf::from_i64(3).sqrt() / Gf::from_i64(4);
        assert!(locked <= chevron + Gf::from_f64(1.0e-6));
        assert!(locked > Gf::ZERO);
        assert_eq!(
            fold_lift(&laws, h, Gf::from_i64(300), Gf::from_i64(500), dir),
            Gf::ZERO
        );
        assert_eq!(
            fold_lift(&laws, Gf::ZERO, u, Gf::from_i64(500), dir),
            Gf::ZERO
        );
    }

    /// ★ A FOLDED BELT LIFTS ITS FOLDED CONTACTS ALONE: the same columns with the fold bit and a belt's words read a contact
    /// moved off its unfolded height; without the fold bit it stands where the isochron puts it.
    #[test]
    fn a_folded_contact_is_lifted_and_an_unfolded_one_is_not() {
        let column = |fold: u8| {
            world(move |i, _| {
                let mut c = NodeColumn {
                    base_m: -1_000,
                    formations: vec![
                        form(1_000, 10, SETTING_SHELF | fold, 0),
                        form(500, 20, SETTING_RIVER | fold, 100),
                    ],
                    belt: Some(BeltWords {
                        uplift_m: 3_000,
                        boundary_steps: 100 + i,
                    }),
                };
                c.base_m = -1_000;
                (500, 0, c)
            })
        };
        let (flat, mut folded) = (column(0), column(PACKAGE_FOLDED));
        // Earth's gravity and crust: the moon's thick crust takes a 3 km rise without a fold.
        folded.laws.gravity_mm_s2 = 9_810;
        folded.laws.crust_m = Gf::from_i64(35_000);
        let contact = |w: &World, x: i32| {
            w.contacts(x, 0)
                .layers
                .iter()
                .find(|l| l.age == 10)
                .expect("the older layer")
                .upper
        };
        let near = |a: Gi, b: Gi, by: i64| (a.raw() - b.raw()).abs() < by;
        assert!(near(
            contact(&flat, 1),
            words_of_m(0),
            words_of_m(1).raw() / 1_000
        ));
        let moved = (0..16)
            .filter(|&x| !near(contact(&folded, x), words_of_m(0), words_of_m(1).raw()))
            .count();
        assert!(moved > 8, "{moved} of 16 points lifted");
    }

    /// ★ THE MOON: ejecta over the basement, no layered cover under it — the ground reads the ejecta, a point under it the
    /// basement (basalt under the oceanic province, granite under the continental).
    #[test]
    fn the_moons_ejecta_lie_on_its_basement() {
        let moon = |province: Province| {
            world(move |_, _| {
                (
                    1_000,
                    province.code(),
                    NodeColumn {
                        base_m: 950,
                        formations: vec![form(50, 5, SETTING_EJECTA, 0)],
                        belt: None,
                    },
                )
            })
        };
        let granite = moon(Province::CrystallineBasement);
        let c = granite.contacts(1, 1);
        let PointRock::Formation(l) = c.rock(words_of_m(1_000)) else {
            panic!("the ground reads the ejecta");
        };
        assert_eq!((l.age, l.first, l.setting), (5, 3, SETTING_EJECTA));
        assert_eq!(
            c.rock(words_of_m(900)),
            PointRock::Basement { basalt: false }
        );
        assert_eq!(
            moon(Province::RiftBasalt)
                .contacts(1, 1)
                .rock(words_of_m(900)),
            PointRock::Basement { basalt: true }
        );
    }
}
