//! ★ THE ARRIVAL RAMP (the far-water design §2.7 item 3 and §10, slice R1c; ruling B18 Q7: half a
//! second).
//!
//! A finer chunk that lands while its coarser stand-in is drawn in its place used to appear at its
//! own place in one frame: MEASURED by the code map (the design §10), the ground rose by
//! `w · (s_{L+1} − m)` — up to twice the coarser rung's sink, always a rise — and its shade jumped
//! from the coarser rung's to its own. Now the chunk ENTERS ON THE STAND-IN'S DRAWN SURFACE and
//! rises into its own place over [`ARRIVAL_RAMP_S`].
//!
//! THE STAND-IN'S DRAWN SURFACE along a finer vertex's radial is the coarser surface there (the
//! vertex's morph target `T`) sunk by the coarser rung's sink times `1 − risen_{L+1}(d)`. The two
//! rungs' bands are one band (`fade_bands`: rung L's fade-out IS rung L+1's fade-in, and the sink
//! ramp ends at its edge), so `1 − risen_{L+1}(d) = whole_L(d)`, and the start is
//! `T − r · s_{L+1} · whole_L(d)` — every word of which the finer chunk already holds.
//!
//! This module is the rule the shaders run (`ladder_fade.wesl`, the prepass, `probe.wesl`), in
//! `f64`, so its arms are unit tests: the clock the band table carries, the ramp's weight, and the
//! placing of a vertex.
//!
//! **Example.** A hull dives over the belt and a rung-9 chunk lands late, 30 % into its fade-out
//! band. In its first frame each of its vertices stands where the sunk rung-10 ground stood; over
//! the next thirty frames it rises by a thirtieth of the old one-frame step each frame.

use vd_core::glam::DVec3;

/// The ramp's time (ruling B18 Q7): a late chunk rises into its own place over half a second.
pub const ARRIVAL_RAMP_S: f64 = 0.5;

/// The clock's resolution: ticks a second. The clock's 24 bits of them wrap after four and a half hours; the
/// ramp reads a wrapping difference, so a wrap moves nothing.
pub const CLOCK_TICKS_PER_S: f64 = 1024.0;

/// ★ THE TAG a chunk carries (its `MeshTag`): the clock of the frame it APPEARED in, in the low 28
/// bits ([`CLOCK_MASK`]), and [`RAMP_FLAG`] when it rises from its stand-in; without the flag it
/// enters whole. An untagged mesh reads nought: whole, and never new (the clock never reads nought).
/// Every chunk thus states when it appeared, a rebuilt key too, so the probe marks the chunks that
/// are new in a frame (the temporal path's T1: the engine gives a new entity no previous place).
/// Three more flags carry THE STAND-IN AT ITS OWN HEIGHT ([`OWN_HEIGHT_FLAG`], [`STAND_IN_FLAG`],
/// [`COVERED_FLAG`]; `crate::stand_in`).
pub const RAMP_FLAG: u32 = 1 << 31;
/// ★ THE FLAG OF A CHUNK WHOSE STAND-IN STANDS AT ITS OWN HEIGHT (2026-09-30; the owner: "Own
/// height"): its ramp starts on the coarser surface itself, with none of the stand-in's sink
/// ([`start_sink_share`]).
pub const OWN_HEIGHT_FLAG: u32 = 1 << 30;
/// ★ THE FLAG OF A CHUNK DRAWN AS A STAND-IN (`crate::stand_in`): it stands at its own height — its
/// sink's weight nought, whatever its band says ([`sink_weight`]) — until [`COVERED_FLAG`].
pub const STAND_IN_FLAG: u32 = 1 << 29;
/// ★ THE FLAG OF A STAND-IN WHOSE FINER GROUND HAS ALL ARRIVED: from its tag's clock it sinks under
/// that ground over the ramp ([`covered_stamp`]), and then the release hold lets it go.
pub const COVERED_FLAG: u32 = 1 << 28;
/// ★ THE OPEN QUARTERS (the speed work, 2026-10-22; the owner after fast flights: "different rungs … on different
/// height, so when loading, it felt like a wave"): four bits, one for each quarter of the chunk's footprint — the finer
/// column over it (`x` half, then `y` half: bit `qx + 2·qy`). A set bit says a wanted finer chunk there is not built yet,
/// and the chunk's vertices over that quarter stand at their own height ([`quarter_open`]): the finer ground is not there
/// to stand on, so the coarser one is never sunk under it. The rest of the chunk sinks as before, under the finer ground
/// that has arrived. MEASURED before (`examples/fast_flight`, 1 km/s): ~300 chunks a second landed late and rose out of
/// their coarser ground sunk by its rung's sink (16 m at rung 3, 40 m at rung 4, 121 m at rung 6); a whole chunk held at
/// its own height instead poked through the finer ground that had arrived beside the missing one (a speckle at every
/// ring's edge in the probe's rung map).
pub const QUARTERS_SHIFT: u32 = 24;
/// See [`QUARTERS_SHIFT`].
pub const QUARTERS_MASK: u32 = 0xF << QUARTERS_SHIFT;
/// The clock's bits in a tag: 24 bits of ticks, wrapping every four and a half hours; the ramp reads
/// a wrapping difference over half a second, so the wrap moves nothing.
pub const CLOCK_MASK: u32 = (1 << QUARTERS_SHIFT) - 1;

/// ★ THE CLOCK in ticks of the client's own seconds, 24 bits, wrapping, NEVER NOUGHT (nought is an
/// untagged mesh's tag). A moment before the start reads the first tick.
#[must_use]
pub fn clock_ticks(now_s: f64) -> u32 {
    let ticks = (now_s.max(0.0) * CLOCK_TICKS_PER_S) as u64 as u32 & CLOCK_MASK;
    ticks.max(1)
}

/// ★ THE TAG a chunk appears with: this frame's clock, with [`RAMP_FLAG`] when it enters on its
/// stand-in's surface and rises — and without it, so it enters whole, when it has no stand-in or
/// needs no ramp: a key that was already drawn (a rebuild replaces a chunk the picture shows at its
/// own place), and a chunk of the TOP rung, which no coarser chunk stands in for (starting it on its
/// own unsunk surface would lift it over the finer rung it lies under inside its fade-in band).
#[must_use]
pub fn arrival_stamp(already_drawn: bool, rung: u8, rungs: u8, now: u32) -> u32 {
    let ramps = u32::from(!already_drawn & (u16::from(rung) + 1 < u16::from(rungs)));
    (ramps * RAMP_FLAG) | (now & CLOCK_MASK)
}

/// ★ THE TAG a chunk appears with, in full (2026-09-30; `crate::stand_in`): [`arrival_stamp`], with
/// [`OWN_HEIGHT_FLAG`] when the stand-in it lands on stands at its own height, and [`STAND_IN_FLAG`]
/// when it is drawn as a stand-in itself.
#[must_use]
pub fn landing_stamp(
    already_drawn: bool,
    (rung, rungs): (u8, u8),
    now: u32,
    own_height: bool,
    stand_in: bool,
) -> u32 {
    arrival_stamp(already_drawn, rung, rungs, now)
        | (u32::from(own_height) * OWN_HEIGHT_FLAG)
        | (u32::from(stand_in) * STAND_IN_FLAG)
}

/// ★ THE TAG OF A COVERED STAND-IN from clock `now`: it sinks under its finer ground over the ramp
/// from `now` on, and it ramps no more (its own arrival is done).
#[must_use]
pub fn covered_stamp(now: u32) -> u32 {
    STAND_IN_FLAG | COVERED_FLAG | (now & CLOCK_MASK)
}

/// ★ A REBUILT PIECE (the rungs' blending in time, 2026-12-12; the owner on the measured pops: "Let's try"): a key the
/// picture shows, built again (its final ground after a rough or coarse one, its plants' planes, its sea), lands at its
/// own place but RISES FROM ITS OLD BUILD'S DRAWN SURFACE over the ramp, as an arrival rises from its stand-in — each
/// vertex starts its old build's offset along its radial ([`rebuilt_own`]; `crate::chunks::ChunkGeometry::previous_m`) —
/// and its light and paint fade from the old build's (`ladder_fade.wesl`'s `detail_shade`). The tag's mark is
/// [`COVERED_FLAG`] WITHOUT [`STAND_IN_FLAG`], a pair no other tag carries (a covered stamp is always a stand-in's), and no
/// [`RAMP_FLAG`]: it rises from no stand-in.
pub const REBUILT_FLAG: u32 = COVERED_FLAG;

/// ★ THE REBUILD'S RAMP'S SWITCH (`VD_REBUILD_RAMP=1`; the rungs' blending in time, 2026-12-12): a rebuilt piece rises from
/// its old build's surface and fades from its old build's light and paint ([`REBUILT_FLAG`]); off, a rebuild enters as today.
/// A bench switch until the loading records and the owner's look judge it.
#[must_use]
pub fn rebuild_ramp_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VD_REBUILD_RAMP").is_ok_and(|v| v.trim() == "1"))
}

/// ★ THE TAG A REBUILT PIECE LANDS WITH from clock `now` ([`REBUILT_FLAG`]).
#[must_use]
pub fn rebuilt_stamp(now: u32) -> u32 {
    REBUILT_FLAG | (now & CLOCK_MASK)
}

/// Whether a tag's piece is a rebuild rising from its old build ([`REBUILT_FLAG`]).
#[must_use]
pub fn tag_rebuilt(tag: u32) -> bool {
    tag & (COVERED_FLAG | STAND_IN_FLAG) == REBUILT_FLAG
}

/// Whether a tag's chunk is drawn as a stand-in.
#[must_use]
pub fn tag_stand_in(tag: u32) -> bool {
    tag & STAND_IN_FLAG != 0
}

/// Whether a tag's stand-in is covered (its finer ground has all arrived) — a stand-in's flag pair, never a rebuild's
/// ([`REBUILT_FLAG`]).
#[must_use]
pub fn tag_covered(tag: u32) -> bool {
    tag & (COVERED_FLAG | STAND_IN_FLAG) == COVERED_FLAG | STAND_IN_FLAG
}

/// The clock of the frame a tag's chunk appeared in.
#[must_use]
pub fn tag_clock(tag: u32) -> u32 {
    tag & CLOCK_MASK
}

/// ★ The tag's open quarters ([`QUARTERS_SHIFT`]), four bits.
#[must_use]
pub fn tag_quarters(tag: u32) -> u8 {
    ((tag & QUARTERS_MASK) >> QUARTERS_SHIFT) as u8
}

/// ★ The tag with its open quarters set to `quarters` (four bits; the rest of the tag kept).
#[must_use]
pub fn with_quarters(tag: u32, quarters: u8) -> u32 {
    (tag & !QUARTERS_MASK) | ((u32::from(quarters) << QUARTERS_SHIFT) & QUARTERS_MASK)
}

/// ★ Whether the tag's chunk stands at its own height over `quarter` (`qx + 2·qy`): its finer ground there is not built
/// yet ([`QUARTERS_SHIFT`]).
#[must_use]
pub fn quarter_open(tag: u32, quarter: u8) -> bool {
    tag_quarters(tag) & (1 << (quarter & 3)) != 0
}

/// ★ THE QUARTER a finer chunk lies over in its parent's footprint (`qx + 2·qy`): the low bit of its column's `x`, and of
/// its `y`.
#[must_use]
pub fn quarter_of(x: i32, y: i32) -> u8 {
    (x.rem_euclid(2) + 2 * y.rem_euclid(2)) as u8
}

/// ★ THE QUARTER A LATE CHUNK OPENS (2026-10-25, the fast flights of the speed step's part eleven): the column whose drawn
/// ground stands over a wanted chunk `key` still building, and the quarter of that column's footprint the chunk lies
/// under — up the ladder from the next rung, the first column `drawn` names (the top rung's when none does). The ground
/// drawn over a late chunk is the nearest coarser rung the release hold kept ([`crate::ladder_view::WantedSet`]'s
/// `overlapping_missing`), and when the builders fall more than a rung behind that rung is two or more up. Opening only
/// the next rung's quarter left such ground sunk by its own rung's sink beside the finer ground that had arrived, and the
/// sky showed under the finer ground's skirts. MEASURED before (`fly4e.sh`, 20 km/s, the builders at 47–66 pieces a
/// second): a rung-11 piece sunk by kilometres before rung-9 ground, 226–2 443 px of sky in 4 of 18 flights. A quarter
/// two or more rungs up holds several finer columns, and it stays open until the last of them lands. The top rung's
/// chunks have no next rung: the caller asks only for finer ones.
#[must_use]
pub fn opened_quarter(
    drawn: &dyn Fn(crate::ladder_view::Column) -> bool,
    key: vd_terrain::chunk::ChunkKey,
    rungs: u8,
) -> (crate::ladder_view::Column, u8) {
    let mut child = crate::ladder_view::Column::of(key);
    let mut col = crate::stand_in::next_column(child);
    while !drawn(col) & (u16::from(col.rung) + 1 < u16::from(rungs)) {
        child = col;
        col = crate::stand_in::next_column(col);
    }
    (col, quarter_of(child.x, child.y))
}

/// ★ THE COVER OVER A KEY (B373, the owner: "Only when complete"): the nearest coarser column `drawn` names over `key`, up
/// the ladder from its next rung — `None` where nothing coarser is drawn (an empty place, a login), and at the top rung.
/// The ground the picture shows over a finer piece that has not arrived is that column's ([`opened_quarter`]'s walk, which
/// answers the top rung's column where nothing is drawn).
#[must_use]
pub fn covering_column(
    drawn: &dyn Fn(crate::ladder_view::Column) -> bool,
    key: vd_terrain::chunk::ChunkKey,
    rungs: u8,
) -> Option<crate::ladder_view::Column> {
    let mut col = crate::ladder_view::Column::of(key);
    while u16::from(col.rung) + 1 < u16::from(rungs) {
        col = crate::stand_in::next_column(col);
        if drawn(col) {
            return Some(col);
        }
    }
    None
}

/// ★ THE WORDS' RAMP (the rungs' blending in time, 2026-12-11, `docs/investigation/2026-12-11/rung_blend.md`): a piece's
/// materials fade in over the arrival ramp from the words drawn at its place before it — its stand-in's, `k` rungs coarser,
/// or, for a rebuild, its own old build's (`k` nought). The record's mapping word: `k` in four bits, then the piece's footprint
/// in the older one's, `(ox, oy)` pieces, fourteen bits each; the fragment stage reads the older words at
/// `(place + CHUNK_EDGE·o) / 2^k` ([`ramp_place`]). `None` past fourteen rungs up (the piece's words enter at once there).
#[must_use]
pub fn ramp_mapping(
    cover: crate::ladder_view::Column,
    key: vd_terrain::chunk::ChunkKey,
) -> Option<u32> {
    let k = cover.rung.checked_sub(key.rung).filter(|k| *k <= 14)?;
    let ox = key.x - (cover.x << k);
    let oy = key.y - (cover.y << k);
    let span = 1_i32 << k;
    ((cover.face == key.face) & (0..span).contains(&ox) & (0..span).contains(&oy))
        .then(|| u32::from(k) | ((ox as u32) << 4) | ((oy as u32) << 18))
}

/// ★ THE OLDER WORDS' PLACE of a piece's `place` (columns from its origin, `ladder_fade.wesl`'s map place) under `mapping`
/// ([`ramp_mapping`]) — the shader's rule, step for step.
#[must_use]
pub fn ramp_place(place: [f64; 2], mapping: u32) -> [f64; 2] {
    let k = mapping & 15;
    let o = [f64::from((mapping >> 4) & 0x3fff), f64::from(mapping >> 18)];
    let edge = vd_terrain::chunk::CHUNK_EDGE as f64;
    let scale = f64::from(1_u32 << k);
    [
        (place[0] + edge * o[0]) / scale,
        (place[1] + edge * o[1]) / scale,
    ]
}

/// One held slice of a covering column, as the hold reads it (B373).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CoverSlice {
    /// It draws ground (a slice wholly over or under the ground is held with nothing drawn).
    pub draws: bool,
    /// Built before its own level's final ground (`crate::chunks::ChunkGeometry::incomplete`).
    pub incomplete: bool,
    /// Held back itself: an incomplete piece kept out of the picture over a complete cover.
    pub held: bool,
    /// Its tag (`MeshTag`): a covered stand-in is sinking away under its finer ground.
    pub tag: u32,
}

/// ★ WHETHER A COLUMN IS A COMPLETE COVER (B373): some slice of it draws ground, and every slice is in the picture, built on
/// its own level's final ground, and no stand-in sinking away.
#[must_use]
pub fn cover_complete(slices: &[CoverSlice]) -> bool {
    let draws = slices.iter().any(|s| s.draws);
    let whole = slices
        .iter()
        .all(|s| !(s.held | s.incomplete | tag_covered(s.tag)));
    draws & whole
}

/// ★ A PIECE LANDING, as the hold reads it (B373).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Landing {
    /// Built before its own level's final ground (`crate::chunks::ChunkGeometry::incomplete`).
    pub incomplete: bool,
    /// A ring wants it (a stand-in or a caster is drawn as today).
    pub wanted: bool,
    /// Drawn as a stand-in (`crate::stand_in`): the login's own rule draws it.
    pub stand_in: bool,
    /// The login's ground once complete (ruling B86 item 6: the loading screen gone) and the piece's ladder landed — so
    /// the login draws as today and the hold never keeps the loading screen up.
    pub settled: bool,
    /// Its key stands in the picture now: a rebuild never takes a shown piece out of it.
    pub shown: bool,
    /// The eye stands low over the cover's rung in the piece's own column ([`eye_quarters`]): the cover's quarter over
    /// the eye sinks under the finer ground, so the finer ground is drawn there as it is.
    pub under_eye: bool,
}

/// ★ THE HOLD (B373, the owner: "Only when complete"; ruling B86 item 7's "the rough ground fills only empty places"): an
/// incomplete piece landing where a complete coarser piece is drawn over its footprint (`cover`: `None` where nothing
/// coarser is drawn, else whether the nearest drawn column is a complete cover) stays out of the picture — built and held,
/// the coarser ground drawn in its place at its own height over the piece's quarter — until it is built again on its
/// final ground. Where nothing complete is drawn the piece is drawn as before.
#[must_use]
pub fn holds_back(landing: Landing, cover: Option<bool>) -> bool {
    let complete_cover = cover == Some(true);
    landing.incomplete
        & landing.wanted
        & !landing.stand_in
        & landing.settled
        & !landing.shown
        & !landing.under_eye
        & complete_cover
}

/// ★ THE QUARTERS OVER THE EYE (B373; the owner after a landing on a steep slope: the view from inside the ground): for each
/// rung `L` from one up where the eye stands low (`low[L]`: its height over the drawn ground under the rung's reach,
/// `crate::ladder_view::eye_guard_m`), the eye's own column at `L` (`under[L]`) and the quarter of it the eye's column at
/// `L − 1` lies over. A coarser piece standing at its own height over that quarter would stand over the eye; with the
/// quarter closed it sinks by its band's sink under the finer ground.
#[must_use]
pub fn eye_quarters(
    under: &[crate::ladder_view::Column],
    low: &[bool],
) -> Vec<(crate::ladder_view::Column, u8)> {
    under
        .windows(2)
        .zip(low.iter().skip(1))
        .filter(|(_, low)| **low)
        .map(|(pair, _)| (pair[1], quarter_of(pair[0].x, pair[0].y)))
        .collect()
}

/// The open quarters `quarters` of `column` with the eye's ([`eye_quarters`]) closed; every other bit kept.
#[must_use]
pub fn eye_closed(
    column: crate::ladder_view::Column,
    quarters: u8,
    eye: &[(crate::ladder_view::Column, u8)],
) -> u8 {
    eye.iter()
        .filter(|(c, _)| *c == column)
        .fold(quarters, |q, (_, quarter)| q & !(1 << (quarter & 3)))
}

/// Whether a tag's chunk rises from its stand-in (else it entered whole).
#[must_use]
pub fn tag_ramps(tag: u32) -> bool {
    tag & RAMP_FLAG != 0
}

/// ★ Whether a tag's chunk is NEW in the frame of clock `now`: it appeared in that very frame (the
/// probe's new mark, `probe.wesl`).
#[must_use]
pub fn appeared_at(tag: u32, now: u32) -> bool {
    tag_clock(tag) == now
}

/// The ramp's length in ticks.
#[must_use]
pub fn ramp_ticks() -> u32 {
    (ARRIVAL_RAMP_S * CLOCK_TICKS_PER_S) as u32
}

/// The tag's age at clock `now` over the ramp, clamped to `[0, 1]`: read as a wrapping 24-bit
/// difference, so the clock's wrap moves nothing.
#[must_use]
pub fn ramp_age(now: u32, tag: u32, ramp: u32) -> f64 {
    let age = f64::from(now.wrapping_sub(tag_clock(tag)) & CLOCK_MASK) / f64::from(ramp.max(1));
    age.clamp(0.0, 1.0)
}

/// ★ THE RAMP'S WEIGHT `a` (the shaders' `arrival`, step for step): 1 for a chunk that entered
/// whole (no [`RAMP_FLAG`]), else the tag's age over the ramp ([`ramp_age`]).
#[must_use]
pub fn ramp_weight(now: u32, tag: u32, ramp: u32) -> f64 {
    let ramps = u8::from(tag_ramps(tag));
    f64::from(1 - ramps) + f64::from(ramps) * ramp_age(now, tag, ramp)
}

/// ★ THE REBUILD'S WEIGHT `b` (the shaders' `rebuilt`, step for step): a rebuilt piece's age over the ramp
/// ([`REBUILT_FLAG`]), one for every other tag.
#[must_use]
pub fn rebuild_weight(now: u32, tag: u32, ramp: u32) -> f64 {
    let rebuilt = u8::from(tag_rebuilt(tag));
    f64::from(1 - rebuilt) + f64::from(rebuilt) * ramp_age(now, tag, ramp)
}

/// ★ THE OWN PLACE A REBUILT PIECE'S VERTEX STANDS AT under the rebuild's weight `b` ([`rebuild_weight`]; the vertex stage's,
/// before the band's morph and sink, step for step): its own place moved along its radial by its old build's offset
/// `previous_m` times `1 − b` — the old build's surface on the radial at `b = 0`, its own at `b = 1`. Every other piece
/// carries a nought offset and stands at its own place.
#[must_use]
pub fn rebuilt_own(own: DVec3, radial: DVec3, previous_m: f64, b: f64) -> DVec3 {
    own + radial * previous_m * (1.0 - b)
}

/// ★ THE OLD BUILD'S OFFSET AS A VERTEX CARRIES IT (the quarter word's two spare bytes, `ATTRIBUTE_QUARTER`'s third and
/// fourth): the IEEE half float of the offset in metres, its low byte first — 0.1 m at 300 m, the largest half (65 504 m)
/// past it. The shader reads it back with `unpack2x16float` ([`previous_of_bytes`]).
#[must_use]
pub fn previous_bytes(previous_m: f32) -> [u8; 2] {
    half_bits(previous_m).to_le_bytes()
}

/// The offset the shader reads from the quarter word's two spare bytes ([`previous_bytes`]), in metres.
#[must_use]
pub fn previous_of_bytes(bytes: [u8; 2]) -> f32 {
    half_value(u16::from_le_bytes(bytes))
}

/// IEEE binary16's bits of `x`, rounded to the nearest (ties to even): a magnitude past the largest half reads the largest
/// half (the format's own bound, never a law's), not-a-number reads nought.
fn half_bits(x: f32) -> u16 {
    if x.is_nan() {
        return 0;
    }
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    if exp < -25 {
        return sign;
    }
    // The 24-bit significand, shifted right by 13 into a normal half's 11 bits, or by more into a subnormal's.
    let significand = (bits & 0x7f_ffff) | 0x80_0000;
    let shift = 13 + (-14 - exp).max(0) as u32;
    let kept = significand >> shift;
    let rest = significand & ((1 << shift) - 1);
    let half = 1 << (shift - 1);
    let rounded = kept + u32::from((rest > half) | ((rest == half) & (kept & 1 == 1)));
    // A normal half: its exponent field plus the significand less its leading bit (a carry steps the exponent); a
    // subnormal's significand is its bits (one that rounds up to 0x400 is the least normal).
    let magnitude = if exp >= -14 {
        ((exp + 15) as u32) * 0x400 + rounded - 0x400
    } else {
        rounded
    };
    sign | magnitude.min(0x7bff) as u16
}

/// The value of IEEE binary16's bits `h`, as the shader's `unpack2x16float` reads them (finite halves only).
fn half_value(h: u16) -> f32 {
    let sign = if h & 0x8000 == 0 { 1.0 } else { -1.0 };
    let exp = i32::from((h >> 10) & 0x1f);
    let mantissa = f32::from(h & 0x3ff);
    let magnitude = if exp == 0 {
        mantissa * (2.0f32).powi(-24)
    } else {
        (1024.0 + mantissa) * (2.0f32).powi(exp - 25)
    };
    sign * magnitude
}

/// ★ THE SINK'S WEIGHT (the shaders' `sink_weight`, step for step): one for a chunk of its own ring
/// (its band sinks it as before), nought for a stand-in at its own height, and for a covered
/// stand-in its age over the ramp — so it sinks under its finer ground over half a second.
#[must_use]
pub fn sink_weight(now: u32, tag: u32, ramp: u32) -> f64 {
    let stand_in = u8::from(tag_stand_in(tag));
    let covered = u8::from(tag_covered(tag));
    f64::from(1 - stand_in) + f64::from(stand_in * covered) * ramp_age(now, tag, ramp)
}

/// ★ THE SINK'S WEIGHT OF A VERTEX over `quarter` of its chunk (the shaders' `sink_weight_at`, step for step): nought over
/// an open quarter (its finer ground not built: the chunk stands at its own height there), else [`sink_weight`].
#[must_use]
pub fn sink_weight_at(now: u32, tag: u32, ramp: u32, quarter: u8) -> f64 {
    let open = f64::from(u8::from(quarter_open(tag, quarter)));
    (1.0 - open) * sink_weight(now, tag, ramp)
}

/// ★ THE SHARE OF THE STAND-IN'S SINK a ramp starts under (the shaders' `start_share`): nought when
/// the stand-in stands at its own height ([`OWN_HEIGHT_FLAG`]), else one.
#[must_use]
pub fn start_sink_share(tag: u32) -> f64 {
    f64::from(u8::from(tag & OWN_HEIGHT_FLAG == 0))
}

/// How whole a rung is at distance `d` (the shaders' `whole`): one below its fade-out band, nought
/// past it. `row` is the band table's row, `(in_lo, sink_end, out_lo, out_hi)`.
#[must_use]
pub fn whole(row: [f32; 4], d: f64) -> f64 {
    let (lo, hi) = (f64::from(row[2]), f64::from(row[3]));
    ((hi - d) / (hi - lo)).clamp(0.0, 1.0)
}

/// How far a rung has risen from under the finer one at distance `d` (the shaders' `risen`).
#[must_use]
pub fn risen(row: [f32; 4], d: f64) -> f64 {
    let (lo, end) = (f64::from(row[0]), f64::from(row[1]));
    ((d - lo) / (end - lo)).clamp(0.0, 1.0)
}

/// One vertex as the vertex stage reads it: its own place (the eye at the origin, so `own`'s
/// length is its distance), its unit radial, its metre to the coarser surface, its rung's sink,
/// the stand-in's sink (the next coarser rung's; nought at the top rung), and its tag's two
/// stand-in words: its sink's weight ([`sink_weight`]) and the share of the stand-in's sink its
/// ramp starts under ([`start_sink_share`]) — both one for a chunk of its own ring.
#[derive(Clone, Copy, Debug)]
pub struct RampVertex {
    pub own: DVec3,
    pub radial: DVec3,
    pub morph_m: f64,
    pub sink_m: f64,
    pub stand_in_sink_m: f64,
    pub sink_weight: f64,
    pub start_share: f64,
}

impl RampVertex {
    /// The morph target: the coarser surface on the vertex's radial.
    #[must_use]
    pub fn target(&self) -> DVec3 {
        self.own + self.radial * self.morph_m
    }

    /// ★ ITS OWN DRAWN PLACE under band row `row` (the vertex stage before R1c): the morph toward
    /// the coarser surface across the fade-out band, and the sink under the finer rung across the
    /// fade-in band, at the sink's weight (nought for a stand-in at its own height).
    #[must_use]
    pub fn own_place(&self, row: [f32; 4]) -> DVec3 {
        let d = self.own.length();
        self.target().lerp(self.own, whole(row, d))
            - self.radial * self.sink_m * (1.0 - risen(row, d)) * self.sink_weight
    }

    /// ★ THE STAND-IN'S DRAWN SURFACE on this vertex's radial: the coarser surface sunk by the
    /// stand-in's sink times this rung's wholeness (which is the stand-in's `1 − risen`), at the
    /// start's share (nought over a stand-in at its own height).
    #[must_use]
    pub fn stand_in_place(&self, row: [f32; 4]) -> DVec3 {
        self.target()
            - self.radial * self.stand_in_sink_m * whole(row, self.own.length()) * self.start_share
    }

    /// ★ THE DRAWN PLACE with the ramp at weight `a`: the stand-in's surface at `a = 0`, its own
    /// place at `a = 1`, and the straight line between.
    #[must_use]
    pub fn placed(&self, row: [f32; 4], a: f64) -> DVec3 {
        self.stand_in_place(row).lerp(self.own_place(row), a)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ladder_view::{band_row, fade_bands};

    /// The home planet's ladder is 19 rungs; any rung with a coarser one serves.
    const RUNGS: u8 = 19;

    /// A band row of rung `rung` on the unbounded ladder, with the sink ramp ending at its edge.
    fn row(rung: u8) -> [f32; 4] {
        let (fade_in, fade_out) = fade_bands(rung, RUNGS);
        band_row((fade_in, fade_out), fade_in[1])
    }

    /// ★ THE WORDS' RAMP MAPPING: a rebuild reads its own footprint; a piece two rungs under its cover reads the quarter of a
    /// quarter its offset names, at a quarter of its columns; a key outside the cover's footprint, on another face, finer
    /// than itself or past fourteen rungs has none.
    #[test]
    fn the_words_ramp_maps_a_piece_into_the_older_words() {
        use crate::ladder_view::Column;
        use vd_seed::bend::Face;
        use vd_terrain::chunk::{CHUNK_EDGE, ChunkKey};
        let key = ChunkKey {
            face: Face::from_index(2).expect("a face"),
            rung: 3,
            x: 13,
            y: 6,
            z: 0,
        };
        let col = |rung: u8, x: i32, y: i32| Column {
            face: key.face,
            rung,
            x,
            y,
        };
        assert_eq!(ramp_mapping(col(3, 13, 6), key), Some(0));
        assert_eq!(ramp_place([10.5, 7.0], 0), [10.5, 7.0]);
        // Two rungs up: x 13 = 3·4 + 1, y 6 = 1·4 + 2.
        let m = ramp_mapping(col(5, 3, 1), key).expect("inside");
        assert_eq!(m, 2 | (1 << 4) | (2 << 18));
        let edge = CHUNK_EDGE as f64;
        assert_eq!(ramp_place([0.0, 0.0], m), [edge / 4.0, edge / 2.0]);
        assert_eq!(ramp_place([edge, edge], m), [edge / 2.0, 3.0 * edge / 4.0]);
        assert_eq!(ramp_mapping(col(5, 2, 1), key), None);
        assert_eq!(ramp_mapping(col(5, 3, 0), key), None);
        assert_eq!(ramp_mapping(col(2, 26, 12), key), None);
        let other = Column {
            face: Face::from_index(1).expect("a face"),
            ..col(5, 3, 1)
        };
        assert_eq!(ramp_mapping(other, key), None);
        assert_eq!(ramp_mapping(col(18, 0, 0), key), None);
        let far = ChunkKey { x: 0, y: 0, ..key };
        assert_eq!(ramp_mapping(col(17, 0, 0), far), Some(14));
    }

    /// THE CLOCK: ticks of 1/1024 s, never nought, 24 bits wrapping; the ramp is 512 ticks.
    #[test]
    fn the_clock_counts_ticks_and_never_reads_nought() {
        assert_eq!(clock_ticks(0.0), 1);
        assert_eq!(clock_ticks(-3.0), 1);
        assert_eq!(clock_ticks(2.0), 2048);
        assert_eq!(ramp_ticks(), 512);
        // 2^24 ticks later the clock reads what it read: the wrap, below the tag's quarters and flags.
        assert_eq!(clock_ticks(10.0 + 16_384.0), clock_ticks(10.0));
        assert_eq!(clock_ticks(16_383.5) & !CLOCK_MASK, 0);
    }

    /// ★ THE OPEN QUARTERS: four bits beside the clock and under the flags; setting them keeps the rest of the tag; a
    /// vertex over an open quarter stands at its own height whatever else the tag says, one over a closed quarter sinks
    /// by the tag's own weight; a finer column's quarter is its low bits.
    #[test]
    fn a_chunk_stands_at_its_own_height_over_its_open_quarters_and_sinks_elsewhere() {
        let ramp = ramp_ticks();
        let ring = landing_stamp(false, (9, RUNGS), 7_000, false, false);
        let open = with_quarters(ring, 0b0101);
        assert_eq!(tag_quarters(open), 0b0101);
        assert_eq!(with_quarters(open, 0), ring);
        assert_eq!(tag_clock(open), 7_000);
        assert!(tag_ramps(open) & !tag_stand_in(open));
        assert_eq!(with_quarters(ring, 0xFF), with_quarters(ring, 0x0F));
        assert!(quarter_open(open, 0) & quarter_open(open, 2));
        assert!(!quarter_open(open, 1) & !quarter_open(open, 3));
        assert_eq!(sink_weight_at(9_000, open, ramp, 0), 0.0);
        assert_eq!(sink_weight_at(9_000, open, ramp, 1), 1.0);
        let covered = with_quarters(covered_stamp(8_000), 0b1000);
        assert_eq!(sink_weight_at(8_256, covered, ramp, 3), 0.0);
        assert_eq!(sink_weight_at(8_256, covered, ramp, 2), 0.5);
        assert_eq!(
            (
                quarter_of(4, 6),
                quarter_of(5, 6),
                quarter_of(4, 7),
                quarter_of(-1, -3)
            ),
            (0, 1, 2, 3)
        );
    }

    /// ★ THE QUARTER A LATE CHUNK OPENS: its next rung's when that column is drawn; else up the ladder to the first drawn
    /// column, the quarter being the one its own ancestor one rung under that column lies over; the top rung's column
    /// when nothing is drawn.
    #[test]
    fn a_late_chunk_opens_the_quarter_of_the_nearest_drawn_coarser_column() {
        use crate::ladder_view::Column;
        use vd_seed::bend::Face;
        let face = Face::PosX;
        let col = |rung, x, y| Column { face, rung, x, y };
        let key = vd_terrain::chunk::ChunkKey {
            face,
            rung: 9,
            x: 13,
            y: 6,
            z: 2,
        };
        let drawn_at = |cols: &'static [(u8, i32, i32)]| {
            move |c: Column| cols.iter().any(|&(r, x, y)| col(r, x, y) == c)
        };
        // The next rung drawn: its quarter as before (x 13 odd, y 6 even).
        assert_eq!(
            opened_quarter(&drawn_at(&[(10, 6, 3), (11, 3, 1)]), key, RUNGS),
            (col(10, 6, 3), 1)
        );
        // Two rungs behind: rung 11's column, over the quarter rung 10's column (6, 3) lies in (x even, y odd).
        assert_eq!(
            opened_quarter(&drawn_at(&[(11, 3, 1)]), key, RUNGS),
            (col(11, 3, 1), 2)
        );
        // Three rungs behind: rung 12's column (1, 0), over rung 11's (3, 1) — x odd, y odd.
        assert_eq!(
            opened_quarter(&drawn_at(&[(12, 1, 0)]), key, RUNGS),
            (col(12, 1, 0), 3)
        );
        // Nothing drawn: the top rung's column.
        let (top, _) = opened_quarter(&drawn_at(&[]), key, RUNGS);
        assert_eq!(top.rung, RUNGS - 1);
        assert_eq!(
            (top.x, top.y),
            (13 >> (RUNGS - 1 - 9), 6 >> (RUNGS - 1 - 9))
        );
        // A chunk of the rung under the top: the top's column, drawn or not.
        let under_top = vd_terrain::chunk::ChunkKey {
            rung: RUNGS - 2,
            ..key
        };
        assert_eq!(
            opened_quarter(&drawn_at(&[]), under_top, RUNGS).0.rung,
            RUNGS - 1
        );
    }

    /// ★ THE COVER OVER A KEY (B373): none where nothing coarser is drawn, nor at the top rung; else the nearest drawn
    /// coarser column — a drawn column of the key's own rung or a finer one is no cover.
    #[test]
    fn the_cover_is_the_nearest_drawn_coarser_column_and_none_where_nothing_is_drawn() {
        use crate::ladder_view::Column;
        use vd_seed::bend::Face;
        let face = Face::PosX;
        let col = |rung, x, y| Column { face, rung, x, y };
        let key = vd_terrain::chunk::ChunkKey {
            face,
            rung: 9,
            x: 13,
            y: 6,
            z: 2,
        };
        let drawn_at = |cols: &'static [(u8, i32, i32)]| {
            move |c: Column| cols.iter().any(|&(r, x, y)| col(r, x, y) == c)
        };
        assert_eq!(covering_column(&drawn_at(&[]), key, RUNGS), None);
        assert_eq!(
            covering_column(&drawn_at(&[(9, 13, 6), (8, 26, 12)]), key, RUNGS),
            None
        );
        assert_eq!(
            covering_column(&drawn_at(&[(10, 6, 3), (12, 1, 0)]), key, RUNGS),
            Some(col(10, 6, 3))
        );
        assert_eq!(
            covering_column(&drawn_at(&[(12, 1, 0)]), key, RUNGS),
            Some(col(12, 1, 0))
        );
        // A sibling's column at the next rung covers nothing here.
        assert_eq!(covering_column(&drawn_at(&[(10, 7, 3)]), key, RUNGS), None);
        // The top rung's own column covers every key under it; a top-rung key has no cover.
        let top = col(RUNGS - 1, 13 >> (RUNGS - 1 - 9), 6 >> (RUNGS - 1 - 9));
        let all = move |c: Column| c == top;
        assert_eq!(covering_column(&all, key, RUNGS), Some(top));
        let top_key = vd_terrain::chunk::ChunkKey {
            rung: RUNGS - 1,
            x: top.x,
            y: top.y,
            ..key
        };
        assert_eq!(covering_column(&all, top_key, RUNGS), None);
    }

    /// ★ A COMPLETE COVER (B373): a slice that draws, and every slice in the picture, on its final ground and no covered
    /// stand-in; nothing held is no cover.
    #[test]
    fn a_cover_is_complete_only_when_every_slice_is_shown_on_its_final_ground() {
        let shown = CoverSlice {
            draws: true,
            tag: landing_stamp(false, (10, RUNGS), 7_000, false, false),
            ..CoverSlice::default()
        };
        let empty = CoverSlice {
            draws: false,
            ..shown
        };
        assert!(cover_complete(&[shown]));
        assert!(cover_complete(&[empty, shown]));
        assert!(!cover_complete(&[]));
        assert!(!cover_complete(&[empty]));
        let incomplete = CoverSlice {
            incomplete: true,
            ..shown
        };
        assert!(!cover_complete(&[shown, incomplete]));
        let held = CoverSlice {
            held: true,
            ..shown
        };
        assert!(!cover_complete(&[shown, held]));
        let sinking = CoverSlice {
            tag: covered_stamp(7_000),
            ..shown
        };
        assert!(!cover_complete(&[sinking]));
        // An uncovered stand-in at its own height is ground like any other.
        let standing = CoverSlice {
            tag: landing_stamp(false, (10, RUNGS), 7_000, true, true),
            ..shown
        };
        assert!(cover_complete(&[standing]));
    }

    /// ★ THE HOLD (B373): an incomplete wanted piece, after the login, not shown, not under the eye, over a complete cover is
    /// held; take away any one of those and it is drawn as before — an empty place (no cover) and an incomplete cover
    /// included.
    #[test]
    fn an_incomplete_piece_is_held_only_over_a_complete_cover_after_the_login() {
        let held = Landing {
            incomplete: true,
            wanted: true,
            stand_in: false,
            settled: true,
            shown: false,
            under_eye: false,
        };
        assert!(holds_back(held, Some(true)));
        assert!(!holds_back(held, Some(false)));
        assert!(!holds_back(held, None));
        let variants = [
            Landing {
                incomplete: false,
                ..held
            },
            Landing {
                wanted: false,
                ..held
            },
            Landing {
                stand_in: true,
                ..held
            },
            Landing {
                settled: false,
                ..held
            },
            Landing {
                shown: true,
                ..held
            },
            Landing {
                under_eye: true,
                ..held
            },
        ];
        for landing in variants {
            assert!(!holds_back(landing, Some(true)), "{landing:?}");
        }
    }

    /// ★ THE QUARTERS OVER THE EYE (B373): at each rung the eye stands low under, the eye's column and the quarter its finer
    /// column lies over; closing them keeps every other bit and every other column's; an eye high over the ground closes
    /// nothing; rung nought has no quarter.
    #[test]
    fn the_quarter_over_a_low_eye_closes_and_every_other_bit_stays() {
        use crate::ladder_view::Column;
        use vd_seed::bend::Face;
        let face = Face::PosX;
        let col = |rung, x, y| Column { face, rung, x, y };
        // The eye's columns from rung 0 up: (13, 6) → (6, 3) → (3, 1) → (1, 0).
        let under = [col(0, 13, 6), col(1, 6, 3), col(2, 3, 1), col(3, 1, 0)];
        let high = [false; 4];
        assert!(eye_quarters(&under, &high).is_empty());
        // Low under rungs 2 and 3 alone: rung 2's column over rung 1's (6, 3) — x even, y odd; rung 3's over (3, 1).
        let low = [true, false, true, true];
        let eye = eye_quarters(&under, &low);
        assert_eq!(eye, vec![(col(2, 3, 1), 2), (col(3, 1, 0), 3)]);
        assert_eq!(eye_closed(col(2, 3, 1), 0b1111, &eye), 0b1011);
        assert_eq!(eye_closed(col(2, 3, 1), 0b0001, &eye), 0b0001);
        assert_eq!(eye_closed(col(3, 1, 0), 0b1000, &eye), 0);
        // Another column, or the eye high: nothing changes.
        assert_eq!(eye_closed(col(2, 2, 1), 0b1111, &eye), 0b1111);
        assert_eq!(
            eye_closed(col(2, 3, 1), 0b1111, &eye_quarters(&under, &high)),
            0b1111
        );
        // A ladder of one rung has no quarter.
        assert!(eye_quarters(&under[..1], &[true]).is_empty());
    }

    /// ★ THE STAND-IN'S WORDS (2026-09-30): a chunk of its own ring sinks at weight one and starts
    /// its ramp under the whole stand-in's sink; a stand-in stands at its own height (weight nought)
    /// until covered, then sinks over the ramp; a chunk landing on a stand-in at its own height
    /// starts under none of its sink. The flags leave the clock alone.
    #[test]
    fn a_stand_in_stands_at_its_own_height_until_covered_then_sinks_over_the_ramp() {
        let ramp = ramp_ticks();
        let ring = landing_stamp(false, (9, RUNGS), 7_000, false, false);
        assert_eq!(ring, arrival_stamp(false, 9, RUNGS, 7_000));
        assert_eq!(
            (sink_weight(9_000, ring, ramp), start_sink_share(ring)),
            (1.0, 1.0)
        );
        let stand_in = landing_stamp(false, (9, RUNGS), 7_000, true, true);
        assert_eq!(tag_clock(stand_in), 7_000);
        assert!(tag_stand_in(stand_in) & !tag_covered(stand_in) & tag_ramps(stand_in));
        assert_eq!(sink_weight(9_000, stand_in, ramp), 0.0);
        assert_eq!(start_sink_share(stand_in), 0.0);
        let covered = covered_stamp(8_000);
        assert!(tag_covered(covered) & tag_stand_in(covered) & !tag_ramps(covered));
        assert_eq!(ramp_weight(8_000, covered, ramp), 1.0);
        assert_eq!(sink_weight(8_000, covered, ramp), 0.0);
        assert_eq!(sink_weight(8_256, covered, ramp), 0.5);
        assert_eq!(sink_weight(9_000, covered, ramp), 1.0);
        assert_eq!(covered_stamp(CLOCK_MASK + 5) & CLOCK_MASK, 4);
    }

    /// ★ OVER A STAND-IN AT ITS OWN HEIGHT the ramp starts on the coarser surface itself; a stand-in's
    /// own place is its surface unsunk, and a covered one's at half its ramp is half sunk.
    #[test]
    fn a_ramp_over_an_own_height_stand_in_starts_on_the_coarser_surface() {
        let fine = row(9);
        let lo = f64::from(fine[2]);
        let radial = DVec3::new(0.3, -0.4, 0.866_025_403_784_438_6).normalize();
        let side = radial.cross(DVec3::Z).normalize();
        // Deep inside the finer ring (a stand-in's ground): wholly this rung, wholly sunk by band.
        let own = side * (lo * 0.25);
        let v = RampVertex {
            own,
            radial,
            morph_m: 25.0,
            sink_m: 40.0,
            stand_in_sink_m: 90.0,
            sink_weight: 0.0,
            start_share: 0.0,
        };
        assert_eq!(
            (whole(fine, own.length()), risen(fine, own.length())),
            (1.0, 0.0)
        );
        assert!((v.placed(fine, 0.0) - v.target()).length() < 1e-9);
        assert!((v.own_place(fine) - own).length() < 1e-9);
        let half = RampVertex {
            sink_weight: 0.5,
            ..v
        };
        assert!((v.own_place(fine) - half.own_place(fine) - radial * 20.0).length() < 1e-9);
    }

    /// ★ THE WEIGHT: a whole chunk reads one at once (any clock, or an untagged nought); a ramping
    /// chunk reads nought at its clock, a half at half the ramp, one at its end and after; and
    /// across the clock's wrap the same.
    #[test]
    fn the_ramp_weight_runs_from_nought_to_one_over_the_ramp_and_across_the_wrap() {
        let ramp = ramp_ticks();
        let t = |clock: u32| RAMP_FLAG | clock;
        assert_eq!(ramp_weight(5_000, 0, ramp), 1.0);
        assert_eq!(ramp_weight(5_000, 4_990, ramp), 1.0);
        assert_eq!(ramp_weight(5_000, t(5_000), ramp), 0.0);
        assert_eq!(ramp_weight(5_256, t(5_000), ramp), 0.5);
        assert_eq!(ramp_weight(5_512, t(5_000), ramp), 1.0);
        assert_eq!(ramp_weight(9_000, t(5_000), ramp), 1.0);
        // Stamped 100 ticks before the wrap, read 156 ticks after it: 256 ticks old.
        assert_eq!(ramp_weight(156, t(CLOCK_MASK - 99), ramp), 0.5);
        // A ramp of nought ticks is a ramp of one: no division by nought.
        assert_eq!(ramp_weight(5_001, t(5_000), 0), 1.0);
    }

    /// ★ THE TWO RUNGS' BANDS ARE ONE BAND: rung L's wholeness IS the stand-in's `1 − risen`
    /// at every distance, so the start this module states is the surface the stand-in draws.
    #[test]
    fn a_rungs_wholeness_is_its_stand_ins_unrisen_share_at_every_distance() {
        for rung in [0u8, 3, 9, 13] {
            let (fine, coarse) = (row(rung), row(rung + 1));
            let (lo, hi) = (f64::from(fine[2]), f64::from(fine[3]));
            let mut k = 0;
            while k <= 40 {
                let d = lo - 0.25 * (hi - lo) + f64::from(k) * 0.0375 * (hi - lo);
                let gap = whole(fine, d) - (1.0 - risen(coarse, d));
                assert!(gap.abs() < 1e-9, "rung {rung} at {d} m: {gap}");
                k += 1;
            }
        }
    }

    /// ★ THE RAMP STARTS ON THE STAND-IN AND ENDS ON ITS OWN PLACE — and THE CONTROL: with no ramp
    /// the arrival frame moves the vertex by `w · (s_{L+1} − m)`, the pop the ramp spreads over
    /// half a second.
    #[test]
    fn the_ramp_starts_on_the_stand_ins_surface_and_ends_on_its_own_place() {
        let rung = 9u8;
        let fine = row(rung);
        let coarse = row(rung + 1);
        let (lo, hi) = (f64::from(fine[2]), f64::from(fine[3]));
        let radial = DVec3::new(0.3, -0.4, 0.866_025_403_784_438_6).normalize();
        let side = radial.cross(DVec3::Z).normalize();
        let (s_fine, s_coarse, m) = (40.0, 90.0, 25.0);
        // A vertex 30 % into its fade-out band, along a line of sight across its radial.
        let d = lo + 0.3 * (hi - lo);
        let own = side * d;
        let v = RampVertex {
            own,
            radial,
            morph_m: m,
            sink_m: s_fine,
            stand_in_sink_m: s_coarse,
            sink_weight: 1.0,
            start_share: 1.0,
        };
        let w = whole(fine, own.length());
        assert!((w - 0.7).abs() < 1e-9, "{w}");
        // At a = 0: the stand-in's own placing of the coarser surface on this radial.
        let stand_in = v.target() - radial * s_coarse * (1.0 - risen(coarse, own.length()));
        assert!((v.placed(fine, 0.0) - stand_in).length() < 1e-6);
        // At a = 1: the vertex's own place, as before R1c.
        assert!((v.placed(fine, 1.0) - v.own_place(fine)).length() < 1e-9);
        // Between, the straight line: a half is the midpoint.
        let mid = v.placed(fine, 0.5);
        assert!((mid - (stand_in + v.own_place(fine)) * 0.5).length() < 1e-6);
        // THE CONTROL: the one-frame step without a ramp, along the radial, is w · (s_{L+1} − m).
        let step = (v.own_place(fine) - stand_in).dot(radial);
        assert!((step - w * (s_coarse - m)).abs() < 1e-6, "{step}");
        assert!(step > 0.0, "the arrival is a rise");
    }

    /// ★ WHO RAMPS: a chunk that lands for a key not drawn ramps; a rebuilt key and a chunk of the
    /// top rung (no stand-in) enter whole — and every one of them states the clock it appeared at.
    #[test]
    fn a_landing_chunk_ramps_unless_it_was_drawn_or_is_the_top_rung() {
        assert_eq!(arrival_stamp(false, 9, RUNGS, 7_000), RAMP_FLAG | 7_000);
        assert_eq!(arrival_stamp(false, 0, RUNGS, 7_000), RAMP_FLAG | 7_000);
        assert_eq!(arrival_stamp(true, 9, RUNGS, 7_000), 7_000);
        assert_eq!(arrival_stamp(false, RUNGS - 1, RUNGS, 7_000), 7_000);
        assert_eq!(arrival_stamp(true, RUNGS - 1, RUNGS, 7_000), 7_000);
        // A whole tag reads whole at once.
        assert_eq!(
            ramp_weight(7_000, arrival_stamp(true, 9, RUNGS, 7_000), ramp_ticks()),
            1.0
        );
        assert!(tag_ramps(arrival_stamp(false, 9, RUNGS, 7_000)));
        assert!(!tag_ramps(arrival_stamp(true, 9, RUNGS, 7_000)));
    }

    /// ★ NEW IN ITS FRAME: a landing chunk and a rebuilt one are both new at the clock they appeared
    /// at, and at no other; an untagged mesh is never new (the clock never reads nought).
    #[test]
    fn every_chunk_is_new_at_the_clock_it_appeared_at_and_at_no_other() {
        for tag in [
            arrival_stamp(false, 9, RUNGS, 7_000),
            arrival_stamp(true, 9, RUNGS, 7_000),
        ] {
            assert_eq!(tag_clock(tag), 7_000);
            assert!(appeared_at(tag, 7_000));
            assert!(!appeared_at(tag, 7_017));
        }
        assert!(!appeared_at(0, clock_ticks(0.0)));
    }

    /// ★ A REBUILT PIECE'S TAG (2026-12-12): its mark is a pair no other tag carries — never a stand-in, never covered, never a
    /// ramp from a stand-in — so a stand-in's and an arrival's words read as before; its weight runs from nought at its landing
    /// to one over the ramp, one for every other tag; its sink is its own ring's.
    #[test]
    fn a_rebuilt_piece_is_marked_apart_and_weighs_its_age() {
        let ramp = ramp_ticks();
        let rebuilt = rebuilt_stamp(7_000);
        assert_eq!(tag_clock(rebuilt), 7_000);
        assert!(tag_rebuilt(rebuilt));
        assert!(!(tag_covered(rebuilt) | tag_stand_in(rebuilt) | tag_ramps(rebuilt)));
        assert_eq!(sink_weight(7_000, rebuilt, ramp), 1.0);
        assert_eq!(ramp_weight(7_000, rebuilt, ramp), 1.0);
        assert_eq!(start_sink_share(rebuilt), 1.0);
        assert_eq!(rebuild_weight(7_000, rebuilt, ramp), 0.0);
        assert_eq!(rebuild_weight(7_000 + ramp / 2, rebuilt, ramp), 0.5);
        assert_eq!(rebuild_weight(7_000 + 3 * ramp, rebuilt, ramp), 1.0);
        // A covered stand-in is covered, never rebuilt; every landing stamp is neither.
        let covered = covered_stamp(7_000);
        assert!(tag_covered(covered) & !tag_rebuilt(covered));
        assert_eq!(rebuild_weight(7_000, covered, ramp), 1.0);
        for drawn in [false, true] {
            for own in [false, true] {
                for stand_in in [false, true] {
                    let tag = landing_stamp(drawn, (9, RUNGS), 7_000, own, stand_in);
                    assert!(!tag_rebuilt(tag) & !tag_covered(tag));
                    assert_eq!(rebuild_weight(7_000, tag, ramp), 1.0);
                }
            }
        }
        // Its open quarters leave the mark alone.
        let quartered = with_quarters(rebuilt, 0b0101);
        assert!(tag_rebuilt(quartered) & quarter_open(quartered, 2));
        // A covered cover slice is sinking away; a rebuilt one stands complete.
        let slice = |tag: u32| CoverSlice {
            draws: true,
            incomplete: false,
            held: false,
            tag,
        };
        assert!(!cover_complete(&[slice(covered)]));
        assert!(cover_complete(&[slice(rebuilt)]));
    }

    /// ★ A REBUILT VERTEX STANDS ON ITS OLD BUILD'S SURFACE AT FIRST: its own place moved by the old offset along its radial,
    /// the straight line to its own place over the ramp; a nought offset stands at its own place throughout.
    #[test]
    fn a_rebuilt_vertex_rises_from_its_old_surface() {
        let own = DVec3::new(10.0, 6_400_000.0, -3.0);
        let radial = own.normalize();
        let start = rebuilt_own(own, radial, -42.5, 0.0);
        assert!((start - (own - radial * 42.5)).length() < 1e-9);
        let mid = rebuilt_own(own, radial, -42.5, 0.5);
        assert!((mid - (start + own) * 0.5).length() < 1e-6);
        assert_eq!(rebuilt_own(own, radial, -42.5, 1.0), own);
        assert_eq!(rebuilt_own(own, radial, 0.0, 0.0), own);
    }

    /// ★ THE OLD OFFSET'S HALF FLOAT: IEEE binary16's known bits, the nearest half (ties to even) within half its step, the
    /// largest half past it, nought for nought and not-a-number; the shader's read gives the half back.
    #[test]
    fn the_old_offset_rides_two_bytes_as_a_half() {
        let bits = |x: f32| u16::from_le_bytes(previous_bytes(x));
        assert_eq!(bits(1.0), 0x3c00);
        assert_eq!(bits(-2.0), 0xc000);
        assert_eq!(bits(0.5), 0x3800);
        assert_eq!(bits(65_504.0), 0x7bff);
        assert_eq!(bits(1.0e6), 0x7bff);
        assert_eq!(bits(-1.0e6), 0xfbff);
        assert_eq!(bits(0.0), 0);
        assert_eq!(bits(f32::NAN), 0);
        assert_eq!(bits((2.0f32).powi(-14)), 0x0400);
        assert_eq!(bits((2.0f32).powi(-24)), 0x0001);
        assert_eq!(bits((2.0f32).powi(-25)), 0x0000);
        // 1 + 2^-11 lies halfway between 1 and 1 + 2^-10: ties to the even one; a touch more rounds up.
        assert_eq!(bits(1.0 + (2.0f32).powi(-11)), 0x3c00);
        assert_eq!(bits(1.0 + 3.0 * (2.0f32).powi(-11)), 0x3c02);
        assert_eq!(bits(2047.5), 0x6800);
        for x in [
            0.013_f32, -0.75, 3.3, -42.5, 131.17, -300.4, 1_234.5, -9_876.0, 40_000.0,
        ] {
            let back = previous_of_bytes(previous_bytes(x));
            let step = (2.0f32).powi((x.abs().log2().floor() as i32) - 10);
            assert!((back - x).abs() <= 0.5 * step, "{x} → {back} (step {step})");
            assert_eq!(previous_bytes(back), previous_bytes(x));
        }
        assert_eq!(previous_of_bytes([0, 0]), 0.0);
    }
}
