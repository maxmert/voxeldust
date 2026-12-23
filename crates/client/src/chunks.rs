//! ★ THE CHUNK LANE (the voxel foundation, slice 7; ruling V12 S7-3..S7-6) — what the client LIBRARY
//! hands an engine for a seed-shaped realm, and what it keeps.
//!
//! **What it keeps:** the recipe (`vd-terrain`, the same crate the server links — SL10 clause 2),
//! the body per realm (built from the realm's SURFACE statement: the seed in its frame and its look
//! shell's radius), the extractor, the worker seam, and every number that decides what is drawn.
//!
//! **What the engine gets:** three verbs and one data type.
//!
//! ```text
//!   request(realm, key, rung)      the engine asks; the lane queues the work on its workers
//!   poll(max) -> Vec<ChunkReady>   the engine harvests finished chunks, at most `max` per call
//!   release(realm, key)            the engine drops a chunk; the lane frees it
//!
//!   ChunkGeometry { key, rung, origin_m, vertices (f32, relative to origin_m), normals, triangles }
//! ```
//!
//! **The floating origin.** The extractor's positions are body-frame metres in `f64` (3 351 000 m
//! from the home planet's centre). A 32-bit float has about seven digits, so those numbers would lose
//! their millimetres. The lane subtracts the chunk's own ORIGIN (the centre of its middle cell) in
//! `f64` and hands the engine the differences, which are at most a chunk wide. The engine places the
//! chunk at `row placement ⊕ origin`, reduced against the eye before the last narrowing — the pattern
//! the realm boxes use.
//!
//! **Normals are style** (ruling S6-5): derived here from the triangles, area-weighted per vertex and
//! normalised — a smooth look. They never move a vertex.
//!
//! **Every rung at once** (slice 8 step 2): the ladder view (`ladder_view`) names the chunks of every
//! ring out to the horizon, coarsest first, and the lane serves them all. The one-rung refusal of
//! slice 7 (`D-TERRAIN-3`) is gone with its flag.
//!
//! **The worker seam.** [`ChunkWorkers`] is one trait with two methods: submit a job, drain finished
//! jobs. The Tier-A tests drive [`InlineWorkers`], which runs a job on the calling thread, so every
//! branch of the lane is covered without a thread; the shipped binary installs a threaded
//! implementation behind the same trait.
//!
//! **Example.** A pilot's client receives the home planet's row with its surface statement. The lane
//! builds the body from the seed, the engine asks for the 25 columns around the hull at rung 0, the
//! workers generate and extract them, and the engine harvests them a few per frame and draws them as
//! children of the planet's row. The planet's shard drew nothing.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

use vd_core::geometry::Boundary;
use vd_core::glam::DVec3;
use vd_core::look::SurfaceStmt;
use vd_core::pose::{FrameRef, RealmId};
use vd_terrain::BodyDefinition;
use vd_terrain::artifact::ZField;
use vd_terrain::chunk::{CHUNK_EDGE, ChunkKey};
use vd_terrain::extract::{extract, extract_all_edges};
use vd_terrain::lattice::sample_box_in;
use vd_terrain::position::vertex_position_m;

use crate::artifact_book::{ArtifactCache, FieldPick, SharedField};

/// HOW FAR A RUNG SINKS under the next finer one (slice 8 step 3): the recipe's own bound on the
/// gap between the two fields (the octaves the coarser rung drops) plus a cell of each rung for
/// the extractor's own placement, which lies within a vertex's group. Under that, the coarser
/// mesh is certainly below the finer one; zero at rung 0, which is under nothing.
///
/// ★ SINCE THE CAP-ROCK BENCH (slice 8a stage 4) the difference of the two dropped bounds IS the
/// body's own handover step (`vd_terrain::BodyDefinition::step_bound`), which carries the terrace's
/// Lipschitz word and the fade's own step as well as the dropped octaves. The bench amplifies every
/// variation under it, so a sink sized on the octaves alone would be short and a coarse mesh would
/// show through a finer one at a fade edge.
#[must_use]
pub fn sink_m(body: &BodyDefinition, rung: u8) -> f64 {
    if rung == 0 {
        return 0.0;
    }
    let finer = rung - 1;
    body.dropped_bound_m(rung) - body.dropped_bound_m(finer)
        + f64::from(vd_seed::ladder::cell_m(rung))
        + f64::from(vd_seed::ladder::cell_m(finer))
}

/// ★ THE STAND-IN'S SINK for a chunk of `rung` (slice R1c): the sink of the rung that stands in
/// for it while it is late — the next coarser one — or nought at the top rung, which has none and
/// enters whole ([`crate::arrival::arrival_stamp`]).
#[must_use]
pub fn stand_in_sink_m(body: &BodyDefinition, rung: u8) -> f64 {
    let top = body.ladder().rungs.saturating_sub(1);
    let has = u8::from(rung < top);
    f64::from(has) * sink_m(body, rung.saturating_add(1).min(top))
}

/// A finished chunk: integer vertices turned into floats around a floating origin.
#[derive(Clone, Debug, PartialEq)]
pub struct ChunkGeometry {
    pub key: ChunkKey,
    /// The chunk's own origin in the realm's frame, in metres: the centre of its middle cell.
    pub origin_m: [f64; 3],
    /// THE MORPH TARGETS (slice 8 step 3), PACKED (step 5, ruling V16): where each vertex stands on
    /// the NEXT COARSER rung's MESH along its own radial ([`ParentMesh`]), as ONE signed metre
    /// along that radial from the vertex — the target lies on the radial by construction (a
    /// radial hit, or the coarser field in the same direction), so the target is `vertex + radial
    /// × morph_m` ([`ChunkGeometry::morph_target`]), exact to float rounding, at a third of the
    /// bytes. The crossfade slides a vertex from its own position to the target across the rung's
    /// band, so the finer surface becomes the coarser before it is dropped: at the band's far edge
    /// the finer vertices lie on the coarser triangles. At the top rung every value is zero.
    pub morph_m: Vec<f32>,
    /// How many SURFACE vertices (within the sink bound of the coarser field) had no parent
    /// triangle on their radial within that bound and read the field instead — a diagnosis
    /// count the stamp carries and the picture gate bounds (MEASURED near zero). A cave's own
    /// vertex, far under the field, reads the field by nature and is not counted.
    pub morph_fallbacks: u32,
    /// How many vertices stand on or past the face's edge and read the field by rule (the
    /// parents are one face's; both faces read the field for the vertex they share).
    pub morph_seam: u32,
    /// THE SINK (slice 8 step 3), PACKED (step 5): [`sink_m`] of the chunk's rung, in metres along
    /// every vertex's radial — ONE number per chunk, the shader's uniform; a vertex's sink vector
    /// is `radial × sink_m` ([`ChunkGeometry::sink_of`]). How far the chunk drops under the next
    /// finer rung's surface nearer than the finer rung's fade-out edge, so a coarser surface never
    /// shows through a finer one (the dropped octaves cut both ways) and the two are continuous
    /// at the edge, where the finer stands on the coarser. A rung-0 chunk sinks nowhere.
    pub sink_m: f32,
    /// ★ THE STAND-IN'S SINK (the far-water design §10, slice R1c): the next coarser rung's sink,
    /// nought at the top rung — where the arrival ramp starts a late chunk
    /// ([`crate::arrival`]), so the chunk's boxes hold that start too.
    pub stand_in_sink_m: f32,
    /// Vertices in metres, relative to `origin_m`.
    pub vertices: Vec<[f32; 3]>,
    /// Per-vertex unit normals, derived from the triangles (style, never shape).
    pub normals: Vec<[f32; 3]>,
    /// THE PACKED NORMAL of each vertex (ruling V18): `oct_encode` of `normals`, built by the
    /// worker — the harvest loop is the main thread's, and the encoder's four candidates a vertex
    /// do not belong there (refutation N-2, the same rule as the bounds, P-8). The engine chooses
    /// by rung which form a mesh carries.
    pub packed_normals: Vec<[i16; 2]>,
    /// THE MORPH NORMAL of each vertex (D-TERRAIN-5 item 20): the shade the next coarser rung
    /// draws where this vertex's morph target lies — the parent's smooth normal at the radial's
    /// hit — packed like `packed_normals`; the vertex's own normal where no parent triangle is on
    /// its radial (the field's own, the top rung's, a cave's). The shader blends it with the own
    /// normal across the fade-out band as it blends the positions, so the shade hands over with
    /// the shape. MEASURED without it (§22.2): at 240 m/s 13 % of the pixels at the rung 1→2
    /// handover stepped by up to 48 levels in one frame.
    pub morph_normals: Vec<[i16; 2]>,
    /// THE RADIAL of each vertex (step 5): its unit direction from the body's centre in the
    /// realm's frame, narrowed once to `f32` — the shader needs no centre of the body (MEASURED
    /// with a centre uniform instead: a moving eye rewrote every material and the engine
    /// re-prepared them, 41 → 18 frames a second at 240 m/s). Four signed 16-bit quanta were
    /// MEASURED too: 4 bytes fewer a vertex, and on the hill picture 5 pixels of 701 472 fell on
    /// the neighbouring triangle at a crease (up to 19 of 255 levels) — a change of the picture,
    /// which ruling V16 refuses; the owner holds that option with its numbers.
    pub radials: Vec<[f32; 3]>,
    /// ★ THE SURFACE OF EACH VERTEX (ruling B75 item 4; [`crate::surface::vertex_rock`]): the bare rock's share in 1/255
    /// at the vertex's own slope, then at its morph target's (the parent's shade there), then two spare bytes. The shader
    /// blends the two across the fade-out band as it blends the shade, so the rock hands over with the shape.
    pub surface: Vec<[u8; 4]>,
    /// ★ THE HEIGHT OF EACH VERTEX over the ladder radius, metres (ruling B75 item 4): what the drawing holds against the
    /// realm's snow line; its morph target stands `morph_m` higher along the same radial.
    pub heights: Vec<f32>,
    /// ★ THE QUARTER OF EACH VERTEX in the chunk's footprint (the speed work, 2026-10-22; [`crate::arrival::QUARTERS_SHIFT`]):
    /// `qx + 2·qy`, which finer column the vertex stands over — the shader holds the vertex at its own height while the
    /// tag says that quarter's finer ground is not built.
    pub quarters: Vec<u8>,
    /// ★ THE DETAIL MAP'S PLACE OF EACH VERTEX (ruling B124, [`crate::detail`]): the vertex's two face-axis coordinates in
    /// the extractor's quanta (1/256 of a cell) past the halo's first column, `v + 256` — where the shader samples the
    /// piece's map. Empty for a piece with no map.
    pub detail_uv: Vec<[u16; 2]>,
    /// ★ THE PIECE'S DETAIL MAP (ruling B124): its footprint's, shared by the pieces stacked over it; `None` at rung
    /// nought, without a ground surface, or where the own level's columns are not held (the vertices' own shade then).
    pub detail: Option<Arc<crate::detail::DetailMap>>,
    /// The extractor's triangles, unchanged.
    pub triangles: Vec<[u32; 3]>,
    /// Where the skirt vertices begin: every vertex before this index stands on the surface (one
    /// per surface cell, the extractor's own), every one from it hangs under an edge. The far-rung
    /// splat (D8-8's measurement) draws the surface ones only.
    pub skirt_start: u32,
    /// ★ THE FIELD THE CHUNK WAS BUILT ON (the coast flight's hole instrument, 2026-09-20): the
    /// pyramid level it read (zero for the rows, the tiles), or [`NO_FIELD`] for the recipe's own
    /// relief or a box sampled elsewhere (the card).
    pub field_level: u32,
    /// ★ THE ARTIFACT THE CHUNK WAS BUILT ON (the coast flight's stale builds, 2026-09-20): the
    /// head's digest with the late records landed under it ([`ArtifactCache::stamp`]), or `None` for
    /// the recipe's own relief. The lane refuses a chunk built on another than it holds for the realm
    /// when the chunk lands.
    pub built_on: Option<crate::artifact_book::ArtifactStamp>,
    /// ★ BUILT ON THE ROUGH GROUND (ruling B86 item 7, the safety net): the chunk, or a parent its morph read, stood on
    /// the field under the fine ground because a fine tile had not landed. The lane builds it again once every tile
    /// it and its parents read is here ([`ChunkLane::upgradable`]).
    pub rough: bool,
    /// ★ BUILT ON THE 128 m GROUND UNDER THE 16 m LEVEL (ruling B95): the chunk, or a parent its morph read, stood on the
    /// 128 m ground because a 16 m tile had not landed. Built again once they land; never a reason for the login's
    /// loading screen to wait.
    pub coarse: bool,
    /// ★ ITS OWN GROUND ON THE 128 m VIEW (B373, the owner: "Only when complete"): the piece's own field stood on the 128 m
    /// ground because a 16 m tile it reads had not landed — never its detail map's start or a parent mesh's ground alone,
    /// which [`ChunkGeometry::coarse`] gathers too. With [`ChunkGeometry::rough`], what makes a piece incomplete
    /// ([`ChunkGeometry::incomplete`]): the drawing never lets such a piece cover a complete coarser one.
    pub coarse_ground: bool,
    /// ★ THE CANOPY PLANES IT WAITS FOR (ruling B379, `crate::canopy_ahead`): the 16 m tiles whose canopy planes its material words
    /// found missing (read by the 128 m level's law) or made before a neighbour landed; the lane builds it again once they are
    /// made ([`ChunkLane::upgradable`]). Never a reason for the login's loading screen to wait, nor an incomplete piece. Empty
    /// for a piece that read every plane it needed.
    pub canopy_wait: Vec<crate::canopy_ahead::PlaneKey>,
    /// ★ THE GROUND ITS OWN FIELD STOOD ON (the rungs' blending in time, 2026-12-12): the rough view (a fine tile it reads had
    /// not landed) or the coarse one (a 16 m tile had not), `None` on the whole ground. Its rebuild on a finer ground rises from
    /// the surface that view gives it ([`ChunkJob::before`], [`ChunkGeometry::previous_m`]).
    pub own_ground: Option<OldGround>,
    /// ★ THE OLD BUILD'S OFFSET AT EACH VERTEX (the rungs' blending in time, 2026-12-12; the owner: "Let's try"): for a rebuild of
    /// a key drawn on a coarser ground ([`ChunkJob::before`]), where each vertex's radial meets the surface that old build drew,
    /// as metres along the radial from the vertex ([`old_offsets`]) — the rebuild rises from there over the ramp
    /// (`crate::arrival::rebuilt_own`). Empty for every other build.
    pub previous_m: Vec<f32>,
    /// THE BOX that holds every vertex, its morph target and its sunk position — wherever the
    /// vertex stage can put a vertex, so the engine culls by it. Built by the worker (refutation
    /// P-8: on the main thread it cost two square roots a vertex in the harvest loop). Zero for an
    /// empty geometry.
    pub bounds: ([f32; 3], [f32; 3]),
    /// ★ THE SEA'S SHEET on this chunk's own ground triangles (rulings B105 Q10, B106; slice S1): empty on a dry chunk.
    pub sea: SeaSheet,
    /// ★ BUILT BEFORE THE COAST MASK LANDED (slice S1): a chunk of a body with a sea built while its realm's coast mask
    /// was still on its way holds no sea; the lane builds it again once the mask is here ([`ChunkLane::upgradable`]). ★ AND
    /// ITS PLANTS (ruling B220): a piece whose material words were built before the climate record waits for it the same way.
    pub dry: bool,
    /// ★ BUILT ON A FAR LEVEL BEFORE THE FAR LAKES LANDED (ruling B116 part 2): its lakes stand by the 8 km world; the lane
    /// builds it again once the realm's far lake list is folded in ([`ChunkLane::upgradable`]).
    pub far: bool,
    /// ★ THINNED, or nothing to thin (ruling B127, `crate::thin`): a piece built without it waits for the builders' idle
    /// time to be built again thinned.
    pub thinned: bool,
    /// ★ THE FLOOR UNDER THE WATER (ruling B331's V3a, `crate::under_water`): on a piece of the rungs within the water's own
    /// visibility whose box holds water, the box's own GROUND (no top) with every ground word, kept to the triangles with a
    /// vertex under the water — the floor an eye under the water sees, which the top never draws. `None` elsewhere.
    pub floor: Option<Box<ChunkGeometry>>,
}

/// ★ THE SEA'S SHEET OF A CHUNK (rulings B105 Q10, B106; slice S1 of `docs/investigation/2026-10-17/sea_look_design.md`):
/// one water triangle for each ground triangle that reaches the sea, its points the ground vertices' own directions at
/// the water's radius (ruling W18: one lattice, so the ground crosses the water only at the shore), each with its morph
/// metre (the water rides its ground's morph) and the box every place the vertex stage can put it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SeaSheet {
    /// Water points in metres, relative to the chunk's `origin_m`.
    pub vertices: Vec<[f32; 3]>,
    /// Each point's unit radial (its ground vertex's own direction): the flat water faces up.
    pub radials: Vec<[f32; 3]>,
    /// Each point's morph metre along its radial (ruling W18): the same water rule read at its ground's target.
    pub morph_m: Vec<f32>,
    /// The water triangles.
    pub triangles: Vec<[u32; 3]>,
    /// ★ THE WATER'S DEPTH at each point and at its morph target, metres (ruling B109): its radius less its ground
    /// vertex's, nought at a dry edge point. The medium's law colours the water by it.
    pub depth_m: Vec<[f32; 2]>,
    /// ★ THE FLOOR'S PAINT under each point: its ground vertex's surface word and height (the ground's own paint rule,
    /// ruling B75 item 4), so the floor's colour shows through shallow water.
    pub floor_surface: Vec<[u8; 4]>,
    pub floor_height_m: Vec<f32>,
    /// ★ THE SURFACE'S SLOPE VARIANCE at each point (Cox & Munk 1954, `0.003 + 0.00512·U`, U the year's wind speed of
    /// the climate cells around it, m/s; ruling B109): the sun's glint reads its width from it.
    pub slope_var: Vec<f32>,
    /// ★ THE WIND OVER EACH POINT (slice S3): the year's mean wind of the climate cells around it as a vector in the
    /// planet's frame, m/s, along the sea's plane (east and north), at the length of the year's mean speed — the waves
    /// read its direction and its speed.
    pub wind: Vec<[f32; 3]>,
    /// ★ THE RIVER UNDER EACH POINT (R3, ruling B346; [`river_word`]): its flow's direction along the point's east and north (a
    /// unit pair), its stationary waves' wavenumber `k0` (rad/m; nought where none stands), and one on a river's own water —
    /// all nought on the sea, a lake or a wider river's raster.
    pub river: Vec<[f32; 4]>,
    /// The box of every point, its morph target and its sunk places (the ground's own rule).
    pub bounds: ([f32; 3], [f32; 3]),
    /// ★ THE FLOOR UNDER DEEP WATER (ruling W18): how many of the chunk's ground triangles, at the END of its list,
    /// stand under the sea by more than the extractor's step at both ends of their morph — a floor no ray reaches. The
    /// renderer leaves them out where it draws this sheet; the lane keeps them (the chunk still holds its ground).
    pub floor_cut: u32,
    /// ★ The quarter of the ground vertex each sheet vertex stands on ([`ChunkGeometry::quarters`]): the sea stands and
    /// sinks with its ground.
    pub quarters: Vec<u8>,
    /// ★ THE WET SHARE of each point (the water's own surface, `crate::top`): 255 on the water, less across the shore's
    /// one cell, where the water's look gives way to the floor's; the sheet on the ground's triangles is water at every
    /// point (255).
    pub share: Vec<u8>,
    /// ★ EACH POINT'S VERTEX in the piece's own list (`u32::MAX` for none): the relief's base reads the floor under the
    /// water at its ground vertex's place (`crate::relief::BaseMesh`).
    pub ground_of: Vec<u32>,
}

/// The widest angle between a vertex's narrowed radial and the exact one: `f32`'s own rounding,
/// about 1e-7 rad — a third of a micrometre on a target three metres out at the finest rung.
pub const RADIAL_STEP_RAD: f64 = 2.0e-7;

/// The bytes a ground vertex costs the engine at the packed rungs (position 12, packed normal
/// 4, morph normal 4, morph 4 — ruling V18's form with item 20 — and the surface 4 and the height 4,
/// ruling B75 item 4; ★ no radial since ruling B89: the shaders read it from the body's centre); the
/// exact rungs cost eight more.
pub const UPLOAD_VERTEX_BYTES: u64 = 32;

impl ChunkGeometry {
    /// ★ AN INCOMPLETE PIECE (B373, the owner: "Only when complete"; B86 item 7): built before its own level's final
    /// ground — on the rough ground, or with its own ground on the 128 m view under the 16 m level. A piece whose only
    /// coarseness is its detail map, its sea or its far lakes is complete.
    #[must_use]
    pub fn incomplete(&self) -> bool {
        self.rough | self.coarse_ground
    }

    /// ★ THE THINNED PIECE'S VERTICES (ruling B127): every per-vertex word of a vertex no triangle names any longer is
    /// dropped, the rest keep their order, and the triangles are renumbered.
    fn drop_unused_vertices(&mut self) {
        let map = unused_map(self.vertices.len(), &self.triangles);
        keep_mapped(&mut self.vertices, &map);
        keep_mapped(&mut self.normals, &map);
        keep_mapped(&mut self.packed_normals, &map);
        keep_mapped(&mut self.morph_normals, &map);
        keep_mapped(&mut self.radials, &map);
        keep_mapped(&mut self.surface, &map);
        keep_mapped(&mut self.heights, &map);
        keep_mapped(&mut self.quarters, &map);
        keep_mapped(&mut self.detail_uv, &map);
        keep_mapped(&mut self.morph_m, &map);
        renumber(&mut self.triangles, &map);
        // The sheet's points name the kept vertices again (none where theirs went).
        for g in &mut self.sea.ground_of {
            *g = map.get(*g as usize).copied().unwrap_or(u32::MAX);
        }
    }

    /// THE BYTES THIS CHUNK UPLOADS (ruling V15 item 2, the harvest's byte budget): its vertices
    /// at the packed stride and its indices at 16 or 32 bits — the engine's own count within a
    /// fifth (the exact rungs' wider normal), enough for a budget.
    #[must_use]
    pub fn upload_bytes(&self) -> u64 {
        let index = if self.vertices.len() <= usize::from(u16::MAX) {
            2
        } else {
            4
        };
        self.vertices.len() as u64 * UPLOAD_VERTEX_BYTES + self.triangles.len() as u64 * 3 * index
    }

    /// The unit radial of vertex `i`: from the body's centre through the vertex, in `f64`.
    fn radial(&self, i: usize) -> DVec3 {
        let v = self.vertices[i];
        (DVec3::from_array(self.origin_m)
            + DVec3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2])))
        .normalize()
    }

    /// The morph target of vertex `i`, relative to the origin like the vertex.
    #[must_use]
    pub fn morph_target(&self, i: usize) -> [f32; 3] {
        let v = self.vertices[i];
        let t = DVec3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2]))
            + self.radial(i) * f64::from(self.morph_m[i]);
        [t.x as f32, t.y as f32, t.z as f32]
    }

    /// Every vertex's morph target, in the vertices' order.
    #[must_use]
    pub fn morph_targets(&self) -> Vec<[f32; 3]> {
        (0..self.vertices.len())
            .map(|i| self.morph_target(i))
            .collect()
    }

    /// The sink vector of vertex `i`: its radial times the chunk's sink.
    #[must_use]
    pub fn sink_of(&self, i: usize) -> [f32; 3] {
        let s = self.radial(i) * f64::from(self.sink_m);
        [s.x as f32, s.y as f32, s.z as f32]
    }

    /// ★ THE ARRIVAL RAMP'S DEEPEST START for vertex `i` (slice R1c): its morph target sunk by
    /// the whole stand-in's sink — where a late chunk's vertex starts when it lands whole.
    #[must_use]
    pub fn ramp_start(&self, i: usize) -> [f32; 3] {
        let t = self.morph_target(i);
        let s = self.radial(i) * f64::from(self.stand_in_sink_m);
        [t[0] - s.x as f32, t[1] - s.y as f32, t[2] - s.z as f32]
    }

    /// ★ THE VERTEX ON ITS OLD BUILD'S SURFACE (the rungs' blending in time, 2026-12-12; [`ChunkGeometry::previous_m`]): its own
    /// place moved along its radial by the old offset, where a rebuild starts it — its own place where the build carries none.
    #[must_use]
    pub fn previous_start(&self, i: usize) -> [f32; 3] {
        let m = self.previous_m.get(i).copied().unwrap_or(0.0);
        let v = self.vertices[i];
        let r = self.radials.get(i).copied().unwrap_or([0.0; 3]);
        [v[0] + r[0] * m, v[1] + r[1] * m, v[2] + r[2] * m]
    }

    /// The box over every vertex, its morph target, its sunk position, its ramp's deepest start and a rebuild's start on
    /// its old build's surface, as the worker builds it into `bounds`. Zero for an empty geometry.
    #[must_use]
    pub fn measure_bounds(&self) -> ([f32; 3], [f32; 3]) {
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        let mut take = |p: [f32; 3]| {
            let mut k = 0;
            while k < 3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
                k += 1;
            }
        };
        let mut i = 0;
        while i < self.vertices.len() {
            let v = self.vertices[i];
            let s = self.sink_of(i);
            take(v);
            take(self.morph_target(i));
            take([v[0] - s[0], v[1] - s[1], v[2] - s[2]]);
            take(self.ramp_start(i));
            // ★ A REBUILD'S START on its old build's surface, and sunk there by the band's sink.
            let old = self.previous_start(i);
            take(old);
            take([old[0] - s[0], old[1] - s[1], old[2] - s[2]]);
            i += 1;
        }
        if self.vertices.is_empty() {
            return ([0.0; 3], [0.0; 3]);
        }
        (lo, hi)
    }
}

/// ★ EVERY THINNING STILL WAITING TAKEN BACK (ruling B127): a build for ground the view needs goes first, so a flight's
/// builders build only what it needs (one already running finishes). The lane's own sets, apart, so a caller may hold a
/// body it borrowed from the lane.
fn withdraw_thinning(
    thinning: &mut BTreeSet<(RealmId, ChunkKey)>,
    upgrading: &mut BTreeSet<(RealmId, ChunkKey)>,
    pending: &mut BTreeMap<(RealmId, ChunkKey), u32>,
    workers: &mut dyn ChunkWorkers,
) {
    for (realm, key) in std::mem::take(thinning) {
        upgrading.remove(&(realm, key));
        if pending.remove(&(realm, key)).is_some() {
            workers.cancel(realm, key);
        }
    }
}

/// ★ A THINNING BUILD'S CLASS (ruling B127): past every class the wanted set states (urgent, revealed, margin), so the
/// workers' queue reaches it only when nothing else waits.
pub const THINNING_PRIORITY: u32 = 3 << 30;

/// ★ HOW MANY THINNING BUILDS MAY STAND IN THE WORKERS' QUEUE AT ONCE (ruling B127): enough to keep every builder busy
/// between two frames' walks (MEASURED at four: ~35 pieces a second, two minutes for the walker's stand). A burst of new
/// ground never waits behind them — the queue takes every other class first — only behind those already building.
pub const THINNING_IN_FLIGHT: usize = 16;

/// ★ THE GROUND A KEY'S OLD BUILD STOOD ON (the rungs' blending in time, 2026-12-12; [`ChunkGeometry::own_ground`]): the
/// rough view (its fine tiles had not landed) or the coarse view (its 16 m tiles had not).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OldGround {
    Rough,
    Coarse,
}

impl OldGround {
    /// The view of `artifact` the old build read: the same cache with the fine level off, or with the 16 m level off.
    #[must_use]
    pub fn view_of(self, artifact: &ArtifactCache) -> ArtifactCache {
        match self {
            OldGround::Rough => artifact.rough_view(),
            OldGround::Coarse => artifact.coarse_view(),
        }
    }

    /// ★ Whether a rebuild standing on `now` (`None`: the whole ground) stands on a finer ground than this old one: the rough
    /// ground gives way to the coarse or the whole, the coarse to the whole — the rebuild then rises from the old surface.
    #[must_use]
    pub fn finer(self, now: Option<OldGround>) -> bool {
        now.is_none_or(|now| (now == OldGround::Coarse) & (self == OldGround::Rough))
    }

    /// The ground a build on `artifact` stands on at `key`: rough where a fine tile its stencils read has not landed,
    /// coarse where a 16 m tile has not, `None` on the whole ground (or the recipe's own relief).
    #[must_use]
    pub fn of(
        body: &BodyDefinition,
        artifact: Option<&ArtifactCache>,
        key: ChunkKey,
    ) -> Option<OldGround> {
        let (a, lattice) = artifact.zip(body.macro_lattice())?;
        if a.is_rough(&lattice, key) {
            Some(OldGround::Rough)
        } else if a.is_coarse(&lattice, key) {
            Some(OldGround::Coarse)
        } else {
            None
        }
    }
}

/// A job for the workers: one chunk of one body.
#[derive(Clone, Debug)]
pub struct ChunkJob {
    pub realm: RealmId,
    pub body: Arc<BodyDefinition>,
    pub key: ChunkKey,
    /// The parent meshes the geomorph reads its targets from, shared by every job of the lane.
    pub parents: Arc<ParentCache>,
    /// THE ORDER (ruling V15): the lower builds first. The wanted set's own order — urgent before
    /// revealed before margin, the coarser rung first, then by parent, the nearest first — so
    /// the workers build neighbours back to back and their parent cache holds the parents.
    pub priority: u32,
    /// ★ THE ARTIFACT the realm shipped (slice 8c stage C4c), shared by pointer: the build reads
    /// its field for this rung and for the parents' rung. `None` for a realm that shipped none,
    /// whose chunks are the recipe's own coarse relief — the pre-artifact shape, never a shipped
    /// path once every solid body ships. A job with an artifact is the CPU builders' alone: the
    /// card holds no `Z` (ruling F9, the card builder parked).
    pub artifact: Option<Arc<ArtifactCache>>,
    /// ★ THIN THE FLAT GROUND (ruling B127, `crate::thin`): a resident piece built again while the builders have nothing
    /// sooner to do; a first build lands unthinned, as fast as before.
    pub thin: bool,
    /// ★ THE REALM'S SNOW LINE as the band table carries it ([`ChunkLane::snow_line`]): the sea floor's paint the sheet's
    /// thinning reads (`thin_sheet`); `None` where the realm draws no snow.
    pub snow: Option<[f32; 4]>,
    /// ★ THE SEASON'S STEP on the realm's climate record ([`ChunkLane::season_step`], ruling B157): the waves' wind each
    /// water vertex carries; `None` where none is read.
    pub season: Option<i64>,
    /// ★ THE GROUND THE KEY'S RESIDENT BUILD STOOD ON (the rungs' blending in time, 2026-12-12): a rebuild of a key drawn on
    /// a coarser ground than it now stands on carries each vertex's offset to that old surface ([`ChunkGeometry::previous_m`],
    /// [`job_geometry`]); `None` for a key not resident, or resident on the whole ground.
    pub before: Option<OldGround>,
}

impl ChunkJob {
    /// The water's words the build reads beside its artifact.
    #[must_use]
    pub fn words(&self) -> SheetWords {
        SheetWords {
            snow: self.snow,
            season: self.season,
        }
    }
}

/// ★ THE WATER'S WORDS a build reads beside its artifact (the lane's, per realm): the realm's snow line (the sea floor's
/// paint the sheet's thinning reads) and (ruling B157) the season's step on its climate record (the waves' wind, read
/// between the record's two seasons round it; a water piece waits for it where the record holds the seasons' winds).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SheetWords {
    pub snow: Option<[f32; 4]>,
    pub season: Option<i64>,
}

/// A finished job, as the engine harvests it.
#[derive(Clone, Debug, PartialEq)]
pub struct ChunkReady {
    pub realm: RealmId,
    pub geometry: ChunkGeometry,
    /// ★ THE RELIEF'S BASE MESH of a rung-0 piece with a detail map (the near-eye relief, R2; `crate::relief::BaseMesh`),
    /// built on the worker beside its geometry: the drawn ground the relief's base map reads.
    pub base: Option<Arc<crate::relief::BaseMesh>>,
}

impl ChunkReady {
    /// A finished geometry with its base mesh where it has one (rung 0, a detail map).
    #[must_use]
    pub fn of(realm: RealmId, geometry: ChunkGeometry) -> ChunkReady {
        let base = (geometry.key.rung == 0)
            .then(|| crate::relief::BaseMesh::of(&geometry))
            .flatten()
            .map(Arc::new);
        ChunkReady {
            realm,
            geometry,
            base,
        }
    }
}

/// THE WORKER SEAM: where a job runs. The lane never cares. `Send + Sync` so an engine may keep the
/// lane in a resource its systems share.
pub trait ChunkWorkers: Send + Sync {
    /// Take a job. It may finish now (inline) or later (a thread).
    fn submit(&mut self, job: ChunkJob);
    /// THE BUILD COUNT (M8-2a, ruling V15): the jobs the workers ran since the start, with or
    /// without a geometry, and the wall time they spent on them (a wait on a sibling's parent
    /// build included) — the workers' own rate, read against the harvest's and the frame's.
    fn built(&self) -> BuildCount;
    /// Move a job still waiting in the queue to `priority` (refutation T-1: a queued job kept
    /// the priority of the frame that first asked for it). A job already taken, or unknown, is
    /// left alone.
    fn reprioritise(&mut self, realm: RealmId, key: ChunkKey, priority: u32);
    /// Move up to `max` finished jobs into `out`.
    fn drain(&mut self, out: &mut Vec<ChunkReady>, max: usize);
    /// Withdraw a job the lane no longer wants: one not started is never run, one finished is not
    /// handed out. A job already running finishes and is dropped at the lane's `poll`.
    fn cancel(&mut self, realm: RealmId, key: ChunkKey);
}

/// What the workers ran: jobs finished (with or without a geometry), and the wall nanoseconds
/// spent on them (zero where the host has no clock — the inline workers count jobs only).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BuildCount {
    pub chunks: u64,
    pub nanos: u64,
    /// ★ THE WORST SINGLE BUILD (2026-09-16, the walk-gap measurement): the longest wall time ONE
    /// chunk took, and the chunk it took it on. `nanos` is a SUM, so one thirty-millisecond chunk
    /// hides inside a mean of fourteen and a flight cannot tell a dense chunk from a busy queue.
    /// Zero and `None` where the host has no clock (the inline workers).
    pub peak_nanos: u64,
    pub peak_key: Option<ChunkKey>,
}

/// ★ A JOB'S GEOMETRY on the ground `view` it starts on ([`ParentCache::view_for`]): [`geometry_with_thin`], and for a
/// rebuild of a key whose resident build stood on a coarser ground than this build's ([`ChunkJob::before`]) each vertex's
/// offset to that old build's surface ([`old_offsets`]) — the rebuild rises from it (the rungs' blending in time,
/// 2026-12-12). Every worker runs a job through it.
#[must_use]
pub fn job_geometry(job: &ChunkJob, view: Option<&ArtifactCache>) -> Option<ChunkGeometry> {
    let mut geometry = geometry_with_thin(
        &job.body,
        view,
        job.realm,
        job.key,
        &job.parents,
        job.thin,
        job.words(),
    )?;
    let finer = job.before.filter(|old| old.finer(geometry.own_ground));
    let offsets = finer.zip(view).and_then(|(old, view)| {
        old_offsets(
            &job.body,
            view,
            job.realm,
            job.key,
            job.parents.columns(),
            old,
            &geometry,
        )
    });
    // (A run's reading, `VD_DEBUG_REBUILD=1`: each rebuild that names its old ground, and what its old surface gave.)
    if job.before.is_some() && std::env::var_os("VD_DEBUG_REBUILD").is_some() {
        eprintln!(
            "REBUILD {:?} rung {} before {:?} now {:?} offsets {:?} largest {:.1} m",
            job.key.face,
            job.key.rung,
            job.before,
            geometry.own_ground,
            offsets.as_ref().map(Vec::len),
            offsets
                .as_ref()
                .map_or(0.0, |o| o.iter().fold(0.0f32, |m, x| m.max(x.abs())))
        );
    }
    if let Some(offsets) = offsets {
        geometry.previous_m = offsets;
        geometry.bounds = geometry.measure_bounds();
    }
    Some(geometry)
}

/// ★ THE OLD BUILD'S OFFSETS of a rebuild's vertices (the rungs' blending in time, 2026-12-12): the key's surface made again on
/// the ground its old build stood on (`old`'s view of `artifact`) as a finer piece's morph reads a parent's
/// ([`ParentMesh::build_in`]: every crossed edge of its box, its sealed hollows rock, on its top), and each vertex's radial met
/// with it in the vertex's own lattice cell, then in the eight around it where that cell holds no crossing — the crossing
/// nearest the vertex's own radius, less that radius, in metres. Nought where no old triangle stands on the radial there
/// (the vertex enters at its own place). `None` where the old ground's box cannot be built (its field not whole).
#[must_use]
pub fn old_offsets(
    body: &BodyDefinition,
    artifact: &ArtifactCache,
    realm: RealmId,
    key: ChunkKey,
    columns: &ColumnCache,
    old: OldGround,
    geometry: &ChunkGeometry,
) -> Option<Vec<f32>> {
    let crossings = old_crossings(body, artifact, realm, key, columns, old, geometry)?;
    Some(
        filled_from_neighbours(&crossings, &geometry.triangles)
            .iter()
            .map(|c| c.unwrap_or(0.0) as f32)
            .collect(),
    )
}

/// ★ A VERTEX WITHOUT A CROSSING TAKES ITS NEIGHBOURS' (2026-12-12): the mean offset of the vertices it shares a triangle with
/// that have one — a skirt (never cast: its old place is its old skirt's) moves with the edge it hangs from. Still `None` where
/// no neighbour has one.
fn filled_from_neighbours(crossings: &[Option<f64>], triangles: &[[u32; 3]]) -> Vec<Option<f64>> {
    let mut sum = vec![(0.0, 0u32); crossings.len()];
    for t in triangles {
        for (a, b) in [
            (t[0], t[1]),
            (t[1], t[2]),
            (t[2], t[0]),
            (t[1], t[0]),
            (t[2], t[1]),
            (t[0], t[2]),
        ] {
            let (a, b) = (a as usize, b as usize);
            if let (None, Some(h)) = (crossings[a], crossings[b]) {
                sum[a].0 += h;
                sum[a].1 += 1;
            }
        }
    }
    crossings
        .iter()
        .zip(sum)
        .map(|(c, (s, n))| c.or_else(|| (n > 0).then(|| s / f64::from(n))))
        .collect()
}

/// [`old_offsets`]' crossings, each `None` where no old triangle stands on the vertex's radial there.
fn old_crossings(
    body: &BodyDefinition,
    artifact: &ArtifactCache,
    realm: RealmId,
    key: ChunkKey,
    columns: &ColumnCache,
    old: OldGround,
    geometry: &ChunkGeometry,
) -> Option<Vec<Option<f64>>> {
    let old_view = old.view_of(artifact);
    let surface = ParentMesh::build_in(body, Some(&old_view), realm, key, columns)?;
    let q = vd_terrain::VERTEX_QUANTUM;
    let origin = DVec3::from_array(geometry.origin_m);
    // (A skirt hangs under its edge: it is never cast, and takes its edge's offset, `filled_from_neighbours`.)
    let surface_vertices = geometry.skirt_start as usize;
    let offsets = geometry
        .vertices
        .iter()
        .zip(&geometry.detail_uv)
        .enumerate()
        .map(|(i, (v, uv))| {
            if i >= surface_vertices {
                return None;
            }
            let p = origin + DVec3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2]));
            let len = p.length();
            let dir = p / len;
            let (a, b) = (
                (i32::from(uv[0]) - q).div_euclid(q),
                (i32::from(uv[1]) - q).div_euclid(q),
            );
            let nearest = |cells: &mut dyn Iterator<Item = (i32, i32)>| {
                cells
                    .filter_map(|(a, b)| surface.radial_hit_m(a, b, dir, len))
                    .min_by(|x, y| {
                        ((x - len).abs(), *x)
                            .partial_cmp(&((y - len).abs(), *y))
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
            };
            let hit = nearest(&mut std::iter::once((a, b))).or_else(|| {
                nearest(&mut (-1..=1).flat_map(|da| (-1..=1).map(move |db| (a + da, b + db))))
            });
            hit.map(|h| h - len)
        })
        .collect();
    Some(offsets)
}

/// The inline workers: a job runs on the calling thread at `submit`, and waits in a queue for
/// `drain`. The Tier-A implementation, and a correct one for a single-threaded host.
#[derive(Default)]
pub struct InlineWorkers {
    done: std::collections::VecDeque<ChunkReady>,
    built: u64,
}

impl ChunkWorkers for InlineWorkers {
    fn submit(&mut self, job: ChunkJob) {
        // Branchless (HR5): the lane refuses a key outside the ladder before it submits, so the
        // `None` arm of the seam's own refusal is never reached through the lane.
        let view = job
            .parents
            .view_for(job.realm, &job.body, job.artifact.as_ref(), job.key);
        self.done.extend(
            job_geometry(&job, view.as_deref()).map(|geometry| ChunkReady::of(job.realm, geometry)),
        );
        self.built += 1;
    }

    fn built(&self) -> BuildCount {
        BuildCount {
            chunks: self.built,
            nanos: 0,
            peak_nanos: 0,
            peak_key: None,
        }
    }

    fn reprioritise(&mut self, _realm: RealmId, _key: ChunkKey, _priority: u32) {
        // A job runs at `submit`: nothing waits.
    }

    fn cancel(&mut self, realm: RealmId, key: ChunkKey) {
        self.done
            .retain(|r| (r.realm != realm) | (r.geometry.key != key));
    }

    fn drain(&mut self, out: &mut Vec<ChunkReady>, max: usize) {
        let mut n = 0;
        while n < max {
            match self.done.pop_front() {
                Some(ready) => out.push(ready),
                None => return,
            }
            n += 1;
        }
    }
}

/// THE PARENT MESH (slice 8 step 3): a coarser chunk's whole surface — every crossed edge of its
/// box, the halo's included (`extract_all_edges`) — as world positions, with its triangles
/// bucketed by the box's own lattice cell across the face, so a finer vertex's radial finds the
/// triangles under it in one lookup. The geomorph's target is where the finer vertex's radial
/// meets THIS mesh, not the coarser field: the drawn coarser surface is the extractor's mesh,
/// which lies within a cell of the field, and MEASURED with the field as the target the two
/// surfaces crossed each other along every fade-out edge — the coarser mesh's bumps over the
/// finer surface shadowed it (34 dark specks on the hill at 950 m, 1.9 km and 3.8 km). Two
/// finer neighbours read one and the same parent surface for the vertex they share, because
/// every crossing of the parent's box is in it, owned or not.
/// ★ THE GROUND A READER'S PARENT MUST STAND ON (B86 item 7; ruling B95): any (a reader on the rough ground), the 128 m
/// ground or finer (a reader on the 128 m ground under the 16 m level), or the whole fine ground.
///
/// **Example.** A rung-2 chunk under hull 17 whose 16 m tiles have not landed is built on the 128 m ground; its rung-3
/// parent may stand on the 128 m ground, never on the 8 km ground under it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParentGround {
    Any,
    Coarse,
    Fine,
}

impl ParentGround {
    /// Whether a held parent mesh stands on this ground or a finer one.
    fn takes(self, mesh: &ParentMesh) -> bool {
        match self {
            ParentGround::Any => true,
            ParentGround::Coarse => !mesh.rough,
            ParentGround::Fine => !(mesh.rough | mesh.coarse),
        }
    }
}

#[derive(Debug)]
pub struct ParentMesh {
    key: ChunkKey,
    /// ★ Built on the rough ground (B86 item 7): a fine reader builds it again once the parent's fine tiles land.
    rough: bool,
    /// ★ Built on the 128 m ground under the 16 m level (ruling B95): a fine reader builds it again once the parent's
    /// 16 m tiles land.
    coarse: bool,
    /// The mesh's origin in the body's frame, in metres: the centre of the parent's middle cell.
    /// Positions are `f32` from it (step 5, D-TERRAIN-5 item 10): a chunk of 248 m at rung 2
    /// rounds to 15 µm, the coarsest of 127 km to 8 mm — under a hundredth of a pixel at any
    /// switch distance.
    origin: DVec3,
    positions: Vec<[f32; 3]>,
    /// THE PARENT'S OWN SHADING (D-TERRAIN-5 item 20): its smooth per-vertex normals, packed as
    /// the drawn chunks pack theirs, so a finer vertex that morphs onto a parent triangle can
    /// carry the shade the parent draws there.
    normals: Vec<[i16; 2]>,
    triangles: ParentTriangles,
    /// THE BUCKETS as one table: for the lattice cell `(a, b)` of the parent's box, `−1..=62`
    /// each, the triangles that span it lie in `bucket_tris[bucket_start[c]..bucket_start[c+1]]`
    /// with `c = (a + 1) × 64 + (b + 1)`. A triangle is in every cell its vertices span.
    bucket_start: Vec<u32>,
    bucket_tris: Vec<u32>,
}

/// A parent mesh's triangles at 16 bits where its vertices fit, else at 32.
#[derive(Debug)]
enum ParentTriangles {
    Narrow(Vec<[u16; 3]>),
    Wide(Vec<[u32; 3]>),
}

impl ParentTriangles {
    fn pack(triangles: Vec<[u32; 3]>, vertices: usize) -> ParentTriangles {
        if vertices <= usize::from(u16::MAX) {
            ParentTriangles::Narrow(
                triangles
                    .iter()
                    .map(|t| [t[0] as u16, t[1] as u16, t[2] as u16])
                    .collect(),
            )
        } else {
            ParentTriangles::Wide(triangles)
        }
    }

    fn len(&self) -> usize {
        match self {
            ParentTriangles::Narrow(v) => v.len(),
            ParentTriangles::Wide(v) => v.len(),
        }
    }

    fn get(&self, i: usize) -> [u32; 3] {
        match self {
            ParentTriangles::Narrow(v) => {
                let t = v[i];
                [u32::from(t[0]), u32::from(t[1]), u32::from(t[2])]
            }
            ParentTriangles::Wide(v) => v[i],
        }
    }

    fn bytes(&self) -> usize {
        match self {
            ParentTriangles::Narrow(v) => v.capacity() * std::mem::size_of::<[u16; 3]>(),
            ParentTriangles::Wide(v) => v.capacity() * std::mem::size_of::<[u32; 3]>(),
        }
    }
}

/// The lattice cells of a parent's box along one axis, `−1..=62`.
const PARENT_CELLS: i32 = 64;

/// The bucket of the lattice cell `(a, b)`, or `None` outside the box's cells.
/// The bucket of a cell the mesh's own vertices stand in: the extractor keeps every vertex
/// inside the box (its own test asserts the bound), so the cell is always in the grid, and a
/// vertex outside it is a defect that stops the build here.
fn bucket_of(a: i32, b: i32) -> usize {
    parent_bucket(a, b).expect("the extractor keeps every vertex inside the parent's box")
}

fn parent_bucket(a: i32, b: i32) -> Option<usize> {
    let (a, b) = (a + 1, b + 1);
    ((0..PARENT_CELLS).contains(&a) & (0..PARENT_CELLS).contains(&b))
        .then(|| (a * PARENT_CELLS + b) as usize)
}

impl ParentMesh {
    /// The whole surface of the chunk at `key`; `None` outside the body.
    #[must_use]
    pub fn build(
        body: &BodyDefinition,
        artifact: Option<&ArtifactCache>,
        key: ChunkKey,
    ) -> Option<ParentMesh> {
        ParentMesh::build_in(
            body,
            artifact,
            RealmId::Planet(0),
            key,
            &ColumnCache::default(),
        )
    }

    /// [`ParentMesh::build`] reading its column's pass from `columns` (the lane's workers share them, by `realm`).
    #[must_use]
    pub fn build_in(
        body: &BodyDefinition,
        artifact: Option<&ArtifactCache>,
        realm: RealmId,
        key: ChunkKey,
        columns: &ColumnCache,
    ) -> Option<ParentMesh> {
        let field = field_of(body, artifact, key)?;
        let rough = artifact
            .zip(body.macro_lattice())
            .is_some_and(|(a, lattice)| a.is_rough(&lattice, key));
        let coarse = artifact
            .zip(body.macro_lattice())
            .is_some_and(|(a, lattice)| a.is_coarse(&lattice, key));
        let field = field.as_deref().map(|f| f as &dyn ZField);
        let column = columns.column(realm, ground_id(artifact), body, field, key)?;
        let samples = sample_box_in(body, field, key, &column)?;
        // The parent's surface with its sealed hollows as rock, as the drawn chunk reads its own.
        let samples = sealed_hollows(body, &samples).unwrap_or(samples);
        // ★ ON THE TOP (`crate::top`): a finer piece's water morphs onto this piece's water, its dry ground under a lake
        // of this rung onto that lake's level.
        let samples = crate::top::top_of(body, artifact, &samples).map_or(samples, |t| t.top);
        Some(ParentMesh::of_sealed(body, key, (rough, coarse), &samples))
    }

    /// The parent mesh of `key` from its box with the sealed hollows already rock: the surface of every crossed edge, its
    /// buckets and its normals — what [`ParentMesh::build_in`] makes from the box it samples, `rough` and `coarse` its
    /// view's words for the key.
    fn of_sealed(
        body: &BodyDefinition,
        key: ChunkKey,
        (rough, coarse): (bool, bool),
        samples: &vd_terrain::lattice::SampleBox,
    ) -> ParentMesh {
        let mesh = extract_all_edges(samples);
        let q = i32::from(vd_terrain::VERTEX_QUANTUM as i16);
        let cell_of = |v: [i16; 3]| -> (i32, i32) {
            (i32::from(v[0]).div_euclid(q), i32::from(v[1]).div_euclid(q))
        };
        let half = (CHUNK_EDGE / 2) as i16 * vd_terrain::VERTEX_QUANTUM as i16;
        let o = vertex_position_m(body, samples, [half, half, half]);
        let origin = DVec3::new(o[0], o[1], o[2]);
        let positions: Vec<[f32; 3]> = mesh
            .vertices
            .iter()
            .map(|v| {
                let p = vertex_position_m(body, samples, *v);
                [
                    (p[0] - origin.x) as f32,
                    (p[1] - origin.y) as f32,
                    (p[2] - origin.z) as f32,
                ]
            })
            .collect();
        // The buckets, counted then filled: one pass for the counts, a prefix sum, one pass for
        // the triangles — a flat table, no map and no vector per cell.
        let cells = (PARENT_CELLS * PARENT_CELLS) as usize;
        let mut counts = vec![0u32; cells + 1];
        let spans: Vec<(i32, i32, i32, i32)> = mesh
            .triangles
            .iter()
            .map(|t| {
                let c = [
                    cell_of(mesh.vertices[t[0] as usize]),
                    cell_of(mesh.vertices[t[1] as usize]),
                    cell_of(mesh.vertices[t[2] as usize]),
                ];
                (
                    c[0].0.min(c[1].0).min(c[2].0),
                    c[0].0.max(c[1].0).max(c[2].0),
                    c[0].1.min(c[1].1).min(c[2].1),
                    c[0].1.max(c[1].1).max(c[2].1),
                )
            })
            .collect();
        for (a0, a1, b0, b1) in &spans {
            let mut a = *a0;
            while a <= *a1 {
                let mut b = *b0;
                while b <= *b1 {
                    counts[bucket_of(a, b) + 1] += 1;
                    b += 1;
                }
                a += 1;
            }
        }
        let mut c = 1;
        while c <= cells {
            counts[c] += counts[c - 1];
            c += 1;
        }
        let bucket_start = counts;
        let mut fill = bucket_start.clone();
        let mut bucket_tris = vec![0u32; bucket_start[cells] as usize];
        for (i, (a0, a1, b0, b1)) in spans.iter().enumerate() {
            let mut a = *a0;
            while a <= *a1 {
                let mut b = *b0;
                while b <= *b1 {
                    let c = bucket_of(a, b);
                    bucket_tris[fill[c] as usize] = i as u32;
                    fill[c] += 1;
                    b += 1;
                }
                a += 1;
            }
        }
        let vertices = positions.len();
        let normals = smooth_normals(&positions, &mesh.triangles)
            .iter()
            .map(|n| oct_encode(*n))
            .collect();
        ParentMesh {
            key,
            rough,
            coarse,
            origin,
            positions,
            normals,
            triangles: ParentTriangles::pack(mesh.triangles, vertices),
            bucket_start,
            bucket_tris,
        }
    }

    /// The key this mesh is the surface of.
    #[must_use]
    pub fn key(&self) -> ChunkKey {
        self.key
    }

    /// How many triangles the surface holds.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }

    /// A vertex's position in the body's frame, in `f64`: the origin plus the narrowed offset.
    fn position(&self, i: u32) -> DVec3 {
        let p = self.positions[i as usize];
        self.origin + DVec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2]))
    }

    /// AN ESTIMATE of the bytes the mesh holds (M8-2a): the vectors' capacities — the positions,
    /// the triangles, the bucket table — what one cache entry costs, within the allocator's own
    /// rounding.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.positions.capacity() * std::mem::size_of::<[f32; 3]>()
            + self.normals.capacity() * std::mem::size_of::<[i16; 2]>()
            + self.triangles.bytes()
            + self.bucket_start.capacity() * std::mem::size_of::<u32>()
            + self.bucket_tris.capacity() * std::mem::size_of::<u32>()
    }

    /// The radius at which the radial along `dir` (a unit vector from the body's centre) meets
    /// this mesh within lattice cell `(a, b)`, nearest to `near_m` when it meets it more than
    /// once (a cave under the surface); `None` when no triangle of that cell is on the radial.
    #[must_use]
    pub fn radial_hit_m(&self, a: i32, b: i32, dir: DVec3, near_m: f64) -> Option<f64> {
        self.radial_hit(a, b, dir, near_m).map(|(h, _)| h)
    }

    /// ★ EVERY RADIUS at which the radial along `dir` meets this mesh within lattice cell `(a, b)`, ascending (the near-eye
    /// relief's base map, the design §5.3: a column the radial meets more than once — a cave's mouth, an overhang, a
    /// cliff's far side — carries no relief). Crossings within a micrometre are one (a crossing on a shared edge answers
    /// for both triangles).
    #[must_use]
    pub fn radial_crossings_m(&self, a: i32, b: i32, dir: DVec3) -> Vec<f64> {
        let range = parent_bucket(a, b).map_or(0..0, |c| {
            self.bucket_start[c] as usize..self.bucket_start[c + 1] as usize
        });
        let mut hits: Vec<f64> = self.bucket_tris[range]
            .iter()
            .filter_map(|i| {
                let t = self.triangles.get(*i as usize);
                ray_triangle_m(
                    dir,
                    self.position(t[0]),
                    self.position(t[1]),
                    self.position(t[2]),
                )
            })
            .collect();
        hits.sort_by(f64::total_cmp);
        hits.dedup_by(|x, y| (*x - *y).abs() < 1e-6);
        hits
    }

    /// [`radial_hit_m`](Self::radial_hit_m) with THE PARENT'S SHADE at the hit (item 20): the
    /// parent's smooth normal interpolated over the triangle the radial met, as the parent draws
    /// it there — what a finer vertex morphing onto that triangle must shade like at the band's
    /// far edge.
    #[must_use]
    pub fn radial_hit(&self, a: i32, b: i32, dir: DVec3, near_m: f64) -> Option<(f64, DVec3)> {
        // The nearest hit with its triangle and the crossing's weights; the shade is decoded once,
        // for the winner alone (refutation, 2026-09-12: every candidate was decoded).
        let mut best: Option<(f64, [u32; 3], f64, f64)> = None;
        let range = parent_bucket(a, b).map_or(0..0, |c| {
            self.bucket_start[c] as usize..self.bucket_start[c + 1] as usize
        });
        for i in &self.bucket_tris[range] {
            let t = self.triangles.get(*i as usize);
            let hit = ray_triangle(
                dir,
                self.position(t[0]),
                self.position(t[1]),
                self.position(t[2]),
            );
            // The nearest hit; a tie goes to the lower one, so the answer never depends on the
            // order the triangles were met in.
            best = match (best, hit) {
                (Some((b, _, _, _)), Some((h, u, v)))
                    if ((h - near_m).abs(), h) < ((b - near_m).abs(), b) =>
                {
                    Some((h, t, u, v))
                }
                (None, Some((h, u, v))) => Some((h, t, u, v)),
                (b, _) => b,
            };
        }
        best.map(|(h, t, u, v)| {
            let n = |k: u32| DVec3::from_array(oct_decode(self.normals[k as usize]).map(f64::from));
            let shade = (n(t[0]) * (1.0 - u - v) + n(t[1]) * u + n(t[2]) * v).normalize_or_zero();
            (h, shade)
        })
    }
}

/// THE RADIAL AGAINST A TRIANGLE: the distance from the body's centre at which the ray along the
/// unit `dir` crosses the triangle `p0 p1 p2` (Möller–Trumbore, in metres), `None` when it does
/// not. A crossing on an edge or a corner counts on both sides, so two triangles that share the
/// edge both answer, with the same distance.
#[must_use]
pub fn ray_triangle_m(dir: DVec3, p0: DVec3, p1: DVec3, p2: DVec3) -> Option<f64> {
    ray_triangle(dir, p0, p1, p2).map(|(t, _, _)| t)
}

/// [`ray_triangle_m`] with the crossing's barycentric weights `(u, v)` of `p1` and `p2` (`p0`
/// weighs `1 − u − v`), for the shade the parent draws at the crossing.
#[must_use]
pub fn ray_triangle(dir: DVec3, p0: DVec3, p1: DVec3, p2: DVec3) -> Option<(f64, f64, f64)> {
    let e1 = p1 - p0;
    let e2 = p2 - p0;
    let h = dir.cross(e2);
    let det = e1.dot(h);
    if det.abs() < RAY_EPSILON {
        return None;
    }
    let inv = 1.0 / det;
    // The ray starts at the centre: `s = origin − p0 = −p0`.
    let s = -p0;
    let u = s.dot(h) * inv;
    let q = s.cross(e1);
    let v = dir.dot(q) * inv;
    let t = e2.dot(q) * inv;
    let inside = (u >= -RAY_SLACK) & (v >= -RAY_SLACK) & (u + v <= 1.0 + RAY_SLACK) & (t > 0.0);
    inside.then_some((t, u, v))
}

/// A determinant under this is a ray parallel to the triangle.
const RAY_EPSILON: f64 = 1e-18;
/// How far past an edge a crossing still counts, in the triangle's own barycentric units: the
/// rounding of a radial that runs exactly along a shared edge, and — since step 5 narrows a
/// parent's positions to `f32` from its origin — a corner moved by that narrowing (8 mm on the
/// coarsest parent's 2 km triangles, 4e-6 of the triangle; 15 µm on 4 m at rung 2, the same
/// share). MEASURED without this: a ray through a parent's own vertex missed every triangle
/// that met there.
const RAY_SLACK: f64 = 1e-5;

/// THE PARENT CACHE: the parent meshes the lane's workers build, shared and bounded — the eight
/// finer chunks under one parent, and the halo users beside them, read one build. A map with a
/// use order (a counter per entry, so a hit is a lookup and never a scan, SL9); the least
/// recently used leaves when the bound is passed. Its content is a pure function of the seed, so
/// which worker builds it, and when, changes nothing. A reader CLAIMS a build in flight: the next
/// reader of the same parent waits for it instead of repeating it (ruling V15: with siblings
/// ordered back to back, four workers miss one parent at once). A claim is a guard: a build that
/// panics drops it, and the drop releases the waiters (refutation T-5). A realm's `forget` bumps
/// the realm's epoch, so a build that lands after it keeps nothing (refutation T-6).
#[derive(Debug)]
pub struct ParentCache {
    store: Mutex<ParentStore>,
    /// Woken when a claimed build lands or is abandoned, for the readers that wait on it.
    landed: std::sync::Condvar,
    /// ★ AND THE COLUMN PASSES the same workers share ([`ColumnCache`]); a realm's `forget` drops them too.
    columns: ColumnCache,
    /// ★ AND EACH REALM'S NEWEST ARTIFACT as the lane holds it ([`ParentCache::view_for`]); a realm's `forget` drops it.
    newest: Mutex<BTreeMap<RealmId, Arc<ArtifactCache>>>,
    /// ★ AND EACH REALM'S PARENTING SLICES ([`ParentCache::set_parenting`]); a realm's `forget` drops them.
    parenting: Mutex<BTreeMap<RealmId, Arc<Vec<ParentSlices>>>>,
    /// ★ AND THE DETAIL MAPS the same workers share (ruling B124, [`crate::detail::DetailCache`]); a realm's `forget`
    /// drops them.
    details: crate::detail::DetailCache,
}

/// A column of chunks, as the parenting list names it: its face, rung and indices along the face.
pub type ParentColumn = (vd_seed::bend::Face, u8, i32, i32);

/// The slices of a column the finer pieces read as parents: the column and its lowest and highest slice.
pub type ParentSlices = (ParentColumn, i32, i32);

/// ★ THE GROUND A COLUMN PASS STOOD ON: the artifact's digest and epoch and whether the view was the rough or the coarse
/// one ([`ArtifactCache::is_rough_view`], [`ArtifactCache::is_coarse_view`]); every change of a cache bumps its epoch, and
/// a realm's cache served again starts past every epoch of its first life, so one id is one content. All noughts for a
/// chunk built on the recipe's own relief.
pub type GroundId = ([u64; 2], u64, bool, bool);

/// The ground id of the view `artifact` (or of the recipe's own relief, without one).
#[must_use]
pub fn ground_id(artifact: Option<&ArtifactCache>) -> GroundId {
    artifact.map_or(([0, 0], 0, false, false), |a| {
        (
            a.head.digest,
            a.epoch,
            a.is_rough_view(),
            a.is_coarse_view(),
        )
    })
}

/// How many column passes the workers keep (about 160 KB each): a few hundred columns' slices are built close together.
pub const COLUMN_CACHE_ENTRIES: usize = 128;

/// ★ THE COLUMN PASSES THE WORKERS SHARE (the speed work, 2026-10-21): every slice of a column — a drawn piece's and a
/// parent's alike — reads the one column pass (`vd_terrain::chunk::column_field`: what every chunk along the radial
/// shares) on the one ground, so the pass runs once a column and ground, and the slices after it read it. Keyed by the
/// ground's own id ([`GroundId`]), never by a pointer; a worker that finds the pass running waits for it, as a parent's
/// reader does. MEASURED before: 13 257 pieces stood in 7 392 columns at the walker's stand, and the column pass was a
/// fifth of every build's time.
#[derive(Debug, Default)]
pub struct ColumnCache {
    store: Mutex<ColumnStore>,
    landed: std::sync::Condvar,
}

type ColumnId = (RealmId, GroundId, u8, u8, i32, i32);

#[derive(Debug, Default)]
struct ColumnStore {
    map: BTreeMap<ColumnId, Arc<vd_terrain::chunk::ColumnField>>,
    /// The ids in the order they were kept: the oldest leaves first.
    order: std::collections::VecDeque<ColumnId>,
    /// The passes a worker runs now.
    running: BTreeSet<ColumnId>,
    /// Passes read from the store, passes run.
    hits: u64,
    runs: u64,
}

/// What [`ColumnCache::take`] found: the pass kept, or the right to run it.
enum ColumnTake<'a> {
    Kept(Arc<vd_terrain::chunk::ColumnField>),
    Run(ColumnClaim<'a>),
}

/// THE RIGHT TO RUN one column pass: dropped without a pass (a panic in it) it wakes the waiters, who run it themselves.
struct ColumnClaim<'a> {
    cache: &'a ColumnCache,
    id: ColumnId,
}

impl ColumnClaim<'_> {
    /// End the run: keep the pass (none where it made no column; the oldest leaves past the bound), wake the waiters.
    fn keep(self, column: Option<Arc<vd_terrain::chunk::ColumnField>>) {
        if let Some(kept) = column {
            let mut store = self.cache.lock();
            if store.map.insert(self.id, kept).is_none() {
                store.order.push_back(self.id);
            }
            while store.order.len() > COLUMN_CACHE_ENTRIES {
                let oldest = store.order.pop_front().expect("longer than the bound");
                store.map.remove(&oldest);
            }
        }
    }
}

impl Drop for ColumnClaim<'_> {
    fn drop(&mut self) {
        self.cache.lock().running.remove(&self.id);
        self.cache.landed.notify_all();
    }
}

impl ColumnCache {
    /// The column pass of `key`'s column on `field`, the ground `ground` of `realm`: kept, waited for while another
    /// worker runs it, or run here and kept. `None` where the pass makes no column (a key outside the body, a field
    /// still waiting).
    pub fn column(
        &self,
        realm: RealmId,
        ground: GroundId,
        body: &BodyDefinition,
        field: Option<&dyn ZField>,
        key: ChunkKey,
    ) -> Option<Arc<vd_terrain::chunk::ColumnField>> {
        match self.take((realm, ground, key.face.index(), key.rung, key.x, key.y)) {
            ColumnTake::Kept(found) => Some(found),
            ColumnTake::Run(claim) => {
                let column =
                    vd_terrain::chunk::column_field(body, field, key.face, key.rung, key.x, key.y)
                        .map(Arc::new);
                claim.keep(column.clone());
                column
            }
        }
    }

    /// The pass of `id`: kept, or the right to run it — waiting while another worker runs it.
    fn take(&self, id: ColumnId) -> ColumnTake<'_> {
        let mut store = self.lock();
        loop {
            if let Some(found) = store.map.get(&id).map(Arc::clone) {
                store.hits += 1;
                return ColumnTake::Kept(found);
            }
            if store.running.insert(id) {
                store.runs += 1;
                return ColumnTake::Run(ColumnClaim { cache: self, id });
            }
            store = self
                .landed
                .wait(store)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }

    /// The passes read from the store and the passes run, since the start.
    #[must_use]
    pub fn counts(&self) -> (u64, u64) {
        let store = self.lock();
        (store.hits, store.runs)
    }

    /// Drop a realm's passes (its body or its artifact may be stated anew).
    pub fn forget(&self, realm: RealmId) {
        let mut store = self.lock();
        store.map.retain(|(r, ..), _| *r != realm);
        store.order.retain(|(r, ..)| *r != realm);
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, ColumnStore> {
        self.store
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

impl Default for ParentCache {
    fn default() -> ParentCache {
        ParentCache::with_capacity(PARENT_CACHE_ENTRIES)
    }
}

#[derive(Debug)]
struct Entry {
    mesh: Arc<ParentMesh>,
    /// The use counter's value at the last read.
    used: u64,
}

#[derive(Debug, Default)]
struct ParentStore {
    map: BTreeMap<(RealmId, ChunkKey), Entry>,
    /// The entries by their last use: the first is the least recently used.
    by_use: BTreeMap<u64, (RealmId, ChunkKey)>,
    use_seq: u64,
    /// The parents a reader has claimed and builds now.
    building: BTreeSet<(RealmId, ChunkKey)>,
    /// A realm's epoch: `forget` bumps it, and a claim from before keeps nothing.
    epochs: BTreeMap<RealmId, u64>,
    /// How many meshes the cache keeps (the library's own bound; the engine lifts it and sets
    /// the byte budget instead).
    capacity: usize,
    /// THE BYTE BUDGET (refutation of step 5's second half, finding 2): the meshes' bytes the
    /// cache keeps, a true bound — a count of entries at an estimated size was not one.
    budget_bytes: usize,
    /// Under the byte budget the cache never trims below this many meshes: one working set of
    /// the workers, so a budget too small for the parents in flight stalls nothing.
    floor: usize,
    /// The bytes of the meshes held now (`ParentMesh::bytes`, summed on keep and trim).
    held_bytes: usize,
    /// The counts (M8-2a): claims served from the map, claims that built, claims that waited on
    /// a build in flight (a wait counts once per claim, however many wakes it took).
    stats: ParentStats,
}

/// What the parent cache did since it started.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ParentStats {
    pub hits: u64,
    pub builds: u64,
    pub waits: u64,
    /// Meshes a drawn piece's own build left for its finer pieces ([`ParentCache::deposit`]).
    pub deposits: u64,
}

/// How many parent meshes the cache keeps by default (the library's tests and a bare lane). The
/// engine sizes it from its memory budget (`ParentCache::set_capacity`).
pub const PARENT_CACHE_ENTRIES: usize = 48;

/// What a claim found: the mesh (a hit), or the guard of the right to build it (a miss, claimed) — or, to a claim that
/// does not wait ([`ParentCache::get_free`]), that another reader builds it now.
#[derive(Debug)]
pub enum Claim<'a> {
    Hit(Arc<ParentMesh>),
    Build(ClaimGuard<'a>),
    Busy,
}

/// THE RIGHT TO BUILD one parent, held until `finish` (the mesh, or `None` to abandon). A guard
/// dropped any other way — a panic in the build — abandons the claim and wakes the waiters.
#[derive(Debug)]
pub struct ClaimGuard<'a> {
    cache: &'a ParentCache,
    realm: RealmId,
    key: ChunkKey,
    epoch: u64,
    done: bool,
}

impl ClaimGuard<'_> {
    /// End the claim: keep the mesh (or abandon with `None`) and wake the readers waiting on it.
    pub fn finish(mut self, mesh: Option<Arc<ParentMesh>>) {
        self.done = true;
        self.cache.land(self.realm, self.key, self.epoch, mesh);
    }
}

impl Drop for ClaimGuard<'_> {
    fn drop(&mut self) {
        if !self.done {
            self.cache.land(self.realm, self.key, self.epoch, None);
        }
    }
}

impl ParentCache {
    /// A cache that keeps `capacity` meshes (at least one).
    #[must_use]
    pub fn with_capacity(capacity: usize) -> ParentCache {
        ParentCache {
            store: Mutex::new(ParentStore {
                capacity: capacity.max(1),
                budget_bytes: usize::MAX,
                floor: 1,
                ..ParentStore::default()
            }),
            landed: std::sync::Condvar::new(),
            columns: ColumnCache::default(),
            newest: Mutex::new(BTreeMap::new()),
            parenting: Mutex::new(BTreeMap::new()),
            details: crate::detail::DetailCache::default(),
        }
    }

    /// ★ STATE A REALM'S PARENTING SLICES (the speed work, 2026-10-22; the renderer, each time a descent lands): the
    /// columns, sorted, whose slices are parents of the wanted pieces of a finer rung, with the slices they read
    /// ([`parent_slices`]). A drawn piece among them leaves its parent mesh for them ([`ParentCache::deposit`]).
    pub fn set_parenting(&self, realm: RealmId, columns: Arc<Vec<ParentSlices>>) {
        self.parenting
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(realm, columns);
    }

    /// ★ A DRAWN PIECE LEAVES ITS PARENT MESH (the speed work, 2026-10-22): where `key`'s column is one of the realm's
    /// parenting columns and no mesh of `key` is held or in flight, `make`'s mesh is kept — the mesh a finer piece's read
    /// would build ([`ParentMesh::build_in`] on the same view), made from the box the drawn piece has just sampled.
    /// MEASURED at the walker's stand: two parents in five a stand's pieces read were drawn pieces too, each box sampled
    /// twice.
    pub fn deposit(&self, realm: RealmId, key: ChunkKey, make: impl FnOnce() -> ParentMesh) {
        let column = (key.face, key.rung, key.x, key.y);
        let parenting = self
            .parenting
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&realm)
            .and_then(|c| {
                c.binary_search_by(|(col, _, _)| col.cmp(&column))
                    .ok()
                    .map(|at| c[at])
            })
            .is_some_and(|(_, lo, hi)| (key.z >= lo) & (key.z <= hi));
        if !parenting {
            return;
        }
        let guard = {
            let mut store = self.lock();
            if store.map.contains_key(&(realm, key)) | store.building.contains(&(realm, key)) {
                return;
            }
            store.building.insert((realm, key));
            store.stats.deposits += 1;
            let epoch = store.epochs.get(&realm).copied().unwrap_or(0);
            ClaimGuard {
                cache: self,
                realm,
                key,
                epoch,
                done: false,
            }
        };
        guard.finish(Some(Arc::new(make())));
    }

    /// ★ STATE A REALM'S NEWEST ARTIFACT (the lane, each time its book moves): what a job reads when its build starts.
    pub fn set_newest(&self, realm: RealmId, artifact: Arc<ArtifactCache>) {
        self.newest
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(realm, artifact);
    }

    /// ★ THE GROUND A JOB BUILDS ON, read when its build STARTS (the speed work, 2026-10-21): the realm's newest artifact
    /// when it is the job's own head at a later epoch — the tiles that landed while the job waited are read — and the
    /// view of it the key takes ([`build_view`]: rough where a fine tile its stencils read is still missing, coarse where
    /// a 16 m tile is); else the job's own (`job`, the view it was asked on). A realm's ground only grows, so the newer
    /// view holds every field the request found whole. MEASURED before: a job asked on the rough ground was built on it
    /// even when its tiles had landed while it waited in the queue, and built again on the fine ground after — 3 400–3 600
    /// such pieces in a login at the walker's stand.
    #[must_use]
    pub fn view_for(
        &self,
        realm: RealmId,
        body: &BodyDefinition,
        job: Option<&Arc<ArtifactCache>>,
        key: ChunkKey,
    ) -> Option<Arc<ArtifactCache>> {
        let newest = self
            .newest
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&realm)
            .map(Arc::clone);
        match (job, newest) {
            (Some(asked), Some(newest))
                if (newest.head == asked.head) & (newest.epoch > asked.epoch) =>
            {
                Some(build_view(&newest, body, key))
            }
            (asked, _) => asked.map(Arc::clone),
        }
    }

    /// The column passes the workers share ([`ColumnCache`]).
    #[must_use]
    pub fn columns(&self) -> &ColumnCache {
        &self.columns
    }

    /// The detail maps the workers share (ruling B124).
    #[must_use]
    pub fn details(&self) -> &crate::detail::DetailCache {
        &self.details
    }

    /// Resize: the oldest leave when the new bound is smaller than what is held.
    pub fn set_capacity(&self, capacity: usize) {
        let mut store = self.lock();
        store.capacity = capacity.max(1);
        trim(&mut store);
    }

    /// How many meshes the cache keeps.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.lock().capacity
    }

    /// BOUND THE CACHE BY BYTES: keep meshes while their bytes fit `bytes`, never fewer than
    /// `floor` of them (at least one), and lift the count bound out of the way. The oldest leave
    /// at once when what is held passes the new budget.
    pub fn set_budget_bytes(&self, bytes: usize, floor: usize) {
        let mut store = self.lock();
        store.capacity = usize::MAX;
        store.budget_bytes = bytes;
        store.floor = floor.max(1);
        trim(&mut store);
    }

    /// The byte budget (unbounded until `set_budget_bytes`).
    #[must_use]
    pub fn budget_bytes(&self) -> usize {
        self.lock().budget_bytes
    }

    /// The bytes of the meshes held now.
    #[must_use]
    pub fn held_bytes(&self) -> usize {
        self.lock().held_bytes
    }

    /// The parent mesh of `key` in `realm`: the cached one, a build in flight waited for, or a
    /// fresh build kept for the next reader. `None` for a key outside the body.
    #[must_use]
    pub fn get(
        &self,
        realm: RealmId,
        body: &BodyDefinition,
        artifact: Option<&ArtifactCache>,
        key: ChunkKey,
    ) -> Option<Arc<ParentMesh>> {
        self.fetch(realm, body, artifact, key, true).flatten()
    }

    /// ★ [`ParentCache::get`] THAT NEVER WAITS (the speed work, 2026-10-21): `None` while another reader builds the mesh
    /// (ask again with [`ParentCache::get`]), else what `get` answers — so a reader takes or builds every other parent it
    /// needs before it waits on one in flight.
    #[must_use]
    pub fn get_free(
        &self,
        realm: RealmId,
        body: &BodyDefinition,
        artifact: Option<&ArtifactCache>,
        key: ChunkKey,
    ) -> Option<Option<Arc<ParentMesh>>> {
        self.fetch(realm, body, artifact, key, false)
    }

    /// [`ParentCache::get`] (`wait`) or [`ParentCache::get_free`].
    fn fetch(
        &self,
        realm: RealmId,
        body: &BodyDefinition,
        artifact: Option<&ArtifactCache>,
        key: ChunkKey,
        wait: bool,
    ) -> Option<Option<Arc<ParentMesh>>> {
        // ★ A ROUGH MESH IS NOT A FINE READER'S (B86 item 7; ruling B95): the parent stands on the ground the reader's
        // view reads there — a mesh built on a coarser ground before is built again.
        let ground =
            artifact
                .zip(body.macro_lattice())
                .map_or(ParentGround::Any, |(a, lattice)| {
                    if a.is_rough(&lattice, key) {
                        ParentGround::Any
                    } else if a.is_coarse(&lattice, key) {
                        ParentGround::Coarse
                    } else {
                        ParentGround::Fine
                    }
                });
        match self.claim_with(realm, key, ground, wait) {
            Claim::Hit(found) => Some(Some(found)),
            Claim::Build(guard) => {
                let built =
                    ParentMesh::build_in(body, artifact, realm, key, &self.columns).map(Arc::new);
                guard.finish(built.clone());
                Some(built)
            }
            Claim::Busy => None,
        }
    }

    /// Claim `key`: a hit returns at once (and refreshes its use); a miss another reader builds
    /// WAITS, then reads a hit; a miss nobody builds is claimed, and the guard must `finish`.
    pub fn claim(&self, realm: RealmId, key: ChunkKey) -> Claim<'_> {
        self.claim_for(realm, key, ParentGround::Any)
    }

    /// [`ParentCache::claim`] for a reader that wants the parent on `ground` at least: a held mesh built on a coarser
    /// ground is then a miss, built again in its place.
    pub fn claim_for(&self, realm: RealmId, key: ChunkKey, ground: ParentGround) -> Claim<'_> {
        self.claim_with(realm, key, ground, true)
    }

    /// [`ParentCache::claim_for`], waiting on a mesh in flight (`wait`) or answering [`Claim::Busy`].
    fn claim_with(
        &self,
        realm: RealmId,
        key: ChunkKey,
        ground: ParentGround,
        wait: bool,
    ) -> Claim<'_> {
        let mut store = self.lock();
        let mut waited = false;
        loop {
            let usable = store
                .map
                .get(&(realm, key))
                .is_some_and(|e| ground.takes(&e.mesh));
            if usable {
                let found = touch(&mut store, realm, key);
                store.stats.hits += 1;
                store.stats.waits += u64::from(waited);
                return Claim::Hit(found);
            }
            if !store.building.contains(&(realm, key)) {
                store.building.insert((realm, key));
                store.stats.builds += 1;
                store.stats.waits += u64::from(waited);
                let epoch = store.epochs.get(&realm).copied().unwrap_or(0);
                return Claim::Build(ClaimGuard {
                    cache: self,
                    realm,
                    key,
                    epoch,
                    done: false,
                });
            }
            if !wait {
                return Claim::Busy;
            }
            waited = true;
            store = self
                .landed
                .wait(store)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }

    /// The counts since the start.
    #[must_use]
    pub fn stats(&self) -> ParentStats {
        self.lock().stats
    }

    /// A claim lands: the mesh is kept when the realm's epoch is the claim's, and the waiters
    /// wake either way.
    fn land(&self, realm: RealmId, key: ChunkKey, epoch: u64, mesh: Option<Arc<ParentMesh>>) {
        {
            let mut store = self.lock();
            store.building.remove(&(realm, key));
            let current = store.epochs.get(&realm).copied().unwrap_or(0);
            if let Some(mesh) = mesh.filter(|_| current == epoch) {
                keep(&mut store, realm, key, mesh);
            }
        }
        self.landed.notify_all();
    }

    /// Keep a mesh; the oldest leaves when the bound is passed.
    pub fn insert(&self, realm: RealmId, key: ChunkKey, mesh: Arc<ParentMesh>) {
        let mut store = self.lock();
        keep(&mut store, realm, key, mesh);
    }

    /// Drop every mesh of a realm and refuse the builds in flight for it: its body may be stated
    /// anew with another seed. A walk of the store — a forget is a realm leaving the window, not
    /// a per-frame event.
    pub fn forget(&self, realm: RealmId) {
        {
            let mut store = self.lock();
            store.map.retain(|(r, _), _| *r != realm);
            store.by_use.retain(|_, (r, _)| *r != realm);
            store.building.retain(|(r, _)| *r != realm);
            store.held_bytes = store.map.values().map(|e| e.mesh.bytes()).sum();
            *store.epochs.entry(realm).or_insert(0) += 1;
        }
        self.columns.forget(realm);
        self.details.forget(realm);
        self.newest
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&realm);
        self.parenting
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&realm);
        self.landed.notify_all();
    }

    /// How many meshes the cache holds.
    #[must_use]
    pub fn len(&self) -> usize {
        self.lock().map.len()
    }

    /// Whether the cache holds nothing.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, ParentStore> {
        self.store
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// Refresh a held entry's use and hand out its mesh: two map operations, never a scan.
fn touch(store: &mut ParentStore, realm: RealmId, key: ChunkKey) -> Arc<ParentMesh> {
    store.use_seq += 1;
    let now = store.use_seq;
    let entry = store.map.get_mut(&(realm, key)).expect("held");
    let before = entry.used;
    entry.used = now;
    let mesh = Arc::clone(&entry.mesh);
    store.by_use.remove(&before);
    store.by_use.insert(now, (realm, key));
    mesh
}

/// Keep a mesh in the store (a held key is replaced and refreshed) and trim to the bound.
fn keep(store: &mut ParentStore, realm: RealmId, key: ChunkKey, mesh: Arc<ParentMesh>) {
    store.use_seq += 1;
    let now = store.use_seq;
    store.held_bytes += mesh.bytes();
    if let Some(old) = store.map.insert((realm, key), Entry { mesh, used: now }) {
        store.by_use.remove(&old.used);
        store.held_bytes -= old.mesh.bytes();
    }
    store.by_use.insert(now, (realm, key));
    trim(store);
}

/// The least recently used leave until the store holds its capacity AND its bytes fit the
/// budget — the byte bound stops at the floor, so a working set always stays.
fn trim(store: &mut ParentStore) {
    while store.map.len() > store.capacity || over_budget(store) {
        let (_, key) = store.by_use.pop_first().expect("as many uses as entries");
        let gone = store.map.remove(&key).expect("held");
        store.held_bytes -= gone.mesh.bytes();
    }
}

/// Whether the held bytes pass the budget with more than the floor held.
fn over_budget(store: &ParentStore) -> bool {
    store.held_bytes > store.budget_bytes && store.map.len() > store.floor
}

/// THE COARSE KEY (the shadow ladder, D8-8's shadow cost): the chunk `steps` rungs up that holds
/// this chunk's volume — each axis halved a step at a time, as `parent_keys` halves one step.
/// `None` past the body's top rung or off the coarser rung's grid.
#[must_use]
pub fn coarse_key(body: &BodyDefinition, key: ChunkKey, steps: u8) -> Option<ChunkKey> {
    let rung = key.rung.checked_add(steps)?;
    if rung >= body.ladder().rungs {
        return None;
    }
    let edge = CHUNK_EDGE as i32;
    let last = (body.ladder().cells_per_edge(rung) as i32 - 1) / edge;
    let top = vd_terrain::digest::top_chunk_z(body, rung);
    let div = 1i32 << steps;
    let (x, y, z) = (
        key.x.div_euclid(div),
        key.y.div_euclid(div),
        key.z.div_euclid(div),
    );
    let inside = (x >= 0) & (x <= last) & (y >= 0) & (y <= last) & (z >= 0) & (z <= top);
    inside.then_some(ChunkKey {
        face: key.face,
        rung,
        x,
        y,
        z,
    })
}

/// THE PARENTS a chunk's geomorph reads: none at the top rung; else the chunk at the next
/// coarser rung that holds this chunk's footprint, and its neighbours on every side this chunk
/// FACES — across the face, the side its halo lies on (a lower half's halo stands over the
/// parent's own halo column, whose radial crossings no box can build: the groups past the box
/// do not exist, so that column's surface is the lateral neighbour's, which holds it as its own
/// last column; MEASURED before this, a halo vertex found only a cave 33 m down); radially, the
/// side it faces (a lower half looks down, an upper half up), because the coarser surface
/// stands within its gap bound of the finer one and may cross into the next chunk. Up to eight
/// keys, only those inside the face and the band; a halo across a face seam reads the field.
#[must_use]
pub fn parent_keys(body: &BodyDefinition, key: ChunkKey) -> Vec<ChunkKey> {
    parent_keys_of(body, key)
}

/// ★ THE PARENTING SLICES of a wanted set (the speed work, 2026-10-22): every column of the next coarser rung a wanted
/// column's pieces read their parents in ([`parent_keys`]: the column over it and the neighbours its halves face), with
/// the slices they read — a piece at slice `z` reads `z ÷ 2` and the one its half faces, so the slices `z₀ … z₁` read
/// `⌊(z₀ − 1) / 2⌋ … ⌊(z₁ + 1) / 2⌋` — sorted, one entry a column — what [`ParentCache::set_parenting`] takes.
#[must_use]
pub fn parent_slices(wanted: &crate::ladder_view::WantedSet) -> Vec<ParentSlices> {
    let side = |i: i32| -> i32 { if i.rem_euclid(2) == 0 { -1 } else { 1 } };
    let mut out: Vec<ParentSlices> = wanted
        .wanted_columns()
        .flat_map(|((face, rung, x, y), (z0, z1))| {
            let (px, py) = (x.div_euclid(2), y.div_euclid(2));
            let (lo, hi) = ((z0 - 1).div_euclid(2), (z1 + 1).div_euclid(2));
            [
                ((face, rung + 1, px, py), lo, hi),
                ((face, rung + 1, px + side(x), py), lo, hi),
                ((face, rung + 1, px, py + side(y)), lo, hi),
                ((face, rung + 1, px + side(x), py + side(y)), lo, hi),
            ]
        })
        .collect();
    out.sort_unstable();
    // One entry a column: the slices of all its readers.
    let mut merged: Vec<ParentSlices> = Vec::with_capacity(out.len());
    for (column, lo, hi) in out {
        match merged.last_mut() {
            Some((c, l, h)) if *c == column => {
                *l = (*l).min(lo);
                *h = (*h).max(hi);
            }
            _ => merged.push((column, lo, hi)),
        }
    }
    merged
}

/// [`parent_keys`].
fn parent_keys_of(body: &BodyDefinition, key: ChunkKey) -> Vec<ChunkKey> {
    let rungs = body.ladder().rungs;
    if key.rung + 1 >= rungs {
        return Vec::new();
    }
    let rung = key.rung + 1;
    let edge = CHUNK_EDGE as i32;
    let last = (body.ladder().cells_per_edge(rung) as i32 - 1) / edge;
    let top = vd_terrain::digest::top_chunk_z(body, rung);
    let side = |i: i32| -> i32 { if i.rem_euclid(2) == 0 { -1 } else { 1 } };
    let (px, py, pz) = (
        key.x.div_euclid(2),
        key.y.div_euclid(2),
        key.z.div_euclid(2),
    );
    let mut out = Vec::new();
    for dx in [0, side(key.x)] {
        for dy in [0, side(key.y)] {
            for dz in [0, side(key.z)] {
                let (x, y, z) = (px + dx, py + dy, pz + dz);
                let inside =
                    (x >= 0) & (x <= last) & (y >= 0) & (y <= last) & (z >= 0) & (z <= top);
                if inside {
                    out.push(ChunkKey {
                        face: key.face,
                        rung,
                        x,
                        y,
                        z,
                    });
                }
            }
        }
    }
    out
}

/// ★ THE QUARTER a vertex stands over in its chunk's footprint ([`ChunkGeometry::quarters`]): the finer column a vertex of
/// its first half-edge of cells along each face axis stands over is the low one (`qx = 0`), of its second half the high one —
/// the two finer chunks of the next finer rung split this one's [`CHUNK_EDGE`] cells in halves.
#[must_use]
pub fn vertex_quarter(v: [i16; 3]) -> u8 {
    let half = (CHUNK_EDGE as i32 / 2) * vd_terrain::VERTEX_QUANTUM;
    u8::from(i32::from(v[0]) >= half) + 2 * u8::from(i32::from(v[1]) >= half)
}

/// ★ A VERTEX'S PLACE ON ITS PIECE'S DETAIL MAP (ruling B124): its two face-axis quanta past the halo's first column
/// (`v + 256`, so the halo's `−1` reads nought) — the extractor's vertices stand in `[−256, 62·256]`.
#[must_use]
pub fn detail_uv_of(v: [i16; 3]) -> [u16; 2] {
    let q = vd_terrain::VERTEX_QUANTUM;
    [(i32::from(v[0]) + q) as u16, (i32::from(v[1]) + q) as u16]
}

/// THE PARENT HIT NEAREST A RADIUS along a vertex's radial: over the parents the vertex reads (none
/// on the face seam, whose vertex reads the field from both faces alike), the radial's crossing
/// with a parent triangle nearest `near_m`, with the parent's shade there; a tie goes to the lower.
fn nearest_parent_hit(
    parent_meshes: &[Arc<ParentMesh>],
    at_seam: bool,
    key: ChunkKey,
    v: [i16; 3],
    dir: DVec3,
    near_m: f64,
) -> Option<(f64, DVec3)> {
    parent_meshes
        .iter()
        .filter(|_| !at_seam)
        .fold(None, |best: Option<(f64, DVec3)>, pm| {
            let (a, b) = parent_cell(key, pm.key(), v);
            let hit = pm.radial_hit(a, b, dir, near_m);
            match (best, hit) {
                (Some((b, _)), Some((h, s)))
                    if ((h - near_m).abs(), h) < ((b - near_m).abs(), b) =>
                {
                    Some((h, s))
                }
                (None, Some(h)) => Some(h),
                (b, _) => b,
            }
        })
}

/// THE COARSER FIELD'S OWN NORMAL along a direction at a rung (2026-09-24): the surface's slope read
/// one coarser cell to each side along two tangents, the normal turned to face out along the
/// radial. `None` where the field holds no row there (a tile not here).
fn field_normal(
    body: &BodyDefinition,
    artifact: Option<&ArtifactCache>,
    dir: DVec3,
    rung: u8,
) -> Option<DVec3> {
    let step = f64::from(vd_seed::ladder::cell_m(rung)) / body.radius_m();
    let t1 = dir.any_orthonormal_vector();
    let t2 = dir.cross(t1);
    let at = |d: DVec3| -> Option<DVec3> {
        let u = d.normalize();
        coarser_field_m(body, artifact, u.to_array(), rung).map(|h| u * h)
    };
    // All four sides read, or none: one combined answer, no early exit per side.
    at(dir + t1 * step)
        .zip(at(dir - t1 * step))
        .zip(at(dir + t2 * step).zip(at(dir - t2 * step)))
        .map(|((a1, a2), (b1, b2))| {
            let n = (a1 - a2).cross(b1 - b2).normalize_or_zero();
            n * n.dot(dir).signum()
        })
}

/// The parent's lattice cell `(a, b)` under a finer vertex: the finer chunk's face cell in
/// quanta, halved (two finer cells to a coarser one), less the parent box's origin — exact in
/// integers, so a shared vertex reads the same cell from both its chunks.
fn parent_cell(key: ChunkKey, parent: ChunkKey, v: [i16; 3]) -> (i32, i32) {
    let edge = i64::from(CHUNK_EDGE as i32);
    let q = i64::from(vd_terrain::VERTEX_QUANTUM as i16);
    let cell = |fine: i32, coarse: i32, quanta: i16| -> i32 {
        let global = i64::from(fine) * edge * q + i64::from(quanta);
        let local = global - i64::from(coarse) * edge * q * 2;
        local.div_euclid(q * 2) as i32
    };
    (cell(key.x, parent.x, v[0]), cell(key.y, parent.y, v[1]))
}

/// Run the recipe and the extractor for one chunk and turn the result into engine floats; `None`
/// for a key outside the body (the lane never submits one, so this is the seam's own refusal).
/// The geomorph's targets come from a fresh parent cache: the lane's workers share one through
/// [`geometry_with`].
#[must_use]
pub fn geometry_of(body: &BodyDefinition, key: ChunkKey) -> Option<ChunkGeometry> {
    // A fresh, private cache: the realm named in it is nobody's.
    geometry_with(body, None, RealmId::Planet(0), key, &ParentCache::default())
}

/// ★ THE VIEW A CHUNK IS BUILT ON (ruling B86 item 7; ruling B95): the rough view where a fine tile its stencils read
/// has not landed, the coarse view where a 16 m tile has not, else the whole cache — so its own field, its parents' and
/// its morph's are one ground.
fn build_view(
    artifact: &Arc<ArtifactCache>,
    body: &BodyDefinition,
    key: ChunkKey,
) -> Arc<ArtifactCache> {
    match body.macro_lattice() {
        Some(lattice) if artifact.is_rough(&lattice, key) => Arc::new(artifact.rough_view()),
        Some(lattice) if artifact.is_coarse(&lattice, key) => Arc::new(artifact.coarse_view()),
        _ => Arc::clone(artifact),
    }
}

/// ★ THE FIELD A CHUNK READS (slice 8c stage C4c): `Some(None)` without an artifact (the recipe's
/// own coarse relief), `Some(Some(field))` when the artifact's field for this chunk is whole, and
/// `None` while it is not — the build makes nothing, and the coarser rung stands (ruling F9). A
/// body with no macro lattice (too small for one) reads the recipe whatever it was shipped.
#[must_use]
pub fn field_of(
    body: &BodyDefinition,
    artifact: Option<&ArtifactCache>,
    key: ChunkKey,
) -> Option<Option<SharedField>> {
    let Some(artifact) = artifact else {
        return Some(None);
    };
    let Some(lattice) = body.macro_lattice() else {
        return Some(None);
    };
    match artifact.field_for(&lattice, key) {
        FieldPick::Ready(field) | FieldPick::Rough(field) | FieldPick::Coarse(field) => {
            Some(Some(field))
        }
        FieldPick::Waiting => None,
    }
}

/// ★ A NARROWER RIVER'S SHARE (slice W2; the one-volume revision §3.5 item 3) from the fine water map's answer at a
/// vertex: the wet share at the rung where no water holds the cell whole — a river narrower than the level's cell, a
/// TINT on the ground, never geometry (a whole water is the sheet's); nought beyond the fine levels.
pub(crate) fn share_of(water: vd_terrain::fine::read::FineWater) -> u8 {
    // ★ A BENCH'S CONTROL (the far river band's A/B, ruling B351): `VD_BENCH_NARROW=off` draws no narrower river's tint.
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *OFF.get_or_init(|| std::env::var("VD_BENCH_NARROW").is_ok_and(|v| v.trim() == "off")) {
        return 0;
    }
    match water {
        vd_terrain::fine::read::FineWater::Held { level, wet }
            if level == vd_terrain::fine::stitch::MISSING =>
        {
            wet.clamp(0, 255) as u8
        }
        _ => 0,
    }
}

/// The coarser surface along a direction, for a vertex with no parent triangle on its radial: the
/// artifact's field at that rung (`None` where the field holds no row there), or the recipe's own
/// relief without an artifact.
pub(crate) fn coarser_field_m(
    body: &BodyDefinition,
    artifact: Option<&ArtifactCache>,
    dir: [f64; 3],
    rung: u8,
) -> Option<f64> {
    let Some(artifact) = artifact else {
        return Some(vd_terrain::height::height_m(body, dir, rung));
    };
    let Some(lattice) = body.macro_lattice() else {
        return Some(vd_terrain::height::height_m(body, dir, rung));
    };
    let field = artifact.field_at_rung(&lattice, rung)?;
    vd_terrain::height::height_field_m(body, &*field, dir, rung)
}

/// ★ THE SEALED HOLLOWS ARE DRAWN AS ROCK (ruling B22 step 2; the owner, 2026-09-28: *"do we need
/// to render what's underneath the surface? … there are no caves entrances visible"*).
///
/// The recipe carves its caverns and tubes only in a depth band under each column's own surface,
/// never shallower than the body's drawn minimum (8 to 30 m, `vd_terrain::body::Caves`), so every
/// hollow has rock over it and no entrance. From any eye outside the rock its walls are never seen,
/// yet they were meshed and drawn like the ground: MEASURED at the owner's stand (the covered share,
/// `VD_TERRAIN_COVERED=1`), 41 % of all the ground's triangles, 86 % at rung 2 — and the builders'
/// dearest vertices, because a cave vertex meets no parent triangle and reads the coarser field five
/// times. So the DRAWN mesh takes a hollow cell with rock over it in its own column as rock. The
/// world keeps its caves: the cells the server holds and collides against are the recipe's, and
/// only the copy the extractor reads here is sealed.
///
/// The test is exact for today's ground — a height field with hollows in a band under it, no
/// overhang — and errs only toward drawing: a hollow whose roof lies in the chunk above, beyond
/// the box, keeps its walls (they are sealed all the same, and hidden). Overhangs (8f) and a dug
/// opening (the edit system) will need the hollow's reach to the open air instead
/// (`docs/design/DEFERRED.md`, the speed step).
///
/// Example. Twelve metres under the belt's plain a tube four metres wide runs through a rung-2
/// chunk. The box sees rock over each of its cells, so the extractor meets no surface there and
/// the chunk is built and drawn as the plain alone; the shard's own cells still hold the tube.
#[must_use]
pub fn sealed_hollows(
    body: &BodyDefinition,
    samples: &vd_terrain::lattice::SampleBox,
) -> Option<vd_terrain::lattice::SampleBox> {
    let rung = samples.key.rung;
    let carves = vd_terrain::carve::tubes_carve_at(body, rung)
        | vd_terrain::carve::caverns_carve_at(body, rung);
    // ★ ONLY WHERE A RUNG CARVES (the speed step, 2026-10-20): the box holds no hollow at a rung neither field carves, so
    // the scan is not run there (rungs 4 and up on the home planet; MEASURED 5 % of every build before).
    let hollow = carves && has_sealed_hollow(samples);
    hollow.then(|| {
        let mut sealed = samples.clone();
        seal_hollows(&mut sealed);
        sealed
    })
}

/// The box's columns, each from its top cell down: `(a, b)` over the box's cells, halo included.
const BOX_LO: i32 = -vd_terrain::lattice::HALO;
const BOX_HI: i32 = CHUNK_EDGE as i32;

/// Whether some column of the box holds a hollow cell (air) under a rock cell of its own.
///
/// ★ A LAYER AT A TIME, TOP DOWN (the speed step, 2026-10-20): the box is stored layer by layer, so each layer is one run of
/// memory and every column keeps whether it has met rock yet; a column walked cell by cell read one cell in every 4 356.
fn has_sealed_hollow(samples: &vd_terrain::lattice::SampleBox) -> bool {
    use vd_terrain::lattice::SampleBox;
    const LAYER: usize = vd_terrain::lattice::BOX_EDGE * vd_terrain::lattice::BOX_EDGE;
    let mut rock_over = [false; LAYER];
    (BOX_LO..=BOX_HI).rev().any(|c| {
        let start = SampleBox::index(BOX_LO, BOX_LO, c);
        let mut sealed = false;
        for (over, cell) in rock_over
            .iter_mut()
            .zip(&samples.cells[start..start + LAYER])
        {
            let air = cell.gap >= 0;
            sealed |= air & *over;
            *over |= !air;
        }
        sealed
    })
}

/// Every hollow cell under a rock cell of its own column becomes rock just inside the surface
/// (gap −1), of the stratum over it.
fn seal_hollows(samples: &mut vd_terrain::lattice::SampleBox) {
    use vd_terrain::lattice::SampleBox;
    for b in BOX_LO..=BOX_HI {
        for a in BOX_LO..=BOX_HI {
            let mut rock: Option<vd_terrain::chunk::Cell> = None;
            for c in (BOX_LO..=BOX_HI).rev() {
                let i = SampleBox::index(a, b, c);
                let cell = samples.cells[i];
                match (cell.gap >= 0, rock) {
                    (true, Some(over)) => {
                        samples.cells[i] = vd_terrain::chunk::Cell {
                            stratum: over.stratum,
                            gap: -1,
                        };
                    }
                    (false, _) => rock = Some(cell),
                    (true, None) => {}
                }
            }
        }
    }
}

/// [`geometry_of`] with the lane's parent cache, for the chunk of `realm`.
///
/// A chunk's build is TWO STEPS, and this is the pair run together: the SAMPLE step
/// ([`vd_terrain::lattice::sample_box`]) reads the recipe into a box of cells, and the GEOMETRY
/// step ([`geometry_from`]) turns that box into a mesh. They are named apart because a second
/// builder may do the sample step elsewhere — the card computes the same box byte for byte
/// (`vd_terrain::gpu`) — and hand the box to the same geometry step (ruling F9 item 2).
#[must_use]
pub fn geometry_with(
    body: &BodyDefinition,
    artifact: Option<&ArtifactCache>,
    realm: RealmId,
    key: ChunkKey,
    parents: &ParentCache,
) -> Option<ChunkGeometry> {
    geometry_with_thin(
        body,
        artifact,
        realm,
        key,
        parents,
        false,
        SheetWords::default(),
    )
}

/// [`geometry_with`], its flat ground and its deep sea's sheet thinned when `thin` (ruling B127, `crate::thin`), the sea
/// floor painted by the realm's snow line and the waves' wind at its season ([`SheetWords`]).
#[must_use]
pub fn geometry_with_thin(
    body: &BodyDefinition,
    artifact: Option<&ArtifactCache>,
    realm: RealmId,
    key: ChunkKey,
    parents: &ParentCache,
    thin: bool,
    words: SheetWords,
) -> Option<ChunkGeometry> {
    let field = field_of(body, artifact, key)?;
    let read = field.as_deref().map(|f| f as &dyn ZField);
    let column = parents
        .columns()
        .column(realm, ground_id(artifact), body, read, key)?;
    let samples = sample_box_in(body, read, key, &column)?;
    let mut geometry =
        geometry_from_thin(body, artifact, realm, key, &samples, parents, thin, words)?;
    // ★ THE DETAIL MAP (ruling B124): the footprint's, for a piece with ground to shade; a fine level that starts on a
    // coarser ground than the piece's own builds the piece again once the finer ground lands (never a reason for the
    // login's loading screen to wait).
    if !geometry.vertices.is_empty() {
        let start = crate::detail::fine_ground_of(body, artifact, key);
        geometry.detail = parents
            .details()
            .map(realm, body, artifact, key, (start, words.season));
        geometry.coarse |= start != crate::detail::FineGround::Whole;
        // ★ THE PLANTS WAIT FOR THE CLIMATE RECORD (ruling B220) as the sea waits for its wind: built again when it lands.
        geometry.dry |= geometry
            .detail
            .as_ref()
            .is_some_and(|d| d.material.awaits_climate);
        // ★ …AND FOR THEIR CANOPY PLANES (ruling B379): built again once the planes its words waited for are made.
        geometry.canopy_wait = geometry
            .detail
            .as_ref()
            .map(|d| d.material.canopy_wait.clone())
            .unwrap_or_default();
    }
    geometry.field_level = field.as_deref().map_or(NO_FIELD, |f| f.level());
    // ★ A FAR PIECE WAITS FOR THE FAR LAKES (ruling B116 part 2): built on a pyramid level before the list is folded in.
    geometry.far = (geometry.field_level != NO_FIELD
        && geometry.field_level >= 1
        && artifact.is_some_and(|a| !a.far_applied()))
        // ★ …and a piece whose far texels drew before the far record (ruling B398 step 4: their canopy is its fold's).
        || geometry
            .detail
            .as_ref()
            .is_some_and(|d| d.material.awaits_far);
    geometry.built_on = artifact.map(ArtifactCache::stamp);
    geometry.rough |= artifact
        .zip(body.macro_lattice())
        .is_some_and(|(a, lattice)| a.is_rough(&lattice, key));
    mark_own_ground(&mut geometry, own_ground_coarse(body, artifact, key));
    geometry.own_ground = OldGround::of(body, artifact, key);
    // (A bench's reading, `VD_DEBUG_PLANTS_NONE`, B373's stair-steps: each piece's build and the words that build it again.)
    if std::env::var_os("VD_DEBUG_PLANTS_NONE").is_some() {
        eprintln!(
            "PIECE {:?} rung {} x {} y {} z {} rough {} coarse {} coarse_ground {} dry {} far {} detail {}",
            key.face,
            key.rung,
            key.x,
            key.y,
            key.z,
            geometry.rough,
            geometry.coarse,
            geometry.coarse_ground,
            geometry.dry,
            geometry.far,
            geometry.detail.is_some()
        );
    }
    Some(geometry)
}

/// ★ WHETHER A PIECE'S OWN GROUND STANDS ON THE 128 m VIEW (ruling B95; B373): built on a coarse view, or the 16 m level
/// serving the key with one of its 16 m tiles not landed.
fn own_ground_coarse(
    body: &BodyDefinition,
    artifact: Option<&ArtifactCache>,
    key: ChunkKey,
) -> bool {
    artifact
        .zip(body.macro_lattice())
        .is_some_and(|(a, lattice)| a.is_coarse(&lattice, key))
}

/// ★ THE PIECE'S OWN GROUND WORD (B373, the owner: "Only when complete"): its own ground on the 128 m view makes it coarse
/// (built again once the 16 m tiles land) AND incomplete; a coarseness the piece already carries from its detail map or a
/// parent's mesh leaves it complete.
fn mark_own_ground(geometry: &mut ChunkGeometry, own_coarse: bool) {
    geometry.coarse |= own_coarse;
    geometry.coarse_ground = own_coarse;
}

/// THE GEOMETRY STEP of a chunk's build: the mesh, the vertices, the morph targets and the normals
/// from a box of cells somebody already sampled. The box is the recipe's own output, whoever
/// computed it.
#[must_use]
pub fn geometry_from(
    body: &BodyDefinition,
    artifact: Option<&ArtifactCache>,
    realm: RealmId,
    key: ChunkKey,
    samples: &vd_terrain::lattice::SampleBox,
    parents: &ParentCache,
) -> Option<ChunkGeometry> {
    geometry_from_thin(
        body,
        artifact,
        realm,
        key,
        samples,
        parents,
        false,
        SheetWords::default(),
    )
}

/// [`geometry_from`], its flat ground and its deep sea's sheet thinned when `thin` (ruling B127, `crate::thin`), the sea
/// floor painted by the realm's snow line and the waves' wind at its season ([`SheetWords`]).
#[must_use]
#[allow(
    clippy::too_many_arguments,
    reason = "the box's own inputs and the idle rebuild's two words"
)]
pub fn geometry_from_thin(
    body: &BodyDefinition,
    artifact: Option<&ArtifactCache>,
    realm: RealmId,
    key: ChunkKey,
    samples: &vd_terrain::lattice::SampleBox,
    parents: &ParentCache,
    thin: bool,
    words: SheetWords,
) -> Option<ChunkGeometry> {
    // The drawn mesh reads the box with its sealed hollows as rock (see [`sealed_hollows`]).
    let sealed = sealed_hollows(body, samples);
    let ground = sealed.as_ref().unwrap_or(samples);
    // ★ THE WATER'S OWN SURFACE (`crate::top`, on by default, `VD_WATER_TOP=0` off): the box's top under its columns'
    // water, where any holds water — the ground where dry, the water's level where wet, one vertex at the waterline.
    let top = crate::top::top_of(body, artifact, ground);
    let mut geometry = geometry_on(
        body,
        (artifact, realm, key),
        (ground, top.as_ref()),
        parents,
        (thin, words),
        false,
    )?;
    // ★ THE FLOOR UNDER THE WATER (ruling B331's V3a): a piece of the rungs within the water's own visibility whose box holds
    // water builds the box's ground too, kept to its wet triangles.
    if top.is_some() && key.rung <= crate::under_water::floor_rung(body.ladder().rungs) {
        geometry.floor = geometry_on(
            body,
            (artifact, realm, key),
            (ground, None),
            parents,
            (thin, words),
            true,
        )
        .filter(|f| !f.triangles.is_empty())
        .map(Box::new);
    }
    Some(geometry)
}

/// [`geometry_from_thin`]'s piece on its box: on the top where `top` holds one (its parent mesh deposited for its finer
/// pieces), else on the ground; `floor_only` keeps only the ground's triangles with a vertex under the water (the old sheet's
/// own sides) and no sheet — the piece's floor ([`ChunkGeometry::floor`]).
#[allow(
    clippy::too_many_lines,
    reason = "the piece's one build, its stages in their order"
)]
fn geometry_on(
    body: &BodyDefinition,
    (artifact, realm, key): (Option<&ArtifactCache>, RealmId, ChunkKey),
    (ground, top): (&vd_terrain::lattice::SampleBox, Option<&crate::top::TopBox>),
    parents: &ParentCache,
    (thin, words): (bool, SheetWords),
    floor_only: bool,
) -> Option<ChunkGeometry> {
    let samples = top.map_or(ground, |t| &t.top);
    // ★ THE RIVERS' SHELTER (B348): the realm's words and lattice for the banks' canopy.
    let river_lattice = body.macro_lattice();
    let river_ctx = river_lattice
        .as_ref()
        .zip(parents.details().nodes().words(realm))
        .map(|(lattice, words)| RiverCtx {
            realm,
            words,
            lattice,
        });
    // ★ AND ITS FINER PIECES' PARENT MESH, made from the same box ([`ParentCache::deposit`]).
    if !floor_only {
        deposit_parent(body, artifact, realm, key, samples, parents);
    }
    let (mesh, shares) = match top {
        // ★ THE SHARE ON EACH COLUMN'S OWN SIDE (ruling B158, `crate::top::TopBox::share`).
        Some(t) => vd_terrain::extract::extract_top(&t.top, &t.share),
        None => (extract(samples), Vec::new()),
    };
    let half = (CHUNK_EDGE / 2) as i16 * vd_terrain::VERTEX_QUANTUM as i16;
    let origin = vertex_position_m(body, samples, [half, half, half]);
    let origin_m = [origin[0], origin[1], origin[2]];
    let mut vertices: Vec<[f32; 3]> = Vec::with_capacity(mesh.vertices.len());
    let mut quarters: Vec<u8> = Vec::with_capacity(mesh.vertices.len());
    let mut detail_uv: Vec<[u16; 2]> = Vec::with_capacity(mesh.vertices.len());
    let mut morph: Vec<f32> = Vec::with_capacity(mesh.vertices.len());
    let mut radials: Vec<[f32; 3]> = Vec::with_capacity(mesh.vertices.len());
    let mut heights: Vec<f32> = Vec::with_capacity(mesh.vertices.len());
    // Each ground vertex's radius and direction in the body's frame, for the sea's sheet (slice S1).
    let mut ground_r: Vec<f64> = Vec::with_capacity(mesh.vertices.len());
    let mut ground_dirs: Vec<vd_core::glam::DVec3> = Vec::with_capacity(mesh.vertices.len());
    let ladder_radius_m = body.ladder().radius_m();
    // The parent's shade at each vertex's target, where a parent triangle was hit (item 20).
    let mut shades: Vec<Option<DVec3>> = Vec::with_capacity(mesh.vertices.len());
    let sink_len = sink_m(body, key.rung);
    // The coarser rung's surface along each vertex's radial: where the radial meets a parent
    // mesh, nearest the vertex's own radius; the coarser FIELD where no parent triangle is on
    // it (a cave's own vertex, or a coarser surface past both parents); the top rung morphs to
    // itself.
    let coarser = key
        .rung
        .saturating_add(1)
        .min(body.ladder().rungs.saturating_sub(1));
    // ★ AN EMPTY PIECE READS NO PARENT (the speed step, 2026-10-20): its parents only give its vertices their targets, and
    // it has none. MEASURED at the window stand: 3 698 of 13 257 pieces empty, each fetching (and on a miss building) up
    // to eight parent meshes for nothing — and a rough parent marked the empty piece rough, so it was built a second time.
    let has_vertices = !mesh.vertices.is_empty();
    // ★ THE FREE PARENTS FIRST (the speed work, 2026-10-21): every parent another reader is not building is taken or
    // built now, and only then does the build wait on the ones in flight — the same meshes in the same order. MEASURED
    // before: siblings taken together waited on their one parent while the halo's parents they also read stood unbuilt.
    let keys: Vec<ChunkKey> = parent_keys(body, key)
        .into_iter()
        .filter(|_| has_vertices)
        .collect();
    let free: Vec<Option<Option<Arc<ParentMesh>>>> = keys
        .iter()
        .map(|p| parents.get_free(realm, body, artifact, *p))
        .collect();
    let parent_meshes: Vec<Arc<ParentMesh>> = keys
        .iter()
        .zip(free)
        .filter_map(|(p, now)| now.unwrap_or_else(|| parents.get(realm, body, artifact, *p)))
        .collect();
    // ★ ROUGH (B86 item 7): built on a rough view, or a parent's mesh stood on the rough ground.
    let rough =
        artifact.is_some_and(ArtifactCache::is_rough_view) | parent_meshes.iter().any(|p| p.rough);
    // ★ COARSE (ruling B95): built on a coarse view, or a parent's mesh stood on the 128 m ground under the 16 m level.
    let coarse = artifact.is_some_and(ArtifactCache::is_coarse_view)
        | parent_meshes.iter().any(|p| p.coarse);
    // How far the coarser surface can stand from this vertex: the sink of the coarser rung.
    let reach_m = sink_m(body, coarser);
    let mut fallbacks = 0u32;
    let mut seam = 0u32;
    // ★ THE MORPH'S MEASUREMENT TINT (`VD_TERRAIN_MORPH_TINT=1`, DEFERRED's player-view defects (c)): each vertex whose
    // radial met no parent triangle within the reach is drawn wet (its own water share whole), so a render shows where the
    // finer surface morphs onto the coarser FIELD instead of the coarser mesh. A run's switch, never a gate's path.
    let mut missed: Vec<bool> = Vec::with_capacity(mesh.vertices.len());
    // ★ THE SHORE'S MORPH, A BENCH SWITCH (`VD_TERRAIN_MORPH_LAKE=1`, DEFERRED's player-view defects (c)): the coarser rung's
    // field, read where a vertex finds no parent triangle within the reach — so a dry vertex standing over the coarser
    // rung's water morphs onto that water (the parent mesh is built on the top for exactly that), never onto the coarser
    // ground field tens of metres off it.
    let lake_morph = morph_lake_on() && coarser != key.rung;
    let coarser_water = artifact
        .filter(|_| lake_morph)
        .zip(body.macro_lattice().as_ref())
        .and_then(|(a, l)| a.field_at_rung(l, coarser));
    // THE FACE SEAM: a vertex on or past the face's edge (the halo across a seam, or the shared
    // edge itself) reads the coarser FIELD, from both faces alike — the parents are this face's
    // own, and the two faces would read two meshes for one vertex.
    let face_quanta = i64::from(body.ladder().cells_per_edge(key.rung))
        * i64::from(CHUNK_EDGE as i32)
        * i64::from(vd_terrain::VERTEX_QUANTUM as i16);
    let on_seam = |v: [i16; 3]| -> bool {
        let ga = i64::from(key.x)
            * i64::from(CHUNK_EDGE as i32)
            * i64::from(vd_terrain::VERTEX_QUANTUM as i16)
            + i64::from(v[0]);
        let gb = i64::from(key.y)
            * i64::from(CHUNK_EDGE as i32)
            * i64::from(vd_terrain::VERTEX_QUANTUM as i16)
            + i64::from(v[1]);
        (ga <= 0) | (ga >= face_quanta) | (gb <= 0) | (gb >= face_quanta)
    };
    for v in &mesh.vertices {
        let p = vertex_position_m(body, samples, *v);
        quarters.push(vertex_quarter(*v));
        detail_uv.push(detail_uv_of(*v));
        vertices.push([
            (p[0] - origin[0]) as f32,
            (p[1] - origin[1]) as f32,
            (p[2] - origin[2]) as f32,
        ]);
        let abs = vd_core::glam::DVec3::new(p[0], p[1], p[2]);
        let len = abs.length();
        let dir = abs / len;
        ground_r.push(len);
        ground_dirs.push(dir);
        let target_m = if coarser == key.rung {
            len
        } else {
            let at_seam = on_seam(*v);
            seam += u32::from(at_seam);
            // A hit farther than the two surfaces can stand apart is another surface (a cave
            // under this one): the field, then.
            let on_mesh = nearest_parent_hit(&parent_meshes, at_seam, key, *v, dir, len)
                .filter(|(h, _)| (h - len).abs() <= reach_m)
                .or_else(|| {
                    if !lake_morph {
                        return None;
                    }
                    let wet = coarser_water.as_deref().is_some_and(|f| {
                        let (face, a, b) =
                            vd_terrain::height::rung0_cell_of(body, [dir.x, dir.y, dir.z]);
                        match f.fine_water(face, coarser, 0, a, b) {
                            vd_terrain::fine::read::FineWater::Held { level, .. } => {
                                level != vd_terrain::fine::stitch::MISSING
                            }
                            // ★ R2: a narrower river the coarser column resolves holds its water too.
                            vd_terrain::fine::read::FineWater::River { .. } => true,
                            _ => false,
                        }
                    });
                    nearest_parent_hit(&parent_meshes, at_seam, key, *v, dir, len)
                        .filter(|(h, _)| wet & (*h < len))
                });
            let hit_shade = on_mesh.map(|(_, s)| s);
            let on_mesh = on_mesh.map(|(h, _)| h);
            // The coarser field, read only where no hit stands: the target then, and the
            // judge of what the vertex is — a SURFACE vertex with no parent triangle on its
            // radial is a fallback (counted; the gate bounds it), a vertex far under the field
            // is a cave's own and reads the field by nature.
            // With an artifact whose field holds no row on this radial (a tile not here), the
            // vertex keeps its own radius: no target, no morph, counted below as a fallback.
            let field = on_mesh.map_or_else(
                || coarser_field_m(body, artifact, [dir.x, dir.y, dir.z], coarser).unwrap_or(len),
                |_| len,
            );
            let missing = on_mesh.is_none() & !at_seam;
            missed.push(missing);
            fallbacks += u32::from(missing & ((field - len).abs() <= reach_m));
            // ★ THE COARSER SHADE AT A FIELD TARGET (2026-09-24; the owner, low over the belt's
            // highland: "the underneath of the first rung is visible when flying"). A vertex that
            // morphs onto the coarser FIELD — a cave's own roof, wall or floor, which the coarser
            // rung does not hold; a steep riser whose coarser surface stands past the reach; a
            // vertex on the face seam — lands on the coarser ground at the band's far edge, so it
            // must SHADE like that ground there: the parent triangle the radial meets nearest the
            // target, else the field's own normal at it. MEASURED before (`ray_speck`, the 494 m
            // stand): such vertices kept their OWN normals, and the caves of rung 0 (26 m to 62 m
            // under the ground) closed onto the ground lit −0.70 to +0.02 against the ground's
            // +0.40, winning the depth test in dark tears along the ring's far edge (950 m, and
            // rung 1's at 1.9 km). A vertex whose field holds no row keeps its own normal.
            // (A hit within the reach carries its own shade; the field is read only without one.)
            let shade = hit_shade.or_else(|| {
                nearest_parent_hit(&parent_meshes, at_seam, key, *v, dir, field)
                    .filter(|(h, _)| (h - field).abs() <= reach_m)
                    .map(|(_, s)| s)
                    .or_else(|| field_normal(body, artifact, dir, coarser))
            });
            shades.push(shade);
            on_mesh.unwrap_or(field)
        };
        // The target as one metre along the radial from the vertex, and the radial itself (step 5).
        morph.push((target_m - len) as f32);
        radials.push([dir.x as f32, dir.y as f32, dir.z as f32]);
        heights.push((len - ladder_radius_m) as f32);
    }
    let normals = smooth_normals(&vertices, &mesh.triangles);
    // ★ THE ROCK AT EACH VERTEX AND AT ITS TARGET (ruling B75 item 4): the own slope, and the slope of the parent's shade
    // where the vertex morphs onto a parent triangle — the top rung's vertex is its own target.
    // The fields the narrower rivers' shares read: this rung's and the coarser one's, once a chunk.
    let lattice = body.macro_lattice();
    let share_field = |rung: u8| {
        artifact
            .zip(lattice.as_ref())
            .and_then(|(a, l)| a.field_at_rung(l, rung))
    };
    let (own_field, coarser_field) = (share_field(key.rung), share_field(coarser));
    // ★ EACH VERTEX'S FINE WATER AT ITS OWN RUNG, READ ONCE (the speed work, 2026-10-21): the narrower rivers' share
    // below and the sea sheet's level ([`sea_sheet_with`]) read the one answer of the one field — MEASURED before, the
    // fine water reads were a tenth of a piece, a third of them this one read twice.
    // ★ EACH VERTEX'S RUNG-0 CELL FOUND ONCE (the speed work, 2026-10-22) for both of its reads, its own rung's and the
    // coarser one's: the same cell `fine_water_at` finds, without its face and two inverse bends a second time.
    let cells: Vec<(vd_seed::bend::Face, i32, i32)> =
        if own_field.is_some() | coarser_field.is_some() {
            ground_dirs
                .iter()
                .map(|d| vd_terrain::height::rung0_cell_of(body, [d.x, d.y, d.z]))
                .collect()
        } else {
            Vec::new()
        };
    let own_water: Option<Vec<vd_terrain::fine::read::FineWater>> = own_field.as_deref().map(|f| {
        cells
            .iter()
            .map(|&(face, i, j)| f.fine_water(face, key.rung, 0, i, j))
            .collect()
    });
    let surface: Vec<[u8; 4]> = normals
        .iter()
        .zip(&radials)
        .enumerate()
        .map(|(i, (normal, radial))| {
            let own = crate::surface::vertex_rock(*normal, *radial);
            let target = shades.get(i).copied().flatten().map_or(own, |s| {
                crate::surface::vertex_rock([s.x as f32, s.y as f32, s.z as f32], *radial)
            });
            let tint = morph_tint_on() && missed.get(i).copied().unwrap_or(false);
            [
                own,
                target,
                if tint {
                    u8::MAX
                } else {
                    own_water.as_ref().map_or(0, |w| share_of(w[i]))
                },
                coarser_field.as_deref().map_or(0, |f| {
                    let (face, a, b) = cells[i];
                    share_of(f.fine_water(face, coarser, 0, a, b))
                }),
            ]
        })
        .collect();
    let packed_normals: Vec<[i16; 2]> = normals.iter().map(|n| oct_encode(*n)).collect();
    // The top rung morphs to itself and pushes no shade; every other rung one per vertex.
    let morph_normals: Vec<[i16; 2]> = if shades.is_empty() {
        packed_normals.clone()
    } else {
        shades
            .iter()
            .zip(packed_normals.iter())
            .map(|(shade, own)| {
                shade.map_or(*own, |s| oct_encode([s.x as f32, s.y as f32, s.z as f32]))
            })
            .collect()
    };
    // ★ THE SEA AGAIN (rulings B105 Q10, B106; slice S1): its sheet on the ground's own triangles, and the sea floor no
    // ray can reach under it left out of the drawn ground (B22 drew every ground triangle; the dry sea floor showed).
    let (sea, ground_triangles, dry, sheet_of) = match (top.is_some(), artifact) {
        // ★ ON THE TOP (`crate::top`): the ground's triangles where a vertex is dry, the water's sheet on the top's own
        // vertices for every other (wet or on the waterline at all three).
        (true, Some(artifact)) => {
            let (sea, ground_triangles, sheet_of) = crate::top::top_sheet(
                body,
                (artifact, words.season, river_ctx.as_ref()),
                key,
                (&mesh, &shares, ground),
                &vertices,
                (&ground_dirs, &ground_r, &morph),
                (&surface, &heights, &quarters),
            );
            // ★ A WIND OR A SEASON STILL ON ITS WAY (rulings B109, B157): the piece stands and is built again when it lands
            // (the top path never waited: a piece built before the wind kept a calm sea for good).
            let waiting = !artifact.wind_held() || waits_for_season(artifact, words.season);
            (sea, ground_triangles, waiting, sheet_of)
        }
        _ => sea_sheet_with(
            body,
            artifact,
            key,
            &mesh.triangles,
            (&ground_dirs, &ground_r, &morph),
            (&surface, &heights, &quarters),
            (origin_m, words.season),
            own_water.as_deref(),
            river_ctx.as_ref(),
        ),
    };
    // ★ THE FLOOR (V3a): the ground's triangles with a vertex the old sheet stands water over, and no sheet.
    let (mut sea, ground_triangles, sheet_of) = if floor_only {
        let wet = |g: u32| {
            sheet_of
                .get(g as usize)
                .and_then(|&i| sea.depth_m.get(i as usize))
                .is_some_and(|d| d[0] > 0.0)
        };
        let kept: Vec<[u32; 3]> = ground_triangles
            .into_iter()
            .filter(|t| t.iter().any(|&g| wet(g)))
            .collect();
        (SeaSheet::default(), kept, vec![u32::MAX; vertices.len()])
    } else {
        (sea, ground_triangles, sheet_of)
    };
    // ★ THE FLAT GROUND THINNED (ruling B127, `crate::thin`): the drawn triangles over flat ground re-fanned within a
    // sixteenth of a cell of the extracted surface and of its morph — every seam, quarter line, coast, sea floor and change
    // of rock or water kept (`thin_locks`); the sea floor no ray reaches stays at the list's end. Rung 0 draws no detail
    // map, so its vertices still carry its shade, and it keeps them all.
    // A piece of rung 0 (no detail map) or with no ground has no ground to thin; a piece with a sea sheet has its sheet.
    let sea_used: Vec<bool> = sheet_of.iter().map(|&i| i != u32::MAX).collect();
    sea.ground_of = vec![u32::MAX; sea.vertices.len()];
    for (g, &i) in sheet_of.iter().enumerate() {
        if let Some(slot) = sea.ground_of.get_mut(i as usize) {
            *slot = g as u32;
        }
    }
    let ground_thinnable = (key.rung > 0) & !ground_triangles.is_empty();
    let thinnable = ground_thinnable | !sea.triangles.is_empty();
    let thinned = thin & thinnable;
    // ★ THE SEA FLOOR'S LAWS over the piece (rulings B333–B335, `crate::sea_floor::law_at`): its seasons' average waves, its
    // coldest season, the photic depth — read by the sheet's deep test and the floor's words below.
    let sea_law = if floor_only || sea.vertices.is_empty() {
        None
    } else {
        let len =
            (origin_m[0] * origin_m[0] + origin_m[1] * origin_m[1] + origin_m[2] * origin_m[2])
                .sqrt();
        let g = f64::from(body.facts().gravity_mm_s2) / 1_000.0;
        artifact
            .and_then(ArtifactCache::wind)
            .filter(|_| len > 0.0)
            .and_then(|r| crate::sea_floor::law_at(r, origin_m.map(|c| c / len), g))
    };
    // ★ THE SEA SHEET THINNED OVER THE DEEP SEA (the speed step, part ten): `thin_sheet`.
    if thinned & !sea.triangles.is_empty() {
        thin_sheet(
            &mut sea,
            &sheet_of,
            &mesh.vertices,
            body,
            (key.rung, sea_law.as_ref()),
        );
    }
    let ground_triangles = if thin & ground_thinnable {
        let split = ground_triangles.len() - sea.floor_cut as usize;
        let targets: Vec<[f32; 3]> = vertices
            .iter()
            .zip(&radials)
            .zip(&morph)
            .map(|((p, r), m)| [p[0] + r[0] * m, p[1] + r[1] * m, p[2] + r[2] * m])
            .collect();
        let locked = thin_locks(&mesh.vertices, &quarters, &sea_used, &ground_triangles);
        let mut kept = crate::thin::thin(
            &ground_triangles[..split],
            &vertices,
            &targets,
            &locked,
            vd_seed::ladder::cell_m(key.rung) as f32 * crate::thin::THIN_TOLERANCE_CELLS,
        );
        kept.extend_from_slice(&ground_triangles[split..]);
        kept
    } else {
        ground_triangles
    };
    // ★ THE SEA FLOOR'S SEDIMENT (rulings B333–B335, `crate::sea_floor`): each water vertex's floor word holds its mud and its
    // carbonate share in the place of the narrower river's, by the floor's laws over the piece at the vertex's own depth (nought
    // shares, the sand, where no law holds); the shader draws the floor's albedo from them. Written AFTER the sheet's thinning,
    // whose deep test reads the same law itself.
    if !floor_only {
        for (word, depth) in sea.floor_surface.iter_mut().zip(&sea.depth_m) {
            let shares = sea_law.map_or_else(crate::sea_floor::FloorShares::default, |law| {
                law.at(f64::from(depth[0]), 0.0)
            });
            word[2] = (shares.mud * 255.0).round() as u8;
            word[3] = (shares.carbonate * 255.0).round() as u8;
        }
    }
    let mut geometry = ChunkGeometry {
        key,
        origin_m,
        morph_m: morph,
        morph_fallbacks: fallbacks,
        morph_seam: seam,
        sink_m: sink_len as f32,
        stand_in_sink_m: stand_in_sink_m(body, key.rung) as f32,
        vertices,
        normals,
        packed_normals,
        morph_normals,
        surface,
        heights,
        quarters,
        detail_uv,
        detail: None,
        triangles: ground_triangles,
        radials,
        bounds: ([0.0; 3], [0.0; 3]),
        skirt_start: 0,
        field_level: NO_FIELD,
        built_on: None,
        rough,
        coarse,
        // Its own ground's word is the whole build's (`geometry_with_thin`); the geometry step alone reads no view.
        coarse_ground: false,
        canopy_wait: Vec::new(),
        own_ground: None,
        previous_m: Vec::new(),
        sea,
        dry,
        far: false,
        thinned: !thinnable | thinned,
        floor: None,
    };
    // ★ The floor (V3a) keeps only its wet triangles' vertices.
    if (thin & ground_thinnable) | floor_only {
        geometry.drop_unused_vertices();
    }
    geometry.sea.bounds = sea_bounds(&geometry.sea, geometry.sink_m, geometry.stand_in_sink_m);
    let drop_m = skirt_drop_m(body, key.rung);
    let ceiling_m = f64::from(SKIRT_CELLS) * f64::from(vd_seed::ladder::cell_m(key.rung));
    piece_probe(body, &geometry);
    // `VD_TERRAIN_SKIRTS_ONLY=R` (a measurement's switch): skirts on the pieces of rung `R` alone — which rung's skirts stand
    // a wall.
    let only = std::env::var("VD_TERRAIN_SKIRTS_ONLY")
        .ok()
        .and_then(|v| v.trim().parse::<u8>().ok());
    if skirts_on() && only.is_none_or(|r| r == key.rung) {
        add_skirts(&mut geometry, drop_m, ceiling_m);
    } else {
        geometry.skirt_start = geometry.vertices.len() as u32;
    }
    geometry.bounds = geometry.measure_bounds();
    Some(geometry)
}

/// ★ THE SEA'S PAINT AND OPTICS AS THE SHADER STATES THEM (`ladder_fade.wesl`; ruling B75 item 4's paint table, ruling
/// B109's medium), linear, at the sRGB primaries' wavelengths: the rock's, the soil's and the snow's albedo — THE LAW
/// COLOURS (ruling B180 item 2; `docs/investigation/2026-11-03/ground_law_colours.md`: measured spectra folded under an
/// equal-energy light — the weathered rock face, the moderate soil, field snow); pure water's
/// absorption (Pope & Fry 1997) and half Morel's (1974) backscattering, per metre; Austin's share passed up through the
/// surface; Morel & Prieur's deep-water reflectance factor. The render crate's test holds them equal to the shader's.
pub const PAINT_ROCK: [f64; 3] = [0.198, 0.171, 0.142];
pub const PAINT_SOIL: [f64; 3] = [0.225, 0.138, 0.075];
pub const PAINT_SNOW: [f64; 3] = [0.949, 0.979, 0.981];
/// ★ THE SEA'S OWN WATER (ruling B332, amends B109's pure water): Case 1 ocean water at the oceans' median chlorophyll
/// ([`crate::ocean_optics::sea`]; its test holds these equal to the law): the absorption and the backscattering, per metre.
pub const WATER_ABSORB: [f64; 3] = [0.266997, 0.0604328, 0.0289423];
pub const WATER_BACKSCATTER: [f64; 3] = [0.00162501, 0.00203659, 0.00304433];
/// ★ ITS δ-EDDINGTON SCATTERING `b (1 − g²)` and ASYMMETRY `g/(1 + g)` (ruling B332; Joseph, Wiscombe & Weinman 1976): the
/// view through it and the light it scatters toward an eye under it (`render_sky.wesl`, `ladder_fade.wesl`).
pub const WATER_SCATTER_D: [f64; 3] = [0.010947, 0.0127476, 0.0164477];
pub const WATER_PHASE_G: [f64; 3] = [0.487669, 0.486319, 0.482035];
pub const WATER_UP: f64 = 0.5386;
pub const WATER_DEEP_SHARE: f64 = 0.33;
/// ★ HOW FAR THE FLOOR MAY TINT A SHEET VERTEX that draws as the deep sea, in linear albedo: 5 × 10⁻⁴, a third of an 8-bit
/// level at the sea's own brightness (the sea's ~70 of 255 in sRGB, where a level is 1.75 × 10⁻³ linear).
pub const SEA_TINT_LIMIT: f64 = 5e-4;

/// ★ THE SEA SHEET'S VERTICES WHOSE WATER DRAWS AS THE DEEP SEA'S: the floor's tint under [`SEA_TINT_LIMIT`] in every
/// channel at both ends of the hand-over — the shader's own colour, `WATER_UP · (deep + (A − deep) e^{−2(a + b_b) d / μ})`
/// with the floor's paint `A` (the rock by the hand-over's blend, the snow over the realm's line at the floor's height, the
/// soil the rest, a narrower river's share as deep water) and `μ = 1`, the sun overhead, where the floor shows most — and
/// deeper than the waves its wind raises reach (the shallow water's law, TMA, leaves a band's energy whole from `k·d = 4`;
/// the bands with energy, from half the peak's wavenumber `k_p = 0.731 g / U²` — Pierson & Moskowitz's `0.855 g/U` — up,
/// are whole from `d = 8/k_p`).
fn sheet_vertex_deep(
    sea: &SeaSheet,
    i: usize,
    g_m_s2: f64,
    law: Option<&crate::sea_floor::SeaFloorLaw>,
) -> bool {
    let depth = f64::from(sea.depth_m[i][0].min(sea.depth_m[i][1]));
    let wind = sea.wind[i];
    let speed2 = f64::from(wind[0] * wind[0] + wind[1] * wind[1] + wind[2] * wind[2]);
    if depth < 8.0 * speed2 / (0.731 * g_m_s2) {
        return false;
    }
    let s = sea.floor_surface[i].map(|w| f64::from(w) / 255.0);
    // ★ THE SEA FLOOR (rulings B333–B335): the shader's floor under the water — the rock by the slope, the rest the sediment the
    // floor's law lays at each end's own depth (the sand where no law holds, the words' nought shares).
    let sediment =
        |d: f64| law.map_or_else(crate::sea_floor::sea_sand_colour, |l| l.sediment_colour(d));
    // Both ends of the hand-over: whole (`w` one, the own words and depth) and at its far edge (`w` nought, the target's).
    [
        (s[0], f64::from(sea.depth_m[i][0])),
        (s[1], f64::from(sea.depth_m[i][1])),
    ]
    .into_iter()
    .all(|(rock, d)| {
        let floor = sediment(d);
        (0..3).all(|c| {
            let deep = WATER_DEEP_SHARE * WATER_BACKSCATTER[c] / WATER_ABSORB[c];
            let paint = PAINT_ROCK[c] * rock + floor[c] * (1.0 - rock);
            let through = (-2.0 * (WATER_ABSORB[c] + WATER_BACKSCATTER[c]) * depth).exp();
            WATER_UP * through * (paint - deep).abs() < SEA_TINT_LIMIT
        })
    })
}

/// ★ THE SEA SHEET THINNED OVER THE DEEP SEA (the speed step, part ten; ruling B127's thinning, MEASURED at the sea stand:
/// the sheet held 7.95 M of the 11.8 M vertices drawn, 15.3 M of the 21.6 M triangles, every one on the floor's lattice
/// though the floor under deep water is not drawn). The sheet stands on the sea's sphere, so it folds by the ground's own
/// rule (`crate::thin`, a sixteenth of a cell of the sphere in its place and its morph) — but only among vertices whose
/// water draws as the deep sea's ([`sheet_vertex_deep`]): every vertex of a triangle that touches shallower water stays, so
/// a folded triangle joins deep vertices alone and draws the very colour and waves. Locked as the ground is: its seams (its
/// ground vertex within two cells of the box) and both ends of every edge across a quarter line. The wind changes over
/// hundreds of kilometres and is drawn linear between the kept vertices.
fn thin_sheet(
    sea: &mut SeaSheet,
    sheet_of: &[u32],
    quanta: &[[i16; 3]],
    body: &BodyDefinition,
    (rung, law): (u8, Option<&crate::sea_floor::SeaFloorLaw>),
) {
    let n = sea.vertices.len();
    let g_m_s2 = f64::from(body.facts().gravity_mm_s2) / 1_000.0;
    let deep: Vec<bool> = (0..n)
        .map(|i| sheet_vertex_deep(sea, i, g_m_s2, law))
        .collect();
    // Each sheet vertex's ground vertex: its seam is the ground's.
    let mut seam = vec![false; n];
    let q = i32::from(vd_terrain::VERTEX_QUANTUM as i16);
    let (lo, hi) = (2 * q, (CHUNK_EDGE as i32 - 3) * q);
    for (g, &i) in sheet_of.iter().enumerate() {
        if i != u32::MAX {
            seam[i as usize] = quanta[g]
                .iter()
                .any(|&c| (i32::from(c) < lo) | (i32::from(c) > hi));
        }
    }
    let mut locked: Vec<bool> = (0..n).map(|i| seam[i] | !deep[i]).collect();
    for t in &sea.triangles {
        let shallow = t.iter().any(|&i| !deep[i as usize]);
        for k in 0..3 {
            let (a, b) = (t[k] as usize, t[(k + 1) % 3] as usize);
            let held = shallow | (sea.quarters[a] != sea.quarters[b]);
            locked[a] |= held;
            locked[b] |= held;
        }
    }
    // ★ THE WAVES' HEIGHT (slice S5): on the water's own surface the waves move each vertex by up to
    // `waves::sea_motion_m` (its wind's sea); a vertex they move by more than the fold's own tolerance stays, so no folded
    // triangle spans a wave it would draw flat: under a 7 m/s wind (1.65 m) rungs 0–4 (cells to 16 m) keep every vertex.
    let tolerance =
        f64::from(vd_seed::ladder::cell_m(rung)) * f64::from(crate::thin::THIN_TOLERANCE_CELLS);
    if crate::top::height_on() {
        for (lock, w) in locked.iter_mut().zip(&sea.wind) {
            let speed = f64::from(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
            *lock |= crate::waves::sea_motion_m(g_m_s2, speed) > tolerance;
        }
    }
    let targets: Vec<[f32; 3]> = sea
        .vertices
        .iter()
        .zip(&sea.radials)
        .zip(&sea.morph_m)
        .map(|((p, r), m)| [p[0] + r[0] * m, p[1] + r[1] * m, p[2] + r[2] * m])
        .collect();
    sea.triangles = crate::thin::thin(
        &sea.triangles,
        &sea.vertices,
        &targets,
        &locked,
        tolerance as f32,
    );
    sea.drop_unused_vertices();
}

/// ★ THE VERTICES THE THINNING NEVER MOVES (ruling B127): those within two cells of the piece's box on any axis (its seams
/// with the pieces beside, above and below, and the halo they share), those the sea sheet stands on (`sea_used`: its coasts
/// and its floor), and both ends of every edge across a quarter line. (A change of rock or river share needs no lock: a
/// piece from rung 1 up paints both from its detail map per pixel, and rung 0 is not thinned.)
fn thin_locks(
    quanta: &[[i16; 3]],
    quarters: &[u8],
    sea_used: &[bool],
    triangles: &[[u32; 3]],
) -> Vec<bool> {
    let q = i32::from(vd_terrain::VERTEX_QUANTUM as i16);
    let (lo, hi) = (2 * q, (CHUNK_EDGE as i32 - 3) * q);
    let mut locked: Vec<bool> = quanta
        .iter()
        .enumerate()
        .map(|(i, v)| {
            v.iter().any(|&c| (i32::from(c) < lo) | (i32::from(c) > hi))
                | sea_used.get(i).copied().unwrap_or(false)
        })
        .collect();
    for t in triangles {
        for k in 0..3 {
            let (a, b) = (t[k] as usize, t[(k + 1) % 3] as usize);
            let across = quarters[a] != quarters[b];
            locked[a] |= across;
            locked[b] |= across;
        }
    }
    locked
}

/// The renumbering that drops the vertices no triangle of `triangles` names: each kept vertex's new index in its order,
/// `u32::MAX` for a dropped one.
fn unused_map(vertices: usize, triangles: &[[u32; 3]]) -> Vec<u32> {
    let mut map = vec![u32::MAX; vertices];
    for t in triangles {
        for &v in t {
            map[v as usize] = 0;
        }
    }
    let mut next = 0u32;
    for m in &mut map {
        if *m == 0 {
            *m = next;
            next += 1;
        }
    }
    map
}

/// The triangles' indices renumbered by `map` ([`unused_map`]).
fn renumber(triangles: &mut [[u32; 3]], map: &[u32]) {
    for t in triangles {
        for v in t.iter_mut() {
            *v = map[*v as usize];
        }
    }
}

/// The words of `v` whose index `map` keeps (a renumbered index, `u32::MAX` dropped), in their order.
fn keep_mapped<T>(v: &mut Vec<T>, map: &[u32]) {
    let mut i = 0usize;
    v.retain(|_| {
        let kept = map[i] != u32::MAX;
        i += 1;
        kept
    });
}

/// A drawn piece's parent mesh for its finer pieces, from its box with the sealed hollows as rock ([`ParentCache::deposit`]:
/// kept only where they read it and nobody holds it). Never inlined: MEASURED, the deposit written into
/// [`geometry_from`]'s own body cost every piece a sixth of its build, run or not.
#[inline(never)]
fn deposit_parent(
    body: &BodyDefinition,
    artifact: Option<&ArtifactCache>,
    realm: RealmId,
    key: ChunkKey,
    samples: &vd_terrain::lattice::SampleBox,
    parents: &ParentCache,
) {
    parents.deposit(realm, key, || {
        let lattice = body.macro_lattice();
        let words = |read: fn(
            &ArtifactCache,
            &vd_terrain::macro_lattice::MacroLattice,
            ChunkKey,
        ) -> bool| {
            artifact
                .zip(lattice.as_ref())
                .is_some_and(|(a, l)| read(a, l, key))
        };
        ParentMesh::of_sealed(
            body,
            key,
            (
                words(ArtifactCache::is_rough),
                words(ArtifactCache::is_coarse),
            ),
            samples,
        )
    });
}

/// The 8 km node of `lattice` whose square holds the unit direction `dir` (the face, the inverse bend, the index — the
/// same lookup the bins crate's `drainage_gates::node_under` makes). A drawing decision only: it reads which node's coast
/// word a vertex takes, never the shape.
fn node_under(lattice: &vd_terrain::macro_lattice::MacroLattice, dir: [f64; 3]) -> u32 {
    let face = vd_seed::bend::face_of(dir);
    let (t, s) = vd_seed::bend::face_coords(face, dir);
    lattice.index(
        face,
        vd_seed::ladder::index_of(vd_seed::bend::unbend(t), lattice.edge),
        vd_seed::ladder::index_of(vd_seed::bend::unbend(s), lattice.edge),
    )
}

/// ★ THE WATER'S RADIUS OVER ONE GROUND VERTEX (ruling W18's rule, slice S1): the sea's level, held one placement step
/// `q` off the drawn ground on the vertex's own side wherever the level would put it nearer — at least `r + q` over a
/// vertex whose true ground stands under the sea, at most `r − q` under one that stands over it (or that holds no sea).
/// The extractor places a drawn vertex only to a 128th of a cell (64 m at rung 13), so the side is the TRUE ground's and
/// the picture follows it: a shelf 40 m deep never draws a dot of land at a far rung. ONE rule for the built sheet and
/// for its morph target, so the water rides the land through every crossfade.
#[must_use]
pub fn water_radius_m(under: bool, sea_r: f64, ground_r: f64, q: f64) -> f64 {
    if under {
        sea_r.max(ground_r + q)
    } else {
        sea_r.min(ground_r - q)
    }
}

/// ★ THE WATER OVER A DIRECTION, ONE RULE (slices S1 and W2; rulings B105 Q2, B114, B116): what the sea sheet stands each
/// vertex's water on, and what the descent reads a column's water top from (ruling B89's occlusion, 2026-10-20), so the
/// two never disagree. Built once for the pieces of one rung on one artifact; `None` where no water can be drawn — a body
/// with no sea, no macro lattice, or no coast mask yet.
///
/// **Example.** At the old lake stand a rung-3 vertex 2.7 km out reads the 16 m water map's level, the lake's own; a
/// rung-14 vertex over the same lake, past the fine level, reads the far lake list's level for its folded block.
pub struct WaterReader<'a> {
    body: &'a BodyDefinition,
    artifact: &'a ArtifactCache,
    mask: &'a [u8],
    lattice: vd_terrain::macro_lattice::MacroLattice,
    field: Option<SharedField>,
    field_lattice: Option<vd_terrain::macro_lattice::MacroLattice>,
    field_level: u32,
    sea_r: f64,
    rung: u8,
}

impl<'a> WaterReader<'a> {
    /// The reader for the pieces of `rung` on `artifact`.
    #[must_use]
    pub fn new(
        body: &'a BodyDefinition,
        artifact: &'a ArtifactCache,
        rung: u8,
    ) -> Option<WaterReader<'a>> {
        body.sea_m()?;
        let mask: &[u8] = artifact.coast()?;
        let lattice = body.macro_lattice()?;
        let field = artifact.field_at_rung(&lattice, rung);
        // ★ THE FAR LAKE (slice W2 item 8; the one-volume revision §3.6's interim far map): where the fine water map does
        // not serve, a lake node's vertex takes its lake's level from the rung's own field — the row's water word on the
        // 8 km tiles, the highest lake of the block on a pyramid level (the words the client already holds) — and is wet
        // where its ground stands under it, as the sea is. MEASURED before (2026-10-18): from rung 13 up no lake was drawn
        // at all, so a lake vanished beyond about 7 500 km.
        let field_lattice = field.as_deref().and_then(|f| match f.level() {
            0 => Some(lattice),
            k => lattice.coarser(k),
        });
        let field_level = field.as_deref().map_or(0, |f| f.level());
        Some(WaterReader {
            body,
            artifact,
            mask,
            lattice,
            field,
            field_lattice,
            field_level,
            sea_r: body.sea_radius_m(),
            rung,
        })
    }

    /// ★ THE WATER'S RADIUS OVER A DIRECTION, in metres from the body's centre; `None` where no water stands. The fine
    /// water map's level at its place where the fine level serves the rung and its tile is held (the sea at its level, a
    /// lake at its own, a carved river at its bank — the connection already searched by the shard); else the 8 km rule —
    /// the sea where the direction's node's coast word lets it stand, a lake by the far lake list or the field's words.
    #[must_use]
    pub fn level_r(&self, dir: [f64; 3]) -> Option<f64> {
        let fine = self
            .field
            .as_deref()
            .map(|f| vd_terrain::height::fine_water_at(self.body, f, dir, self.rung));
        self.level_r_from(dir, fine)
    }

    /// [`WaterReader::level_r`] on the fine water map's answer at `dir` already read from this reader's field (`None`
    /// where the reader holds no field).
    fn level_r_from(
        &self,
        dir: [f64; 3],
        fine: Option<vd_terrain::fine::read::FineWater>,
    ) -> Option<f64> {
        use vd_terrain::artifact::Side;
        if let Some(vd_terrain::fine::read::FineWater::Held { level, .. }) = fine {
            return (level != vd_terrain::fine::stitch::MISSING)
                .then(|| self.sea_r + f64::from(level) / 4.0);
        }
        // ★ R2: a narrower river the column resolves, at its own level (steps over the sea).
        if let Some(vd_terrain::fine::read::FineWater::River { level_steps }) = fine {
            return Some(self.sea_r + level_steps as f64 / vd_seed::ladder::STEPS_PER_M as f64);
        }
        let node = node_under(&self.lattice, dir);
        // ★ THE FAR GROUND'S WATER (ruling B398: the far rungs the fold of the solved ground, the sea's far coast and the lakes'
        // one rule): on the rows, a solved node's own majority class — under water where at least half of its 128 m ground is,
        // at the level its wet cells hold, dry otherwise; on a coarser level, the folded block's water word. The 8 km mask
        // answers only where the record carries nothing (the deep sea).
        if self.artifact.far_ground() {
            if self.field_level == 0
                && let Some(r) = self.artifact.far_node(node)
            {
                return (2 * u32::from(r.share) >= 255 && r.level_m != vd_terrain::artifact::DRY_M)
                    .then(|| self.metres_r(r.level_m));
            }
            if self.far_block(dir) {
                return self.lake_r(dir);
            }
        }
        match vd_terrain::artifact::coast_side(self.mask, node) {
            Some(Side::Sea) => Some(self.sea_r),
            Some(_) if self.far_block(dir) => self.lake_r(dir),
            // ★ A PIECE ON THE 8 km ROWS TAKES ITS LAKES FROM THE 128 m DATA (ruling B116; the owner's flight, 2026-10-19:
            // *"They should be 100% seamless"*): the far lake list's level where it holds the node.
            Some(side) if self.field_level == 0 && self.artifact.far_applied() => {
                // The majority class, as a coarse copy and the fold read it: a node at least half wet.
                match self.artifact.far_node(node) {
                    Some(r)
                        if r.level_m != vd_terrain::artifact::DRY_M
                            && 2 * u32::from(r.share) >= 255 =>
                    {
                        Some(self.metres_r(r.level_m))
                    }
                    Some(_) => None,
                    None => (side == Side::Land && self.coastal(node)).then_some(self.sea_r),
                }
            }
            Some(Side::Land) => self.coastal(node).then_some(self.sea_r),
            // ★ A WAITING PIECE DRAWS NO LAKE BEFORE THE LIST (the same flight): on a rung the fine level serves, a vertex
            // the fine water map does not hold yet stands on the 8 km ground, whose lake word can stand hundreds of metres
            // over the lake's 128 m level (ruling B115) — MEASURED: the owner's flight saw such pieces flood their whole
            // squares (the shard 110 tiles behind).
            Some(Side::Lake) if self.rung <= vd_terrain::fine::level::FineLevel::L1.top_rung() => {
                None
            }
            Some(Side::Lake) => self.lake_r(dir),
            _ => None,
        }
    }

    /// A water word in metres over the datum, as a radius.
    fn metres_r(&self, level_m: i16) -> f64 {
        self.sea_r + f64::from(i32::from(level_m) - i32::from(self.artifact.head.sea_m))
    }

    /// ★ THE FAR LAKES FOLDED IN (ruling B116 part 2): where the rung's level holds a block the far lake list folded, that
    /// block's water is the list's — the lake's 128 m level where most of the block's ground is wet — whatever side the
    /// fine node under a vertex states (a block's water reaches past its lake's 8 km nodes); the sea's own nodes keep the
    /// sea.
    fn far_block(&self, dir: [f64; 3]) -> bool {
        self.field_level >= 1
            && self.field_lattice.is_some_and(|fl| {
                self.artifact
                    .far_block(self.field_level, node_under(&fl, dir))
            })
    }

    /// The lake's level the rung's own field states over the direction's node.
    fn lake_r(&self, dir: [f64; 3]) -> Option<f64> {
        let (f, fl) = (self.field.as_deref()?, self.field_lattice?);
        let (water_m, _) = f.water_facies(node_under(&fl, dir))?;
        (water_m != vd_terrain::artifact::DRY_M).then(|| self.metres_r(water_m))
    }

    /// ★ A LAND NODE HOLDS THE SEA ONLY ON THE COAST (2026-10-19, the 3 200 / 4 500 km pair over the basin): a land node
    /// lets the sea stand where its drawn ground dips under the sea's level, so the coast follows the ground inside the
    /// node — but only a node that touches a sea node is a coast; inland, the 8 km rule cannot know whether a hollow joins
    /// the ocean (the fine water map can, and holds no sea there). MEASURED before: beside the lakes under the sea's level
    /// (−200 to −1 800 m), whose folded blocks stand at their true deep floor, the smooth rung-13 ground of the land nodes
    /// around them dipped under 0 m and drew the sea there — hundreds of dots and strips over land rung 12 draws dry.
    fn coastal(&self, node: u32) -> bool {
        self.lattice.neighbours(node).into_iter().any(|m| {
            m != vd_terrain::macro_lattice::NO_NODE
                && vd_terrain::artifact::coast_side(self.mask, m)
                    == Some(vd_terrain::artifact::Side::Sea)
        })
    }
}

/// ★ THE WATER'S SHEET AND THE GROUND THAT STILL SHOWS (rulings B105 Q10, B106, B114; slices S1 and W2; ruling W18's
/// lattice). For each ground vertex its WATER: where the fine level serves the rung and its tile is held, the tile's water
/// map at its place (the sea at its level, a lake at its own, a carved river at its bank — the connection searched by the
/// shard, so a hollow no path joins holds none); elsewhere the 8 km node's coast word (the shipped mask) says whether the
/// sea may stand over it — the SEA's and LAND's nodes may, so the coast follows the fine ground and never a node square; a
/// dry POCKET under the sea's level (ruling B7) and a LAKE's node hold no sea there — and its TRUE ground (the chunk's own
/// field at its direction) says whether it stands under that water's level. A dry vertex beside the water takes the
/// highest level of the wet triangles it belongs to. A ground triangle gets a water
/// triangle where one of its vertices holds the sea and one of them can stand within a step of the sea at either end of
/// its morph; a ground triangle whose three vertices stand under the sea by more than the step at both ends of their
/// morph goes to the END of the ground's list, counted in [`SeaSheet::floor_cut`]: the renderer leaves it out where it
/// draws the sheet (no ray reaches it under an opaque sea; S2's clarity replaces the step with the water's own depth),
/// and the lane keeps it (the chunk still holds its ground, so a chunk over the deep sea is never an empty one). Returns
/// the sheet, the ground's triangles (the deep floor last), and whether the chunk was built before its realm's coast
/// mask landed (no sea then; built again when it lands).
///
/// **Example.** A beach chunk at rung 4 on the coast stand: the sand 2 m over the sea holds no water; the bay's floor
/// 6 m under it gets the sea at its level; a hollow behind the dune 1 m under the sea's level, on a LAND node, fills as a
/// lagoon (the connection search of slice W2 decides it later); a salt pan inside a POCKET node 30 m under the sea stays
/// dry.
#[must_use]
pub fn sea_sheet(
    body: &BodyDefinition,
    artifact: Option<&ArtifactCache>,
    key: ChunkKey,
    triangles: &[[u32; 3]],
    ground: (&[vd_core::glam::DVec3], &[f64], &[f32]),
    paint: (&[[u8; 4]], &[f32], &[u8]),
    origin_m: [f64; 3],
) -> (SeaSheet, Vec<[u32; 3]>, bool) {
    let (sheet, ground, dry, _) = sea_sheet_with(
        body,
        artifact,
        key,
        triangles,
        ground,
        paint,
        (origin_m, None),
        None,
        None,
    );
    (sheet, ground, dry)
}

/// [`sea_sheet`] with each vertex's fine water at the piece's own rung already read (`own_water`, one answer a vertex
/// from the field the sheet's reader reads; `None` to read it here).
#[allow(
    clippy::too_many_arguments,
    reason = "the sheet's own inputs and the water the piece already read for them"
)]
fn sea_sheet_with(
    body: &BodyDefinition,
    artifact: Option<&ArtifactCache>,
    key: ChunkKey,
    triangles: &[[u32; 3]],
    (dirs, ground_r, morph): (&[vd_core::glam::DVec3], &[f64], &[f32]),
    (surface, heights, quarters): (&[[u8; 4]], &[f32], &[u8]),
    (origin_m, season): ([f64; 3], Option<i64>),
    own_water: Option<&[vd_terrain::fine::read::FineWater]>,
    river_ctx: Option<&RiverCtx<'_>>,
) -> (SeaSheet, Vec<[u32; 3]>, bool, Vec<u32>) {
    let none = |dry: bool| (SeaSheet::default(), triangles.to_vec(), dry, Vec::new());
    if body.sea_m().is_none() {
        return none(false);
    }
    let Some(artifact) = artifact else {
        return none(false);
    };
    if artifact.coast().is_none() {
        // A mask still on its way: no sea yet, and built again when it lands.
        return none(artifact.head.coast_parts > 0);
    }
    if !artifact.wind_held() || waits_for_season(artifact, season) {
        // ★ A WIND (ruling B109) OR ITS SEASON (ruling B157) STILL ON ITS WAY: no sea yet, and built again when it lands.
        return none(true);
    }
    let wind = sea_wind_reader(artifact.wind().map(AsRef::as_ref), season);
    // The reader stands now (a sea, a mask): only a body with no macro lattice has none.
    let Some(reader) = WaterReader::new(body, artifact, key.rung) else {
        return none(false);
    };
    let q =
        f64::from(vd_seed::ladder::cell_m(key.rung)) / vd_terrain::chunk::GAP_STEPS_PER_CELL as f64;
    // ★ EACH VERTEX'S WATER ([`WaterReader::level_r`]), then whether its TRUE ground stands under that level: a drawn
    // vertex farther than two steps from the level is on the side it is drawn on; nearer, the field decides.
    let level_r: Vec<Option<f64>> = dirs
        .iter()
        .enumerate()
        .map(|(g, d)| match own_water {
            Some(w) => reader.level_r_from([d.x, d.y, d.z], Some(w[g])),
            None => reader.level_r([d.x, d.y, d.z]),
        })
        .collect();
    let under: Vec<bool> = dirs
        .iter()
        .zip(ground_r)
        .zip(&level_r)
        .map(|((d, &r), level)| {
            let Some(lr) = *level else {
                return false;
            };
            if (r - lr).abs() > 2.0 * q {
                return r < lr;
            }
            coarser_field_m(body, Some(artifact), [d.x, d.y, d.z], key.rung).unwrap_or(r) < lr
        })
        .collect();
    // A wet triangle's level: the highest of its wet vertices'; a vertex with no water of its own beside the water takes
    // the highest level of the wet triangles it belongs to, so the sheet closes on the shore at one level.
    let tri_level = |t: &[u32; 3]| -> Option<f64> {
        t.iter()
            .filter(|&&i| under[i as usize])
            .filter_map(|&i| level_r[i as usize])
            .reduce(f64::max)
    };
    let mut sheet_level: Vec<Option<f64>> = (0..dirs.len())
        .map(|g| level_r[g].filter(|_| under[g]))
        .collect();
    for t in triangles {
        if let Some(l) = tri_level(t) {
            for &i in t {
                let g = i as usize;
                if !under[g] {
                    sheet_level[g] = Some(sheet_level[g].map_or(l, |o| o.max(l)));
                }
            }
        }
    }
    let mut sheet = SeaSheet::default();
    let mut rivers: RiverFacts = BTreeMap::new();
    let bank: BankField<'_> = std::cell::RefCell::new(None);
    let mut index: Vec<u32> = vec![u32::MAX; dirs.len()];
    for t in triangles {
        let Some(level) = tri_level(t) else {
            continue;
        };
        let reach = t.iter().any(|&i| {
            let (r, m) = (ground_r[i as usize], f64::from(morph[i as usize]));
            r.min(r + m) <= level + q
        });
        if !reach {
            continue;
        }
        let mut ids = [0u32; 3];
        for (k, &i) in t.iter().enumerate() {
            let g = i as usize;
            if index[g] == u32::MAX {
                index[g] = sheet.vertices.len() as u32;
                let (d, r) = (dirs[g], ground_r[g]);
                let lr = sheet_level[g].unwrap_or(level);
                let own = water_radius_m(under[g], lr, r, q);
                let target = water_radius_m(under[g], lr, r + f64::from(morph[g]), q);
                sheet.vertices.push([
                    (d.x * own - origin_m[0]) as f32,
                    (d.y * own - origin_m[1]) as f32,
                    (d.z * own - origin_m[2]) as f32,
                ]);
                sheet.radials.push([d.x as f32, d.y as f32, d.z as f32]);
                sheet.morph_m.push((target - own) as f32);
                let depth = |water: f64, ground: f64| (water - ground).max(0.0) as f32;
                sheet
                    .depth_m
                    .push([depth(own, r), depth(target, r + f64::from(morph[g]))]);
                sheet.floor_surface.push(surface[g]);
                sheet.floor_height_m.push(heights[g]);
                sheet.quarters.push(quarters.get(g).copied().unwrap_or(0));
                let (speed, vector) = wind(d);
                // ★ R3 (B346) and B348: a narrower river's own water carries its current's word and the wind it feels.
                let river = matches!(
                    own_water.and_then(|w| w.get(g)),
                    Some(vd_terrain::fine::read::FineWater::River { .. })
                )
                .then(|| {
                    river_surface(
                        artifact,
                        body,
                        key.rung,
                        d,
                        (speed, vector),
                        &mut rivers,
                        river_ctx,
                        &bank,
                    )
                })
                .flatten();
                let wind_here = river.map_or(vector.as_vec3().to_array(), |r| r.1);
                sheet.slope_var.push(cox_munk_slope_var(f64::from(
                    vd_core::glam::Vec3::from_array(wind_here).length(),
                )));
                sheet.wind.push(wind_here);
                sheet.river.push(river.map_or([0.0; 4], |r| r.0));
                sheet.share.push(u8::MAX);
            }
            ids[k] = index[g];
        }
        sheet.triangles.push(ids);
    }
    // The sea floor no ray reaches: three vertices under the sea by more than the step at both ends of their morph. Those
    // triangles go to the end of the list, counted, and the renderer leaves them out where it draws the sheet.
    let deep = |t: &[u32; 3]| {
        t.iter().all(|&i| {
            let g = i as usize;
            let (r, m) = (ground_r[g], f64::from(morph[g]));
            under[g] & level_r[g].is_some_and(|lr| r.max(r + m) < lr - q)
        })
    };
    let (cut, mut ground): (Vec<[u32; 3]>, Vec<[u32; 3]>) = triangles.iter().partition(|t| deep(t));
    sheet.floor_cut = cut.len() as u32;
    ground.extend(cut);
    // Each ground vertex's sheet vertex (`u32::MAX` for none): the ground vertices the sheet stands on, its coasts and the
    // floor under it, the thinning leaves (B127).
    (sheet, ground, false, index)
}

/// A sheet's rivers' facts by their tile and link: each link's flow direction (the planet's frame) and its stationary waves'
/// wavenumber (rad/m, nought for none) — read once a sheet.
pub(crate) type RiverFacts =
    BTreeMap<(vd_terrain::fine::l1::TileKey, u32), Option<(DVec3, f64, f64)>>;

/// ★ WHAT A SHEET NEEDS FOR ITS RIVERS' SHELTER (B348): the realm, its substance words and its lattice (the canopy's field).
#[derive(Clone, Copy)]
pub struct RiverCtx<'a> {
    pub realm: RealmId,
    pub words: vd_terrain::substance::SubstanceWords,
    pub lattice: &'a vd_terrain::macro_lattice::MacroLattice,
}

/// The canopy's field a sheet reads its rivers' banks from, built once a sheet at its first river point.
pub(crate) type BankField<'a> = std::cell::RefCell<Option<Option<crate::ecotone::Field<'a>>>>;

/// ★ THE WIND-WAVE ONSET AT A METRE over a body of gravity `g` (m/s; `crate::shelter::onset_wind`), solved once a gravity.
fn onset_at_water(g: f64) -> f64 {
    static ONSETS: std::sync::OnceLock<Mutex<BTreeMap<u64, f64>>> = std::sync::OnceLock::new();
    let map = ONSETS.get_or_init(|| Mutex::new(BTreeMap::new()));
    let mut held = map
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *held
        .entry(g.to_bits())
        .or_insert_with(|| crate::shelter::onset_wind(g, crate::shelter::WATER_WIND_Z_M))
}

/// ★ THE BANK'S CANOPY AT A POINT (B348): the canopy share there (`ecotone::Field::canopy_at`) and its stands' canopy height and crown
/// (`water_stand`, weighed by the point's nodes) — the canopy's height and its nearest crown upwind (`shelter::crown_upwind_m`);
/// `None` where no tree stands.
fn bank_canopy(
    field: &mut crate::ecotone::Field<'_>,
    lattice: &vd_terrain::macro_lattice::MacroLattice,
    body: &BodyDefinition,
    d: DVec3,
) -> Option<(f64, f64)> {
    let dir = [d.x, d.y, d.z];
    let face = vd_seed::bend::face_of(dir);
    let (t, s) = vd_seed::bend::face_coords(face, dir);
    let n0 = f64::from(body.ladder().cells_per_edge(0));
    let at = |c: f64| (vd_seed::bend::unbend(c) + 1.0) / 2.0 * n0;
    let (cu, cv) = (at(t), at(s));
    let nodes =
        vd_terrain::forest::nodes_around(lattice, face, 0, (cu.floor() as i32, cv.floor() as i32))
            .map(|(n, w)| (w.to_f64(), n));
    let cover = field.canopy_at(face, (cu, cv), &nodes)?;
    let (mut top, mut crown, mut weight) = (0.0, 0.0, 0.0);
    for &(w, n) in &nodes {
        if let Some(st) = field.water_stand(n) {
            top += w * st.top_m.to_f64();
            crown += w * st.crown_m.to_f64();
            weight += w;
        }
    }
    if weight <= 0.0 || top <= 0.0 {
        return None;
    }
    let upwind = crate::shelter::crown_upwind_m(cover, crown / weight)?;
    Some((top / weight, upwind))
}

/// ★ A RIVER POINT'S WORD AND ITS SURFACE WIND (R3 and B348): [`river_word`], and the wind its water feels — the climate's
/// `regional` wind (speed, vector) by `crate::shelter::river_surface_wind` over the bank's canopy (nought in a calm lee or under the
/// onset), as the open-water wind the sea's rule reads (its vector along the climate's); `None` where the point holds no river.
#[allow(
    clippy::too_many_arguments,
    reason = "the sheet's own inputs and its rivers' books, in their order"
)]
pub(crate) fn river_surface<'a>(
    artifact: &'a ArtifactCache,
    body: &BodyDefinition,
    rung: u8,
    d: DVec3,
    regional: (f64, DVec3),
    facts: &mut RiverFacts,
    ctx: Option<&RiverCtx<'a>>,
    bank: &BankField<'a>,
) -> Option<([f32; 4], [f32; 3])> {
    let (word, width) = river_word(artifact, body, rung, d, facts)?;
    let canopy = ctx.and_then(|c| {
        let mut slot = bank.borrow_mut();
        let field = slot
            .get_or_insert_with(|| {
                crate::ecotone::Field::new(body, artifact, c.realm, c.lattice, c.words).map(
                    |mut f| {
                        // ★ (Ruling B379: the banks read the canopy planes ahead, as the piece's own words do — the piece waits for
                        // the planes of its footprint there, `crate::substance::MaterialMap::canopy_wait`.)
                        f.read_planes_ahead();
                        f
                    },
                )
            })
            .as_mut()?;
        bank_canopy(field, c.lattice, body, d)
    });
    let g = f64::from(body.facts().gravity_mm_s2) / 1_000.0;
    let u1 = crate::shelter::river_surface_wind(regional.0, width, canopy, onset_at_water(g));
    let wind = regional.1.normalize_or_zero() * crate::shelter::open_water_u10(u1, g);
    Some((word, wind.as_vec3().to_array()))
}

/// ★ A RIVER'S SURFACE WORD AT A WATER POINT (R3, ruling B346): the narrower river whose water holds the point's column
/// (`FineBook::river_link` on the finest book, at the chunk's `rung`), its link's flow direction (its two points' places by the
/// body's points rule) along the point's east and north, and its stationary waves' wavenumber by Dolcetti et al. 2022's eq. 8
/// (`vd_terrain::fine::hydraulics::stationary_wavenumber`) on its own facts — the mean flow's speed and stage (the section's mean
/// depth two thirds of the thalweg's), the surface's speed by the log law over the reach's slope (its thalweg's drop to its
/// receiver's) and the bed's D84, the body's gravity, water's surface tension; and one. `None` where the column holds no river.
fn river_word(
    artifact: &ArtifactCache,
    body: &BodyDefinition,
    rung: u8,
    d: DVec3,
    facts: &mut RiverFacts,
) -> Option<([f32; 4], f64)> {
    use vd_terrain::fine::hydraulics as h;
    let book = artifact.finer()?;
    let (face, i, j) = vd_terrain::height::rung0_cell_of(body, [d.x, d.y, d.z]);
    let (key, link, _) = book.river_link(face, rung, 0, i, j)?;
    let fact = *facts.entry((key, link)).or_insert_with(|| {
        let level = book.points_level()?;
        let links = book.rivers(key)?;
        let l = links.get(link as usize)?;
        let one = (1u64 << vd_recipe::bend::DIR_BITS) as f64;
        let place = |p: vd_terrain::fine::river_list::ListPoint| {
            let c = level.candidate(
                vd_terrain::fine::points::CellId {
                    face: p.face,
                    i: p.i,
                    j: p.j,
                },
                p.k,
            );
            DVec3::from_array(c.dir.map(|x| x.raw() as f64 / one)).normalize_or_zero()
        };
        let (a, b) = (place(l.from), place(l.to));
        let length_m = (b - a).length() * body.radius_m();
        let flow = (b - a).normalize_or_zero();
        let unit = vd_terrain::fine::river_list::LENGTH_UNIT_M;
        let slope = links
            .iter()
            .find(|n| n.from == l.to)
            .filter(|_| length_m > 0.0)
            .map_or(0.0, |n| {
                (f64::from(l.thalweg_cm - n.thalweg_cm) * unit / length_m).max(0.0)
            });
        let g_m_s2 = f64::from(body.facts().gravity_mm_s2) / 1_000.0;
        let (u, depth) = (l.speed_m_s(), 2.0 / 3.0 * l.stage_m());
        let u0 = h::surface_speed_m_s(u, depth, slope, h::D84_OVER_D50 * l.d50_m(), g_m_s2);
        let shear = if u0 > 0.0 { 2.0 * (1.0 - u / u0) } else { 0.0 };
        let k0 = h::stationary_wavenumber(depth, u0, shear, g_m_s2, h::WATER_SURFACE_TENSION_N_M)
            .unwrap_or(0.0);
        Some((flow, k0, l.width_m()))
    });
    let (flow, k0, width) = fact?;
    let up = d.normalize_or_zero();
    let east = DVec3::Z.cross(up).normalize_or_zero();
    let north = up.cross(east);
    let along = vd_core::glam::DVec2::new(flow.dot(east), flow.dot(north)).normalize_or_zero();
    Some(([along.x as f32, along.y as f32, k0 as f32, 1.0], width))
}

/// ★ COX & MUNK (1954): THE SEA SURFACE'S SLOPE VARIANCE under a wind of `speed_mps` (their clean-surface fit,
/// `σ² = 0.003 + 0.00512·U`, U at 12.5 m), the one law the sun's glint reads (ruling B109).
#[must_use]
pub fn cox_munk_slope_var(speed_mps: f64) -> f32 {
    (0.003 + 0.00512 * speed_mps.max(0.0)) as f32
}

/// ★ THE WIND AT ONE DIRECTION (slice S3: the waves' spread reads it under the eye): [`sea_wind_reader`] once.
#[must_use]
pub fn sea_wind_at(
    wind: Option<&vd_terrain::sea_wind::SeaWind>,
    season: Option<i64>,
    d: vd_core::glam::DVec3,
) -> (f64, vd_core::glam::DVec3) {
    sea_wind_reader(wind, season)(d)
}

/// ★ WHETHER A WATER PIECE WAITS FOR ITS SEASON (ruling B157): its realm's record holds the seasons' winds and the lane has
/// read no season yet — a piece built on the year's wind beside pieces on the season's would draw two seas at one seam.
#[must_use]
pub fn waits_for_season(artifact: &ArtifactCache, season: Option<i64>) -> bool {
    season.is_none() && artifact.wind().is_some_and(|w| holds_season_winds(w))
}

/// Whether a record carries each season's wind (its version 4, ruling B156).
fn holds_season_winds(w: &vd_terrain::sea_wind::SeaWind) -> bool {
    w.seasons > 0 && w.season_east_cms.len() == w.seasons as usize * w.east_cms.len()
}

/// ★ THE WIND AT A DIRECTION: its speed, m/s, and its vector in the planet's frame along the sea's plane — the bilinear
/// reading of the year's wind over the climate cells around it (`vd_terrain::seasons::grid::ClimateGrid::reading`, the
/// longitude wrapped, no cell edge drawn), the vector's direction from the mean wind east and north and its length the
/// mean speed (a monsoon that turns keeps its speed). ★ AT A SEASON (ruling B157): with `season` a step on a record that
/// holds each season's wind, each cell's wind is the season's (between the two seasons round the step,
/// `crate::season::season_cell_wind`) and its speed that wind's own (the chain's season speed is its mean wind's). Nought,
/// and no direction, with no wind.
pub fn sea_wind_reader(
    wind: Option<&vd_terrain::sea_wind::SeaWind>,
    season: Option<i64>,
) -> impl Fn(vd_core::glam::DVec3) -> (f64, vd_core::glam::DVec3) + '_ {
    use vd_core::glam::DVec3;
    use vd_terrain::gf::Gf;
    // The reading reads latitude and longitude alone, so the grid's radius is any one.
    let grid = wind.map(|w| vd_terrain::seasons::grid::ClimateGrid::new(Gf::ONE, w.rows as usize));
    move |d: DVec3| -> (f64, DVec3) {
        let (Some(w), Some(grid)) = (wind, grid.as_ref()) else {
            return (0.0, DVec3::ZERO);
        };
        let word = |column: &[i16], cell: usize| f64::from(column.get(cell).copied().unwrap_or(0));
        let (mut speed, mut east, mut north) = (0.0, 0.0, 0.0);
        for (cell, weight) in
            grid.reading([Gf::from_f64(d.x), Gf::from_f64(d.y), Gf::from_f64(d.z)])
        {
            let weight = weight.to_f64() / 100.0;
            match season.and_then(|step| crate::season::season_cell_wind(w, cell, step)) {
                Some((e, n)) => {
                    speed += weight * 100.0 * e.hypot(n);
                    east += weight * 100.0 * e;
                    north += weight * 100.0 * n;
                }
                None => {
                    speed += weight * f64::from(w.speed_cms.get(cell).copied().unwrap_or(0));
                    east += weight * word(&w.east_cms, cell);
                    north += weight * word(&w.north_cms, cell);
                }
            }
        }
        // The sea's plane at the point: east round the spin axis, north toward it.
        let east_axis = DVec3::Z.cross(d).normalize_or_zero();
        let north_axis = d.cross(east_axis);
        let vector = (east_axis * east + north_axis * north).normalize_or_zero() * speed;
        (speed, vector)
    }
}

impl SeaSheet {
    /// Drop the vertices no triangle names any longer (after [`thin_sheet`]), every word of each kept one with it.
    fn drop_unused_vertices(&mut self) {
        let map = unused_map(self.vertices.len(), &self.triangles);
        keep_mapped(&mut self.vertices, &map);
        keep_mapped(&mut self.radials, &map);
        keep_mapped(&mut self.morph_m, &map);
        keep_mapped(&mut self.depth_m, &map);
        keep_mapped(&mut self.floor_surface, &map);
        keep_mapped(&mut self.floor_height_m, &map);
        keep_mapped(&mut self.slope_var, &map);
        keep_mapped(&mut self.wind, &map);
        keep_mapped(&mut self.river, &map);
        keep_mapped(&mut self.quarters, &map);
        keep_mapped(&mut self.share, &map);
        keep_mapped(&mut self.ground_of, &map);
        renumber(&mut self.triangles, &map);
    }
}

/// The box of a sea sheet: every point, its morph target, and its places sunk by the rung's sink and the stand-in's
/// (the ground's own rule, [`ChunkGeometry::measure_bounds`]); zero for an empty sheet.
#[must_use]
pub fn sea_bounds(sea: &SeaSheet, sink_m: f32, stand_in_sink_m: f32) -> ([f32; 3], [f32; 3]) {
    if sea.vertices.is_empty() {
        return ([0.0; 3], [0.0; 3]);
    }
    let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for ((v, r), m) in sea.vertices.iter().zip(&sea.radials).zip(&sea.morph_m) {
        for along in [0.0, *m, -sink_m, -stand_in_sink_m] {
            for k in 0..3 {
                let p = v[k] + r[k] * along;
                lo[k] = lo[k].min(p);
                hi[k] = hi[k].max(p);
            }
        }
    }
    (lo, hi)
}

/// The least a skirt hangs under a chunk's edge, in cells of its rung ([`skirt_drop_m`]).
pub const SKIRT_CELLS: u32 = 2;

/// ★ HOW DEEP A SKIRT HANGS (2026-09-24; the owner, flying very low at 29 km/s over the belt's
/// highland: *"I see cracks from time to time, only when I fly veeeery low"* — a long straight dark
/// line with light bits in it): as deep as the COARSER rung sinks under this one, plus one of this
/// rung's cells, and never less than [`SKIRT_CELLS`] of them; the top rung, which has no coarser rung,
/// hangs the least. Where a finer chunk is still building, the coarser rung shows in its place SUNK
/// under the finer ground by its sink (coarse before fine, SL8), so at the edge of a DRAWN finer chunk
/// the ground steps down to that sunk stand-in, and the skirt is what closes the step. MEASURED before
/// (`bins/examples/skirt_gap`, the 494 m eye over the highland): at two cells the skirt bottoms stood
/// OVER the sunk coarser ground by up to 1.50 m at rung 0, 3.37 m at rung 1, 7.98 m at rung 2 and
/// 25.36 m at rung 3 — the sink less the skirt, a crack a grazing eye sees into — while 400 to 2 450
/// wanted chunks stood urgent in the owner's flight. Branchless (HR5).
#[must_use]
pub fn skirt_drop_m(body: &BodyDefinition, rung: u8) -> f64 {
    let rungs = body.ladder().rungs;
    let cell = f64::from(vd_seed::ladder::cell_m(rung));
    let coarser = rung.saturating_add(1).min(rungs.saturating_sub(1));
    let has_coarser = f64::from(u8::from(rung.saturating_add(1) < rungs));
    (f64::from(SKIRT_CELLS) * cell).max((sink_m(body, coarser) + cell) * has_coarser)
}

/// ★ THE PIECES' WATER READOUT (`VD_TERRAIN_PIECE_PROBE=X,Y,Z,R`, a measurement's switch; the lake's walls, DEFERRED's
/// player-view defects (c)): every piece built whose centre stands within `R` metres (along the surface) of the direction
/// `X,Y,Z` logs its key, its ground's heights over the sea (least, mean, most), its water points and their levels over the
/// sea — which rung draws water where, read from the client's own build.
fn piece_probe(body: &BodyDefinition, g: &ChunkGeometry) {
    static PROBE: std::sync::OnceLock<Option<(DVec3, f64)>> = std::sync::OnceLock::new();
    let probe = PROBE.get_or_init(|| {
        let v: Vec<f64> = std::env::var("VD_TERRAIN_PIECE_PROBE")
            .ok()?
            .split(',')
            .filter_map(|x| x.trim().parse().ok())
            .collect();
        (v.len() == 4).then(|| (DVec3::new(v[0], v[1], v[2]).normalize(), v[3]))
    });
    let Some((dir, reach)) = *probe else {
        return;
    };
    let o = DVec3::from_array(g.origin_m);
    if o.length() <= 0.0 || dir.angle_between(o.normalize()) * body.radius_m() > reach {
        return;
    }
    let sea_r = body.sea_radius_m();
    let over = |v: &[f32; 3]| {
        (o + DVec3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2]))).length() - sea_r
    };
    let ground: Vec<f64> = g.vertices.iter().map(over).collect();
    let water: Vec<f64> = g.sea.vertices.iter().map(over).collect();
    let stats = |v: &[f64]| {
        if v.is_empty() {
            (0.0, 0.0, 0.0)
        } else {
            let lo = v.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            (lo, v.iter().sum::<f64>() / v.len() as f64, hi)
        }
    };
    // `VD_TERRAIN_PIECE_DUMP=FILE` beside it: every vertex of a probed piece of rungs 4–7 as `rung x y z dx dy dz height`
    // (the piece's key, the vertex's direction, its height over the sea), appended — to match two rungs' vertices offline.
    let (lo, hi) = std::env::var("VD_TERRAIN_PIECE_DUMP_RUNGS")
        .ok()
        .and_then(|v| {
            let (a, b) = v.split_once(',')?;
            Some((a.trim().parse::<u8>().ok()?, b.trim().parse::<u8>().ok()?))
        })
        .unwrap_or((4, 7));
    if (lo..=hi).contains(&g.key.rung)
        && let Ok(path) = std::env::var("VD_TERRAIN_PIECE_DUMP")
    {
        use std::io::Write as _;
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
        {
            let mut out = String::new();
            for (k, (v, h)) in g.vertices.iter().zip(&ground).enumerate() {
                let d =
                    (o + DVec3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2]))).normalize();
                // The vertex's morph metre: its target stands that far along its radial (the coarser rung's surface).
                let m = g.morph_m.get(k).copied().unwrap_or(0.0);
                out.push_str(&format!(
                    "{} {} {} {} {:.9} {:.9} {:.9} {:.2} {:.2}\n",
                    g.key.rung, g.key.x, g.key.y, g.key.z, d.x, d.y, d.z, h, m
                ));
            }
            let _ = f.write_all(out.as_bytes());
        }
    }
    let (gl, gm, gh) = stats(&ground);
    let (wl, wm, wh) = stats(&water);
    eprintln!(
        "PIECE_PROBE key={:?} rung={} dist_m={:.0} ground={:.1}/{:.1}/{:.1} water_points={} water={:.1}/{:.1}/{:.1} sea_tris={} coarse={} rough={}",
        g.key,
        g.key.rung,
        dir.angle_between(o.normalize()) * body.radius_m(),
        gl,
        gm,
        gh,
        water.len(),
        wl,
        wm,
        wh,
        g.sea.triangles.len(),
        g.coarse,
        g.rough
    );
}

/// ★ THE SHORE'S MORPH's bench switch (`VD_TERRAIN_MORPH_LAKE=1`).
fn morph_lake_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VD_TERRAIN_MORPH_LAKE").is_ok_and(|v| v.trim() == "1"))
}

/// ★ THE MORPH'S MEASUREMENT TINT's switch (`VD_TERRAIN_MORPH_TINT=1`).
fn morph_tint_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VD_TERRAIN_MORPH_TINT").is_ok_and(|v| v.trim() == "1"))
}

/// ★ THE SKIRTS' MEASUREMENT SWITCH (`VD_TERRAIN_SKIRTS=0`: no piece hangs a skirt; `=down`: every skirt hangs down, none
/// up under a roof; the lake's striped wall, DEFERRED's player-view defects (c), drawn each way tells a skirt standing up
/// from one covering a step between two pieces). A run's switch, never a gate's path.
fn skirts_switch() -> &'static str {
    static WAY: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    WAY.get_or_init(|| {
        std::env::var("VD_TERRAIN_SKIRTS").map_or_else(|_| String::new(), |v| v.trim().to_owned())
    })
}

fn skirts_on() -> bool {
    skirts_switch() != "0"
}

/// THE SKIRTS: a strip hanging `drop_m` radially under every boundary edge of the chunk's mesh —
/// an edge one triangle alone uses, which is where a neighbour's quads meet this chunk's. Two
/// neighbours state their shared vertices from one set of quanta, but the engine adds each
/// chunk's own origin to its own single-precision offsets, and the two sums differ by a rounding
/// (a tenth of a millimetre at a kilometre): a hairline crack no eye can see, until a pixel's
/// centre falls into it. MEASURED on the hill stand: one pixel of nothing at 970 m, where four
/// rung-1 chunks meet, the same pixel on two flights. A skirt faces outward (away from its
/// triangle's third corner), keeps its edge's normals so the light is continuous, and morphs and
/// sinks with its edge (its bottom's targets are its top's, dropped the same), so the crack is
/// covered at every distance. The rounding is the engine's own floating origin at work; the skirt
/// is the standard cure, two cells deep, under the surface everywhere but in the crack.
fn add_skirts(g: &mut ChunkGeometry, drop_m: f64, ceiling_m: f64) {
    g.skirt_start = g.vertices.len() as u32;
    let o = DVec3::from_array(g.origin_m);
    let at =
        |v: [f32; 3]| -> DVec3 { DVec3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2])) };
    let mut skirt_tris: Vec<[u32; 3]> = Vec::new();
    // ★ ONE BOTTOM A TOP AND A WAY (the speed work, 2026-10-21): a skirt vertex is its top moved along the radial by the
    // hang, so the two edges that meet at a boundary vertex and hang the same way share its bottom — the same corners in
    // the same places, half the skirt's vertices. MEASURED before: every edge pushed its own two bottoms, an eighth of
    // the drawn vertices, and the ground's draw costs by its vertices.
    let tops = g.vertices.len();
    let mut bottoms = [vec![u32::MAX; tops], vec![u32::MAX; tops]];
    for (lo, hi, c, forward) in boundary_edges(&g.triangles, tops) {
        // The edge as its triangle winds it: a → b.
        let (a, b) = if forward { (lo, hi) } else { (hi, lo) };
        let (pa, pb, pc) = (
            at(g.vertices[a as usize]),
            at(g.vertices[b as usize]),
            at(g.vertices[c as usize]),
        );
        // ★ THE SKIRT HANGS INTO THE ROCK ITS EDGE STANDS ON (2026-09-24; the owner: will the
        // deeper skirt "not break the future terrain editing?"): `drop_m` DOWN under a surface
        // that faces the sky — deep enough to meet the sunk coarser rung where a neighbour is
        // still building — and only `ceiling_m` UP over one that faces the body's centre (a
        // cave's roof, a dug tunnel's ceiling), so it never hangs into open space as a curtain at a
        // chunk's border and cannot pierce a roof thicker than that. MEASURED with the deep drop
        // both ways (`skirt_gap`): ceiling skirts of rungs 2 and 3 rose up to 62 m, through shallow
        // caves' roofs toward the sky. ★ THE SIDE IS THE SURFACE'S, NOT ONE TRIANGLE'S (ruling B253): read
        // along the radial at the edge from its two vertices' normals — each the area-weighted sum of
        // every triangle round it, the sea's included (`smooth_normals` over the whole extracted mesh) —
        // so the side the ground is solid on decides it (a wall reads "down"). MEASURED before: the
        // edge's own triangle decided, and at a waterline the top's shore vertex, moved onto the water's
        // level inside its cell, folds a sliver triangle there; it read "ceiling", and its skirt stood
        // two cells UP into the air — the rows of flat-topped blocks on every flat coast's horizon.
        let facing = (at(g.normals[a as usize]) + at(g.normals[b as usize]))
            .dot((o + (pa + pb) * 0.5).normalize());
        let down = facing >= 0.0 || skirts_switch() == "down";
        let hang = if down { drop_m } else { -ceiling_m };
        // A skirt vertex is its top moved along the radial into that rock; its target moves by the
        // same, so the metre along the radial from the vertex to the target is its top's (step 5).
        let way = usize::from(down);
        let mut bottom_of = |g: &mut ChunkGeometry, i: u32| -> u32 {
            let held = bottoms[way][i as usize];
            if held != u32::MAX {
                return held;
            }
            let i = i as usize;
            let p = at(g.vertices[i]);
            let q = p - (o + p).normalize() * hang;
            let new = g.vertices.len() as u32;
            g.vertices.push([q.x as f32, q.y as f32, q.z as f32]);
            g.morph_m.push(g.morph_m[i]);
            g.radials.push(g.radials[i]);
            g.normals.push(g.normals[i]);
            g.packed_normals.push(g.packed_normals[i]);
            g.morph_normals.push(g.morph_normals[i]);
            g.surface.push(g.surface[i]);
            g.heights.push(g.heights[i]);
            if let Some(&q) = g.quarters.get(i) {
                g.quarters.push(q);
            }
            if let Some(&uv) = g.detail_uv.get(i) {
                g.detail_uv.push(uv);
            }
            bottoms[way][i] = new;
            new
        };
        let a2 = bottom_of(g, a);
        let b2 = bottom_of(g, b);
        let qb = g.vertices[b2 as usize];
        // The strip faces away from the triangle's third corner: the winding whose normal points
        // from the edge's middle away from that corner.
        // The two windings are picked by index (a bool is 0 or 1), so both are one expression. The
        // first winding is taken when its normal already points away from the third corner; on a
        // ground triangle the test reads the second, and only a sheer wall's edge reads zero and
        // takes the first (DEFERRED: a sheer wall's skirt can face away from its wall).
        let n = (pb - pa).cross(at(qb) - pa);
        let away = (pa + pb) * 0.5 - pc;
        let back = usize::from(n.dot(away) < 0.0);
        skirt_tris.push([[a, b, b2], [a, b2, b]][back]);
        skirt_tris.push([[a, b2, a2], [a, a2, b2]][back]);
    }
    // ★ THE DEEP FLOOR STAYS LAST (2026-10-20, the owner's pale squares on the far water): the renderer leaves out the
    // list's last `floor_cut` triangles where it draws the sheet, so the skirts go in before them. MEASURED before: the
    // skirts went after the cut floor, so a piece over a lake drew none of its skirts and as many deep-floor triangles in
    // their place.
    let at = g.triangles.len() - g.sea.floor_cut as usize;
    g.triangles.splice(at..at, skirt_tris);
}

/// ★ A MESH'S BOUNDARY EDGES ([`add_skirts`]): every edge one triangle alone uses, as its two vertices (the lower
/// first), its triangle's third corner and whether that triangle winds it lower to higher — in ascending order of the
/// pair. BUCKETED BY THE LOWER VERTEX (the speed work, 2026-10-21): the edges counted and placed by their lower vertex
/// (a counting sort, linear), each vertex's few edges sorted by the higher and counted in runs — the order a map of the
/// pairs walks them, so the skirts come out the same, in the same order. MEASURED before: a map of some 24 000 edges a
/// piece, about a fifth of a piece's own geometry; then one sort of every edge, still 5 % of a builder's time.
fn boundary_edges(triangles: &[[u32; 3]], vertices: usize) -> Vec<(u32, u32, u32, bool)> {
    let corners = |t: &[u32; 3], i: usize| (t[i], t[(i + 1) % 3], t[(i + 2) % 3]);
    let mut start = vec![0u32; vertices + 1];
    for t in triangles {
        for i in 0..3 {
            let (a, b, _) = corners(t, i);
            start[a.min(b) as usize + 1] += 1;
        }
    }
    for v in 0..vertices {
        start[v + 1] += start[v];
    }
    let mut next = start.clone();
    // Each edge's higher vertex, third corner and direction, in its lower vertex's bucket.
    let mut bucket = vec![(0u32, 0u32, false); triangles.len() * 3];
    for t in triangles {
        for i in 0..3 {
            let (a, b, c) = corners(t, i);
            let lo = a.min(b) as usize;
            bucket[next[lo] as usize] = (a.max(b), c, a < b);
            next[lo] += 1;
        }
    }
    let mut out = Vec::new();
    for lo in 0..vertices {
        let run = &mut bucket[start[lo] as usize..start[lo + 1] as usize];
        run.sort_unstable_by_key(|e| e.0);
        let mut k = 0;
        while k < run.len() {
            let (hi, c, forward) = run[k];
            let same = run[k..].iter().take_while(|e| e.0 == hi).count();
            if same == 1 {
                out.push((lo as u32, hi, c, forward));
            }
            k += same;
        }
    }
    out
}

/// THE PACKED NORMAL (step 5's second half, ruling V18): a unit normal as two signed 16-bit
/// numbers on the octahedron — the unit sphere folded onto a square, so two coordinates name every
/// direction (Cigolle et al., "A Survey of Efficient Representations for Independent Unit
/// Vectors"). The widest angle between a normal and its unpacked form is under
/// `OCT_NORMAL_STEP_RAD`. Four bytes a vertex against twelve; the shader unfolds it.
///
/// **Example.** The hill's crease at (641, 300) has a normal 31° off the radial; packed and
/// unpacked it is 31° off by less than a hundredth of a degree, and the light on it moves by a
/// fraction of one level of 255.
#[must_use]
pub fn oct_encode(n: [f32; 3]) -> [i16; 2] {
    let sum = n[0].abs() + n[1].abs() + n[2].abs();
    // A zero normal (a vertex no triangle uses) folds to the square's centre: straight up.
    let (mut x, mut y) = if sum > 0.0 {
        (n[0] / sum, n[1] / sum)
    } else {
        (0.0, 0.0)
    };
    if n[2] < 0.0 {
        let (fx, fy) = ((1.0 - y.abs()) * sign_of(x), (1.0 - x.abs()) * sign_of(y));
        x = fx;
        y = fy;
    }
    // THE PRECISE ROUNDING (Cigolle et al., "oct16P"): the nearest of the four quanta around the
    // folded point is the one whose unfolded normal lies closest to the true one — a rounding of
    // the coordinates alone misses it by up to a cell, because the fold is not a scaling.
    // MEASURED: the plain rounding left one limb pixel of the orbit stand three levels off (the
    // lighting there divides by a near-zero view angle, so it reads the normal's error a
    // hundredfold); the precise one halves the widest angle.
    let (qx, qy) = (x * f32::from(i16::MAX), y * f32::from(i16::MAX));
    let mut best = [snorm16(x), snorm16(y)];
    let mut best_err = f64::MAX;
    for cx in [qx.floor(), qx.ceil()] {
        for cy in [qy.floor(), qy.ceil()] {
            let candidate = [clamp_i16(cx), clamp_i16(cy)];
            let err = sine_error(n, oct_decode(candidate));
            if err < best_err {
                best_err = err;
                best = candidate;
            }
        }
    }
    best
}

/// The squared sine of the angle between two near-unit vectors, from the cross product in
/// 64-bit: linear in the angle, so it tells two candidates a ten-thousandth of a radian apart.
/// (A dot product near one cannot: the 32-bit components' rounding hides half a milliradian.)
/// Every candidate lies within a quantum of the true normal, so no far-side guard is needed
/// (refutation N-1: a guard no input reaches is a red coverage gate).
fn sine_error(a: [f32; 3], b: [f32; 3]) -> f64 {
    let a = DVec3::new(f64::from(a[0]), f64::from(a[1]), f64::from(a[2]));
    let b = DVec3::new(f64::from(b[0]), f64::from(b[1]), f64::from(b[2]));
    let c = a.cross(b);
    c.dot(c)
}

/// A quantum already rounded, clamped to the signed 16-bit range.
fn clamp_i16(q: f32) -> i16 {
    q.clamp(f32::from(-i16::MAX), f32::from(i16::MAX)) as i16
}

/// The unit normal a packed pair names: the shader's own steps, for the tests and the bound.
#[must_use]
pub fn oct_decode(e: [i16; 2]) -> [f32; 3] {
    // The GPU's own rule for a signed 16-bit quantum: divided by 32 767, and −32 768 reads −1.
    let x = (f32::from(e[0]) / f32::from(i16::MAX)).max(-1.0);
    let y = (f32::from(e[1]) / f32::from(i16::MAX)).max(-1.0);
    let z = 1.0 - x.abs() - y.abs();
    let t = (-z).clamp(0.0, 1.0);
    let ux = x + if x >= 0.0 { -t } else { t };
    let uy = y + if y >= 0.0 { -t } else { t };
    let len = (ux * ux + uy * uy + z * z).sqrt();
    [ux / len, uy / len, z / len]
}

/// The widest angle between a unit normal and its packed form, in radians (MEASURED in the
/// tests over a real chunk's normals: about 5e-5; the 16-bit square's cell is 2 / 65 534).
pub const OCT_NORMAL_STEP_RAD: f64 = 1.0e-4;

/// `+1` for a non-negative number, `−1` otherwise (the octahedron's fold keeps a zero's side).
fn sign_of(v: f32) -> f32 {
    if v >= 0.0 { 1.0 } else { -1.0 }
}

/// A number in `[−1, 1]` as a signed 16-bit quantum, rounded to nearest.
fn snorm16(v: f32) -> i16 {
    (v.clamp(-1.0, 1.0) * f32::from(i16::MAX)).round() as i16
}

/// Per-vertex normals: the sum of the adjoining triangles' area-weighted normals, normalised. A
/// vertex no triangle uses (never emitted by the extractor) would keep a zero normal.
#[must_use]
pub fn smooth_normals(vertices: &[[f32; 3]], triangles: &[[u32; 3]]) -> Vec<[f32; 3]> {
    let mut sums = vec![[0.0f32; 3]; vertices.len()];
    for t in triangles {
        let a = vertices[t[0] as usize];
        let b = vertices[t[1] as usize];
        let c = vertices[t[2] as usize];
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let w = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n = [
            u[1] * w[2] - u[2] * w[1],
            u[2] * w[0] - u[0] * w[2],
            u[0] * w[1] - u[1] * w[0],
        ];
        for i in t {
            let s = &mut sums[*i as usize];
            s[0] += n[0];
            s[1] += n[1];
            s[2] += n[2];
        }
    }
    sums.iter()
        .map(|s| {
            let len = (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
            if len > 0.0 {
                [s[0] / len, s[1] / len, s[2] / len]
            } else {
                *s
            }
        })
        .collect()
}

/// The lane's counters: every refusal is counted, never silent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ChunkCounters {
    /// A surface statement whose recipe tag is not this client's: never drawn.
    pub foreign_generator: u64,
    /// A surface statement whose frame carries no seed, or whose radius the ladder refuses.
    pub no_body: u64,
    /// ★ A surface statement with NO CHARTER (slice 8b stage 1): the realm states it is seed-shaped
    /// and none of its physical facts reached the client yet, so the lane builds no ground for it
    /// until its charter lands (counted once a wait). One realm's ground waits; the world stands.
    pub no_charter: u64,
    /// Surface statements accepted WITH a charter in hand — the presence counter beside the
    /// refusal, so "nobody ships a charter" and "everybody does" are two different readings.
    pub charters_held: u64,
    /// A request for a key outside the body's ladder.
    pub outside: u64,
    /// Jobs submitted to the workers.
    pub submitted: u64,
    /// Chunks harvested by the engine.
    pub harvested: u64,
    /// Polls that returned the whole cap (M8-2a): a harvest that fills its cap every frame is the
    /// wall, not the workers.
    pub harvest_full: u64,
    /// ★ A request whose artifact field is not whole yet (slice 8c stage C4c): the level still
    /// assembling, or a tile the stencil reads not here. Not queued; asked again next frame; the
    /// coarser rung stands (ruling F9).
    pub awaiting_artifact: u64,
    /// ★ A realm whose artifact ARRIVED after chunks of it were built from the recipe's own
    /// relief (slice 8c stage C4c): those chunks and parents are dropped and rebuilt on the field.
    /// The one visible change is a recipe-to-artifact step at login, ledgered.
    pub artifact_rebuilds: u64,
    /// ★ CHUNKS HARVESTED WITH NO TRIANGLE (the coast flight's hole instrument, 2026-09-20): a
    /// chunk whose asked slice held no ground counts as built and drawn everywhere else, and the
    /// eye sees through the ground there. Named on the stamp too ([`ChunkLane::take_empty`]).
    pub empty_chunks: u64,
    /// ★ STALE BUILDS REFUSED (the coast flight, 2026-09-20): a chunk that landed built on
    /// another artifact than the lane holds for its realm — a job the workers were already
    /// running on the recipe's relief when the head arrived, whose result landed under the fresh
    /// request's pending entry and stood resident, empty, where the ground is. MEASURED: a third
    /// of the 717 hole columns at rest were such chunks. The lane drops it and the next request
    /// builds it on the field.
    pub stale_builds: u64,
    /// ★ CHUNKS HARVESTED ON THE ROUGH GROUND (ruling B86 item 7, the safety net): a fine tile they read had not
    /// landed; each is built again once the tiles are here.
    pub rough_builds: u64,
    /// ★ ROUGH CHUNKS ASKED AGAIN ON THE FINE GROUND, their tiles landed (the rough one stands until the fine lands).
    pub rough_upgrades: u64,
    /// ★ BUILT FOR NOTHING (the speed work, 2026-10-22): chunks whose build finished after they were released (the eye
    /// had moved on), dropped at the harvest unseen.
    pub discarded: u64,
}

/// How many refused requests and empty chunks a frame NAMES on the stamp (the counters count them
/// all).
pub const NAMED_PER_FRAME: usize = 12;

/// One refused request, named: the realm, the key, and the tiles its stencil still waits for
/// (none when the head itself is not here at the stated digest).
pub type Refusal = (RealmId, ChunkKey, Vec<(u8, u32, u32)>);

/// The field level of a chunk built on no field (`ChunkGeometry::field_level`).
pub const NO_FIELD: u32 = u32::MAX;

/// How many slices either way of an empty chunk [`ChunkLane::hole_columns`] looks for a sibling
/// with ground: a column's span is the column bound over the ground, a few slices at most.
pub const HOLE_SIBLING_SLICES: i32 = 4;

/// The lane: the bodies it knows, the chunks it holds, the workers it drives.
pub struct ChunkLane {
    workers: Box<dyn ChunkWorkers>,
    /// This client's declared recipe tag: a realm's surface must state the same one.
    declared: u64,
    bodies: BTreeMap<RealmId, Arc<BodyDefinition>>,
    /// The charter each body's realm stated, held beside the body. Nothing reads it yet: stage 3 is
    /// where the relief law takes it, and the record is carried now because appending a word after
    /// the freeze is impossible.
    charters: BTreeMap<RealmId, vd_core::look::BodyCharter>,
    /// Realms whose surface statement was refused: counted ONCE, never re-read each frame.
    refused: BTreeSet<RealmId>,
    /// ★ Realms whose surface came without its charter and waits for it (ruling B140): counted once, read again each frame.
    charterless: BTreeSet<RealmId>,
    /// ★ THE ARTIFACTS the realms shipped (slice 8c stage C4c), by pointer, refreshed when the
    /// book's epoch for a realm changes.
    artifacts: BTreeMap<RealmId, Arc<ArtifactCache>>,
    /// ★ THE SNOW LINE of each realm whose artifact is whole and whose body has snow (ruling B75 item 4;
    /// [`crate::surface::snow_line_of`]): the drawing paints snow over it.
    snow_lines: BTreeMap<RealmId, vd_terrain::surface::SnowLine>,
    /// ★ Each realm's snow edge row (ruling B279, [`crate::surface::snow_edge_row`]).
    snow_edges: BTreeMap<RealmId, [f32; 4]>,
    /// ★ THE SEASON'S STEP on each realm's climate record (ruling B157, [`ChunkLane::set_season_step`]).
    season_steps: BTreeMap<RealmId, i64>,
    /// ★ THE ARTIFACT EACH REALM STATES it serves (the far-view ship): a realm that states a
    /// digest is built on that artifact and on nothing else — a request while the head at that
    /// digest is not here WAITS (counted), and the recipe's own relief is never drawn for it.
    expected: BTreeMap<RealmId, [u64; 2]>,
    resident: BTreeSet<(RealmId, ChunkKey)>,
    /// Every chunk still building, with the priority it was last asked at (ruling B22 step 2: a
    /// re-request at the same priority leaves the workers' queue alone).
    pending: BTreeMap<(RealmId, ChunkKey), u32>,
    /// Resident plus pending chunks per realm, so a release is a lookup, not a scan (SL9).
    held: BTreeMap<RealmId, usize>,
    counters: ChunkCounters,
    /// ★ THE REQUESTS REFUSED FOR THE ARTIFACT THIS FRAME, NAMED (the coast flight's hole
    /// instrument): drained by the renderer into the stamp each frame, capped.
    awaiting_frame: Vec<Refusal>,
    /// ★ EVERY MISSING TILE THIS FRAME, counted over every awaiting chunk, uncapped (2026-09-22):
    /// which tiles the wanted set really waits for, held against the tiles the book holds.
    missing_hist: BTreeMap<(RealmId, u8, u32, u32), u32>,
    /// ★ THE CHUNKS HARVESTED EMPTY THIS FRAME, NAMED with the field level they were built on:
    /// drained into the stamp, capped.
    empty_frame: Vec<(RealmId, ChunkKey, u32)>,
    /// ★ EVERY RESIDENT CHUNK THAT HOLDS NO TRIANGLE, with the field level it was built on: what
    /// [`ChunkLane::hole_columns`] reads to find a column none of whose resident slices holds
    /// ground.
    empty_resident: BTreeMap<(RealmId, ChunkKey), u32>,
    /// ★ THE RESIDENT CHUNKS BUILT ON THE ROUGH GROUND (B86 item 7), and those of them building again on the fine ground.
    rough: BTreeSet<(RealmId, ChunkKey)>,
    /// ★ THE RESIDENT CHUNKS BUILT ON THE 128 m GROUND UNDER THE 16 m LEVEL (ruling B95).
    coarse: BTreeSet<(RealmId, ChunkKey)>,
    /// ★ THE GROUND EACH RESIDENT PIECE'S OWN FIELD STOOD ON where it is not the whole ground (the rungs' blending in time,
    /// 2026-12-12; [`ChunkGeometry::own_ground`]): its rebuild's job carries it ([`ChunkJob::before`]).
    old_ground: BTreeMap<(RealmId, ChunkKey), OldGround>,
    /// ★ THE CHUNKS BUILT BEFORE THEIR REALM'S COAST MASK LANDED (slice S1): no sea yet; built again once it is here.
    dry: BTreeSet<(RealmId, ChunkKey)>,
    /// ★ The far pieces built before their realm's far lakes landed (ruling B116 part 2).
    far: BTreeSet<(RealmId, ChunkKey)>,
    /// ★ The resident pieces built without thinning (ruling B127), and those of them building again thinned.
    unthinned: BTreeSet<(RealmId, ChunkKey)>,
    thinning: BTreeSet<(RealmId, ChunkKey)>,
    upgrading: BTreeSet<(RealmId, ChunkKey)>,
    /// ★ THE RESIDENT PIECES WAITING FOR THEIR CANOPY PLANES (ruling B379, [`ChunkGeometry::canopy_wait`]) and the 16 m tiles
    /// each waits for.
    canopy: BTreeMap<(RealmId, ChunkKey), Vec<crate::canopy_ahead::PlaneKey>>,
    /// The canopy planes made when the lane last looked (`crate::ecotone::planes_made`): a new plane asks the walk again of
    /// every realm with a piece waiting for one.
    planes_seen: u64,
    /// ★ THE ARTIFACT'S EPOCH AT WHICH A ROUGH OR COARSE CHUNK WAS LAST FOUND WAITING (ruling B95): whether it may be built
    /// again depends on its realm's artifact (and, for a dry piece, whether its season is read, ruling B157), so the check
    /// is made again only when that changed — never on every frame for every waiting chunk (the 16 m level leaves many
    /// thousands of chunks on the 128 m ground until its tiles land).
    /// ★ (Ruling B379: a piece waiting for its canopy planes is asked again also when a plane was made — the planes made then
    /// beside the epoch; nought for every other piece.)
    waiting_at: BTreeMap<(RealmId, ChunkKey), (u64, u64)>,
    /// ★ HOW MANY TIMES THE LANE'S STATE CHANGED (the speed step, 2026-10-20): a body or an artifact stated, a chunk
    /// asked, harvested, rebuilt or released. The engine walks a ladder's wanted set only when this or the set moved
    /// ([`ChunkLane::changes`]).
    changes: u64,
    /// The change count by realm: what moved of one realm's ground ([`ChunkLane::changes_of`]).
    realm_changes: BTreeMap<RealmId, u64>,
    /// The parent meshes the workers share.
    parents: Arc<ParentCache>,
    /// ★ THE LANE'S CLOCK (ruling B380): the display moment the engine stated for this frame ([`ChunkLane::set_clock`]),
    /// seconds — the lane reads no clock of its own.
    clock_s: f64,
    /// ★ WHEN EACH PIECE STILL BUILDING WAS ASKED AT THE PATH'S CLASS (ruling B380, `crate::speed_lead::on_path_class`):
    /// stamped when it is submitted or moved into that class, dropped when it leaves the class or the lane.
    asked_at: BTreeMap<(RealmId, ChunkKey), f64>,
    /// ★ THE LAND LATENCY (ruling B380): the seconds from those stamps to the harvest, over the window
    /// ([`ChunkLane::set_clock`]'s `window_s`).
    latency: crate::speed_lead::LandLatency,
    latency_window_s: f64,
}

impl ChunkLane {
    /// A lane over `workers`, for a client whose declared recipe tag is `declared`.
    #[must_use]
    pub fn new(workers: Box<dyn ChunkWorkers>, declared: u64) -> ChunkLane {
        ChunkLane {
            workers,
            declared,
            bodies: BTreeMap::new(),
            charters: BTreeMap::new(),
            snow_lines: BTreeMap::new(),
            snow_edges: BTreeMap::new(),
            season_steps: BTreeMap::new(),
            refused: BTreeSet::new(),
            charterless: BTreeSet::new(),
            artifacts: BTreeMap::new(),
            expected: BTreeMap::new(),
            resident: BTreeSet::new(),
            pending: BTreeMap::new(),
            held: BTreeMap::new(),
            counters: ChunkCounters::default(),
            awaiting_frame: Vec::new(),
            missing_hist: BTreeMap::new(),
            empty_frame: Vec::new(),
            rough: BTreeSet::new(),
            coarse: BTreeSet::new(),
            old_ground: BTreeMap::new(),
            dry: BTreeSet::new(),
            far: BTreeSet::new(),
            unthinned: BTreeSet::new(),
            thinning: BTreeSet::new(),
            upgrading: BTreeSet::new(),
            canopy: BTreeMap::new(),
            planes_seen: 0,
            waiting_at: BTreeMap::new(),
            changes: 0,
            realm_changes: BTreeMap::new(),
            empty_resident: BTreeMap::new(),
            parents: Arc::new(ParentCache::default()),
            clock_s: 0.0,
            asked_at: BTreeMap::new(),
            latency: crate::speed_lead::LandLatency::default(),
            latency_window_s: 0.0,
        }
    }

    /// ★ THE FRAME'S MOMENT AND THE LATENCY'S WINDOW (ruling B380): the display moment `now_s` the requests and the harvest
    /// of this frame are stamped at, and the seconds over which the land latency is read.
    pub fn set_clock(&mut self, now_s: f64, window_s: f64) {
        self.clock_s = now_s;
        self.latency_window_s = window_s;
    }

    /// ★ THE LAND LATENCY (ruling B380): the median seconds from a piece's request at the path's class to its harvest over
    /// the window, as the last harvest that landed one left it; `None` before any did.
    #[must_use]
    pub fn land_latency_s(&self) -> Option<f64> {
        self.latency.value()
    }

    /// The requests refused for the artifact since the last take, named (capped at
    /// [`NAMED_PER_FRAME`]).
    pub fn take_awaiting(&mut self) -> Vec<Refusal> {
        std::mem::take(&mut self.awaiting_frame)
    }

    /// The missing tiles of this frame's awaiting chunks, each with how many chunks wait on it.
    pub fn take_missing_hist(&mut self) -> BTreeMap<(RealmId, u8, u32, u32), u32> {
        std::mem::take(&mut self.missing_hist)
    }

    /// The chunks harvested empty since the last take, named with their field level (capped at
    /// [`NAMED_PER_FRAME`]).
    /// ★ THE LANE'S CHANGE COUNT (the speed step, 2026-10-20): it moves whenever anything a ladder's request walk reads
    /// moved — a body or an artifact stated, a chunk asked, harvested, rebuilt or released — so an engine whose wanted
    /// set and change count both stand still knows the walk would ask for nothing new.
    #[must_use]
    pub fn changes(&self) -> u64 {
        self.changes
    }

    /// ★ ONE REALM'S CHANGE COUNT (the speed work, 2026-10-22): [`ChunkLane::changes`] for the moves of that realm's
    /// ground alone, so an engine walks again only the realms that moved (the far planets' rows move every frame, the
    /// still eye's own ground not at all).
    #[must_use]
    pub fn changes_of(&self, realm: RealmId) -> u64 {
        self.realm_changes.get(&realm).copied().unwrap_or(0)
    }

    /// Count `by` changes of `realm`'s ground, in the lane's count and the realm's own.
    fn changed(&mut self, realm: RealmId, by: u64) {
        self.changes += by;
        *self.realm_changes.entry(realm).or_insert(0) += by;
    }

    pub fn take_empty(&mut self) -> Vec<(RealmId, ChunkKey, u32)> {
        std::mem::take(&mut self.empty_frame)
    }

    /// ★ THE HOLE COLUMNS of a realm (the coast flight's hole instrument, 2026-09-20): the chunk
    /// columns that hold a resident chunk and NO resident chunk with a triangle — the ground of
    /// that column is drawn by nobody, and the eye sees a hole where it should be. The count,
    /// and the first [`NAMED_PER_FRAME`] of them by their empty key. A walk of the EMPTY resident
    /// chunks (an instrument's cost, a few thousand at most) with a lookup per neighbouring slice,
    /// never a scan of the whole resident set.
    #[must_use]
    pub fn hole_columns(&self, realm: RealmId) -> (u64, Vec<(ChunkKey, u32)>) {
        let mut seen: BTreeSet<(vd_seed::bend::Face, u8, i32, i32)> = BTreeSet::new();
        let mut count = 0u64;
        let mut named = Vec::new();
        // An empty chunk the lane no longer holds names no hole (a dropped realm's leftovers
        // MEASURED as 717 phantom holes before this guard). The guard reads inside the walk's own
        // filter, not as an `if` in the body: the lane writes `empty_resident` and `resident`
        // together on every path it has, so the body's `if` could never take both ways and HR5
        // could not measure it. Example: a key the home moon's realm dropped names no hole.
        for ((_, key), level) in self
            .empty_resident
            .iter()
            .filter(|((r, k), _)| (*r == realm) & self.resident.contains(&(realm, *k)))
        {
            if !seen.insert((key.face, key.rung, key.x, key.y)) {
                continue;
            }
            // A column's slices are a few apart at most: the span is the bound over the ground.
            let mut holds_ground = false;
            let mut dz = -HOLE_SIBLING_SLICES;
            while dz <= HOLE_SIBLING_SLICES {
                let sibling = ChunkKey {
                    z: key.z + dz,
                    ..*key
                };
                holds_ground |= (dz != 0)
                    & self.resident.contains(&(realm, sibling))
                    & !self.empty_resident.contains_key(&(realm, sibling));
                dz += 1;
            }
            if !holds_ground {
                count += 1;
                if named.len() < NAMED_PER_FRAME {
                    named.push((*key, *level));
                }
            }
        }
        (count, named)
    }

    /// The counters.
    #[must_use]
    pub fn counters(&self) -> ChunkCounters {
        self.counters
    }

    /// What the workers have built (M8-2a).
    #[must_use]
    pub fn built(&self) -> BuildCount {
        self.workers.built()
    }

    /// What the parent cache did (M8-2a).
    #[must_use]
    pub fn parent_stats(&self) -> ParentStats {
        self.parents.stats()
    }

    /// State a realm's parenting slices to the workers' parent cache ([`ParentCache::set_parenting`]).
    pub fn set_parenting(&self, realm: RealmId, slices: Arc<Vec<ParentSlices>>) {
        self.parents.set_parenting(realm, slices);
    }

    /// How many chunks are still building: the instrument a picture gate waits on for "the whole
    /// wanted set landed", beside `terrain_chunks_drawn` for "the first one did".
    #[must_use]
    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    /// State a realm's surface: its statement, its CHARTER and its look. The body is built from the
    /// seed in the statement's frame and the look shell's radius. A statement with a foreign recipe
    /// tag, a frame without a seed, or a radius the ladder refuses is counted and the realm gets no
    /// body. Stating the same surface twice keeps the body; a refused realm is counted once and then
    /// ignored until it is forgotten (a refusal used to be re-counted and the body re-derived on every
    /// frame — the refuter's finding).
    ///
    /// ★ THE CHARTER IS REQUIRED (slice 8b §4.1/§4.2 rule 3): no body is built from numbers nobody
    /// authored, and the lane counts the surface that came without one. ★ IT WAITS, NEVER REFUSES
    /// (2026-10-31): since ruling B140 the charter is the PARENT's statement, which the gateway splices
    /// into the realm's own look once it holds it (`vd_connection_plane::window::composed_look`), so at
    /// a login the realm's surface may land a few frames before its charter. MEASURED: refused for
    /// good, the home planet was never drawn in three logins of four at the 1 500 km stand. The
    /// surface without its charter is counted once and read again each frame until the charter lands.
    pub fn state_surface(
        &mut self,
        realm: RealmId,
        surface: &SurfaceStmt,
        charter: Option<&vd_core::look::BodyCharter>,
        look: &Boundary,
    ) {
        if self.bodies.contains_key(&realm) | self.refused.contains(&realm) {
            return;
        }
        let Some(charter) = charter else {
            self.counters.no_charter += u64::from(self.charterless.insert(realm));
            return;
        };
        self.charterless.remove(&realm);
        self.changed(realm, 1);
        if surface.generator != self.declared {
            self.counters.foreign_generator += 1;
            self.refused.insert(realm);
            return;
        }
        // ★ THE CLIENT BUILDS THE BODY FROM THE SAME INTEGERS THE SHARD USED (slice 8b stage 3).
        // The two words come off the realm's own charter, not off anything the client derives, so
        // the client's chunks equal the shard's byte for byte and the no-drift gate stays a
        // measurement that could fail.
        let facts = vd_terrain::BodyFacts::new(charter.gravity_mm_s2, charter.bulk_density_kgm3);
        let body = match (surface.frame, look) {
            (FrameRef::PlanetCentered { planet_seed }, Boundary::Shell { r }) => {
                BodyDefinition::from_seed(planet_seed, *r, facts)
            }
            _ => None,
        };
        match body {
            Some(body) => {
                self.bodies.insert(realm, Arc::new(body));
                self.charters.insert(realm, *charter);
                self.counters.charters_held += 1;
            }
            None => {
                self.counters.no_body += 1;
                self.refused.insert(realm);
            }
        }
    }

    /// The charter the lane holds for a realm — what the realm stated about itself, in whole
    /// numbers. Nothing in the shipped path reads it yet (stage 3 is where the relief law does);
    /// the dev state reads it so a flight can prove a client received one.
    #[must_use]
    pub fn charter(&self, realm: RealmId) -> Option<&vd_core::look::BodyCharter> {
        self.charters.get(&realm)
    }

    /// The body the lane holds for a realm.
    #[must_use]
    pub fn body(&self, realm: RealmId) -> Option<&Arc<BodyDefinition>> {
        self.bodies.get(&realm)
    }

    /// Whether a realm stated its surface and waits for its charter (no body yet; [`Self::state_surface`]).
    #[must_use]
    pub fn waits_for_charter(&self, realm: RealmId) -> bool {
        self.charterless.contains(&realm)
    }

    /// Forget a realm: its body, its artifact and every chunk of it.
    pub fn forget(&mut self, realm: RealmId) {
        self.changed(realm, 1);
        crate::canopy_ahead::forget(realm);
        self.bodies.remove(&realm);
        self.charters.remove(&realm);
        self.snow_lines.remove(&realm);
        self.snow_edges.remove(&realm);
        self.refused.remove(&realm);
        self.charterless.remove(&realm);
        self.artifacts.remove(&realm);
        self.expected.remove(&realm);
        self.drop_chunks(realm);
    }

    /// ★ STATE THE ARTIFACT A REALM SAYS IT SERVES (the far-view ship), off its look bag: `Some`
    /// makes every request for the realm wait until the head at that digest is here; `None`
    /// (a realm that states none) lets the recipe's own relief build. A change of digest drops
    /// the chunks built on the old one.
    pub fn expect_artifact(&mut self, realm: RealmId, digest: Option<[u64; 2]>) {
        let before = self.expected.get(&realm).copied();
        if before == digest {
            return;
        }
        self.changed(realm, 1);
        match digest {
            Some(d) => {
                self.expected.insert(realm, d);
            }
            None => {
                self.expected.remove(&realm);
            }
        }
        if before.is_some() && self.held.get(&realm).copied().unwrap_or(0) > 0 {
            self.counters.artifact_rebuilds += 1;
            self.drop_chunks(realm);
        }
    }

    /// The artifact a realm states it serves, as the lane holds it.
    #[must_use]
    pub fn expected_artifact(&self, realm: RealmId) -> Option<[u64; 2]> {
        self.expected.get(&realm).copied()
    }

    /// Drop every chunk of a realm — resident, building, and the parents — keeping its body.
    fn drop_chunks(&mut self, realm: RealmId) {
        self.changed(realm, 1);
        self.held.remove(&realm);
        self.parents.forget(realm);
        self.resident.retain(|(r, _)| *r != realm);
        self.empty_resident.retain(|(r, _), _| *r != realm);
        self.old_ground.retain(|(r, _), _| *r != realm);
        self.asked_at.retain(|(r, _), _| *r != realm);
        let pending: Vec<ChunkKey> = self
            .pending
            .keys()
            .filter(|(r, _)| *r == realm)
            .map(|(_, k)| *k)
            .collect();
        for key in pending {
            self.pending.remove(&(realm, key));
            self.workers.cancel(realm, key);
        }
    }

    /// ★ STATE A REALM'S ARTIFACT (slice 8c stage C4c), as the client's book holds it now. Held by
    /// pointer and refreshed when the book's epoch moved (a level or a tile landed), so the next
    /// request reads the newest field. The FIRST artifact for a realm that already has chunks
    /// drops them: they were built from the recipe's own relief and would stand beside chunks
    /// built on the field (counted as `artifact_rebuilds`). ★ A LATE RECORD under the head held (2026-12-22): every piece
    /// standing is built again with it, drawn as it is until then.
    ///
    /// **Example.** A new world: a pilot stands on the home planet while its climate is still computed, on bare ground under
    /// a clear sky; the record lands, and grass, trees and the sea's waves come piece by piece where she stands.
    pub fn state_artifact(&mut self, realm: RealmId, cache: &ArtifactCache) {
        let held = self.artifacts.get(&realm).map(|a| (a.head, a.epoch));
        if held == Some((cache.head, cache.epoch)) {
            return;
        }
        self.changed(realm, 1);
        let first = held.is_none_or(|(head, _)| head != cache.head);
        if first {
            let had = self.held.get(&realm).copied().unwrap_or(0) > 0;
            if had {
                self.counters.artifact_rebuilds += 1;
            }
            // ★ THE BODY TAKES THE SOLVED SEA (C5): every chunk built from here on reads the
            // artifact's sea where its column holds no water row (the far view, the halo). ★ AND THE
            // SOLVED BAND (ruling B55): the head's two heights size the ladder, so a summit over the
            // recipe's band is built whole; a head the ladder refuses keeps the recipe's band. A band
            // that moved drops every pending build too: each read the old ladder.
            let mut moved = false;
            if let Some(body) = self.bodies.get(&realm) {
                let wet = body.with_sea_m(cache.head.sea());
                // ★ AND THE FINE GROUND'S BAND (B2; ruling B83 item 3) where the 128 m level applies.
                let banded = wet
                    .with_fine_band_m(cache.head.low_m, cache.head.high_m, cache.head.sea_m)
                    .unwrap_or(wet);
                moved = banded.ladder() != body.ladder();
                self.bodies.insert(realm, Arc::new(banded));
            }
            if had | moved {
                self.drop_chunks(realm);
            }
        } else if self
            .artifacts
            .get(&realm)
            .is_some_and(|a| a.late != cache.late)
        {
            // ★ A LATE RECORD under the same head (2026-12-22): the realm's climate or its far shares landed after its
            // pieces were built, so everything read for them is read again and each piece standing is built again — drawn
            // as it is until its new build lands (a build in flight on the old cache is stale as it lands).
            self.parents.forget(realm);
            self.dry
                .extend(self.resident.iter().filter(|(r, _)| *r == realm).copied());
        }
        // ★ THE SNOW LINE (ruling B75 item 4): read again with every change of the cache, so it stands from the moment
        // the artifact is whole; the chunks keep their bytes, the drawing paints the line.
        let line = self
            .bodies
            .get(&realm)
            .zip(self.charters.get(&realm))
            .and_then(|(body, charter)| crate::surface::snow_line_of(body, charter, cache));
        match line {
            Some(line) => self.snow_lines.insert(realm, line),
            None => self.snow_lines.remove(&realm),
        };
        let edge = self
            .bodies
            .get(&realm)
            .zip(self.charters.get(&realm))
            .and_then(|(body, charter)| crate::surface::snow_edge_row(body, charter, cache));
        match edge {
            Some(edge) => self.snow_edges.insert(realm, edge),
            None => self.snow_edges.remove(&realm),
        };
        // ★ THE GULLY SNOW'S WORDS (ruling B281): the line and the band's gain to the material builders' book.
        self.parents.details().nodes().set_snow(
            realm,
            self.snow_lines.get(&realm).zip(edge).map(|(l, e)| {
                [
                    l.base_m.to_f64(),
                    l.per_sin2_m.to_f64(),
                    l.per_sin_m.to_f64(),
                    f64::from(e[3]),
                ]
            }),
        );
        // ★ THE SUBSTANCE LAWS' WORDS (the node laws on both hosts, `crate::substance`): the charter's air and the landscape's
        // time — the body's age, ruling B179 Q1's named interim (the census's one system age, `HOME_SYSTEM_AGE_YR`) — stated
        // again with every change of the cache, since a dropped piece set forgets them with its nodes.
        if let Some(charter) = self.charters.get(&realm) {
            // (The ecotone bench's switch reads the charter's own words; nothing is kept with the switch off.)
            crate::ecotone::set_charter(realm, crate::surface::charter_words(charter));
            self.parents.details().nodes().set_words(
                realm,
                vd_terrain::substance::SubstanceWords {
                    age_yr: vd_terrain::home::HOME_SYSTEM_AGE_YR,
                    ..vd_terrain::substance::SubstanceWords::of(&crate::surface::charter_words(
                        charter,
                    ))
                },
            );
        }
        let held = Arc::new(cache.clone());
        self.parents.set_newest(realm, Arc::clone(&held));
        // ★ THE CANOPY PLANES BUILT AHEAD (ruling B379): the builders ahead read the realm's newest ground for its landed 16 m tiles.
        if let (Some(body), Some(words), true) = (
            self.bodies.get(&realm),
            self.parents.details().nodes().words(realm),
            cache.finer().is_some(),
        ) {
            crate::canopy_ahead::state(realm, Arc::clone(body), Arc::clone(&held), words);
        }
        self.artifacts.insert(realm, held);
    }

    /// ★ THE SNOW LINE of a realm as the drawing reads it (ruling B75 item 4): `[base, per sin², per |sin|, 1]`, metres
    /// over the ladder radius at a latitude's sine ([`vd_terrain::surface::SnowLine`]); `None` where the realm draws no
    /// snow (its artifact not whole, or no snow on its body).
    #[must_use]
    pub fn snow_line(&self, realm: RealmId) -> Option<[f32; 4]> {
        self.snow_lines.get(&realm).map(|l| {
            [
                l.base_m.to_f64() as f32,
                l.per_sin2_m.to_f64() as f32,
                l.per_sin_m.to_f64() as f32,
                1.0,
            ]
        })
    }

    /// ★ THE SNOW LINE'S EDGE ROW of a realm (ruling B279, [`crate::surface::snow_edge_row`]): `[A, sin δ₁, sin δ₂, 1]`;
    /// `None` where the realm draws no snow.
    #[must_use]
    pub fn snow_edge(&self, realm: RealmId) -> Option<[f32; 4]> {
        self.snow_edges.get(&realm).copied()
    }

    /// ★ THE SEASON'S STEP a realm's builds read its climate record at (ruling B157: the waves' wind), stated by the engine
    /// each frame from the sky it draws (`vd_client::season`); `None` forgets it.
    pub fn set_season_step(&mut self, realm: RealmId, step: Option<i64>) {
        let before = match step {
            Some(step) => self.season_steps.insert(realm, step),
            None => self.season_steps.remove(&realm),
        };
        // ★ A SEASON READ OR FORGOTTEN frees the realm's waiting pieces: a dry water piece waits for its season as well as
        // for its artifact ([`ChunkLane::upgradable`]), so the marks made at the artifact's epoch are forgotten and the walk
        // runs again. MEASURED before: pieces built before the season was read stood waterless for good, their sea floor a
        // pale veil over the sea from orbit, bounded by the pieces' straight edges and changing from run to run.
        if before.is_some() != step.is_some() {
            self.waiting_at.retain(|(r, _), _| *r != realm);
            self.changed(realm, 1);
        }
    }

    /// The season's step the lane holds for a realm.
    #[must_use]
    pub fn season_step(&self, realm: RealmId) -> Option<i64> {
        self.season_steps.get(&realm).copied()
    }

    /// The artifact the lane holds for a realm.
    #[must_use]
    pub fn artifact(&self, realm: RealmId) -> Option<&Arc<ArtifactCache>> {
        self.artifacts.get(&realm)
    }

    /// Whether a chunk has ARRIVED (harvested, resident) — the release hold's question (step 2): a
    /// chunk still building is held, not arrived.
    #[must_use]
    pub fn is_resident(&self, realm: RealmId, key: ChunkKey) -> bool {
        self.resident.contains(&(realm, key))
    }

    /// Whether the lane holds or is building a chunk.
    #[must_use]
    pub fn holds(&self, realm: RealmId, key: ChunkKey) -> bool {
        self.resident.contains(&(realm, key)) | self.pending.contains_key(&(realm, key))
    }

    /// The parent cache the workers share (the engine sizes it to its workers).
    #[must_use]
    pub fn parents(&self) -> &Arc<ParentCache> {
        &self.parents
    }

    /// Ask for a chunk, at `priority` (the lower builds first: the wanted set's own order). A realm
    /// without a body or a key outside its ladder is refused and counted; a chunk already held or
    /// building is not queued twice. Any rung, beside any other (step 2).
    pub fn request(&mut self, realm: RealmId, key: ChunkKey, priority: u32) {
        self.request_reading(realm, key, priority, true);
    }

    /// [`ChunkLane::request`] for a key the caller has just found not resident ([`ChunkLane::is_resident`]): the same
    /// answer without the residency read again (the speed work, 2026-10-22: the engine's request walk reads it first).
    pub fn request_absent(&mut self, realm: RealmId, key: ChunkKey, priority: u32) {
        self.request_reading(realm, key, priority, false);
    }

    /// [`ChunkLane::request`], reading the residency (`check`) or taking the caller's word that the key is not resident.
    fn request_reading(&mut self, realm: RealmId, key: ChunkKey, priority: u32, check: bool) {
        let Some(body) = self.bodies.get(&realm) else {
            self.counters.no_body += 1;
            return;
        };
        if !vd_terrain::lattice::in_ladder(body, key) {
            self.counters.outside += 1;
            return;
        }
        if check && self.resident.contains(&(realm, key)) {
            return;
        }
        // ★ A RE-REQUEST RE-KEYS A WAITING JOB ONLY WHEN ITS PRIORITY CHANGED (ruling B22 step 2).
        // The engine asks for every wanted chunk not yet resident on every frame, and a re-key is a
        // lock of the workers' queue and a move inside it: MEASURED up to 2 395 waiting jobs at
        // 240 m/s, re-keyed on every frame whether or not a descent had moved their places.
        if let Some(asked) = self.pending.get_mut(&(realm, key)) {
            if *asked != priority {
                // ★ THE STAMP FOLLOWS THE CLASS (ruling B380): a piece moved into the path's class is asked there from
                // now; one moved out of it is no longer measured.
                let was = crate::speed_lead::on_path_class(*asked);
                *asked = priority;
                self.workers.reprioritise(realm, key, priority);
                match (was, crate::speed_lead::on_path_class(priority)) {
                    (false, true) => {
                        self.asked_at.insert((realm, key), self.clock_s);
                    }
                    (true, false) => {
                        self.asked_at.remove(&(realm, key));
                    }
                    _ => {}
                }
            }
            return;
        }
        // ★ THE ARTIFACT'S FIELD MUST BE WHOLE FOR THIS CHUNK (slice 8c stage C4c): a chunk whose
        // level is assembling or whose tiles are not all here is not queued — asked again next
        // frame, while the coarser rung stands (ruling F9). ★ AND A REALM THAT STATES AN ARTIFACT
        // IS BUILT ON IT ALONE (the far-view ship): until the head at the stated digest is here,
        // nothing is built for it — never the recipe's own relief, which would pop away later.
        let artifact = self.artifacts.get(&realm).map(Arc::clone);
        if let Some(expected) = self.expected.get(&realm)
            && artifact.as_ref().map(|a| a.head.digest) != Some(*expected)
        {
            self.counters.awaiting_artifact += 1;
            if self.awaiting_frame.len() < NAMED_PER_FRAME {
                self.awaiting_frame.push((realm, key, Vec::new()));
            }
            return;
        }
        // ★ AND THE FIELDS ITS PARENTS READ (2026-10-01, the picture gate on the solved ground): a
        // build reads its parents' meshes for the geomorph's targets, and a parent whose field is not
        // whole builds nothing — so a chunk built then morphs every vertex onto the coarser field,
        // or onto nothing where that row is missing too, and keeps it: nothing rebuilds it when the
        // tile lands. MEASURED at the solved ground stand: 997 459 of 36.1 million vertices fell back
        // in the live landing, 69 513 of 32.5 million with every part held (`examples/fallback_probe`).
        // A parent always stands inside the coarser ring, so its tiles lie within the reach.
        let reads = std::iter::once(key).chain(parent_keys(body, key));
        let waiting: Vec<ChunkKey> = reads
            .filter(|k| field_of(body, artifact.as_deref(), *k).is_none())
            .collect();
        if !waiting.is_empty() {
            self.counters.awaiting_artifact += 1;
            // `field_of` refuses only where the realm holds an artifact AND the body a lattice, so
            // the pair is here; read as an iterator of one, as the refusal below reads it. Each
            // tile is named once, whichever of the chunk and its parents waits on it.
            let missing: BTreeSet<(u8, u32, u32)> = artifact
                .as_deref()
                .zip(body.macro_lattice())
                .into_iter()
                .flat_map(|(a, lattice)| {
                    waiting
                        .iter()
                        .flat_map(|k| a.missing_tiles(&lattice, *k))
                        .collect::<Vec<_>>()
                })
                .collect();
            for (f, tx, ty) in &missing {
                *self.missing_hist.entry((realm, *f, *tx, *ty)).or_insert(0) += 1;
            }
            if self.awaiting_frame.len() < NAMED_PER_FRAME {
                // ★ THE REFUSAL NAMES THE TILES the stencils still wait for — the chunk's own and its
                // parents'. `field_of` refuses ONLY when the realm holds an artifact AND the body
                // holds a macro lattice, so both are here. Example: the home moon's chunk at rung 0
                // names the artifact tiles under it.
                self.awaiting_frame
                    .push((realm, key, missing.into_iter().collect()));
            }
            return;
        }
        // ★ A CHUNK WHOSE FINE TILES HAVE NOT LANDED IS BUILT ON THE ROUGH VIEW (ruling B86 item 7): its field, its
        // parents' and its morph's are the one ground under the fine ground; it is built again when they land.
        let artifact = artifact.map(|a| build_view(&a, body, key));
        // (The two counts by their fields: `body` holds the lane's bodies borrowed.)
        self.changes += 1;
        *self.realm_changes.entry(realm).or_insert(0) += 1;
        withdraw_thinning(
            &mut self.thinning,
            &mut self.upgrading,
            &mut self.pending,
            self.workers.as_mut(),
        );
        self.pending.insert((realm, key), priority);
        if crate::speed_lead::on_path_class(priority) {
            self.asked_at.insert((realm, key), self.clock_s);
        }
        *self.held.entry(realm).or_insert(0) += 1;
        self.counters.submitted += 1;
        self.workers.submit(ChunkJob {
            realm,
            body: Arc::clone(body),
            key,
            parents: Arc::clone(&self.parents),
            priority,
            artifact,
            thin: false,
            snow: None,
            season: self.season_step(realm),
            before: self
                .old_ground
                .get(&(realm, key))
                .copied()
                .filter(|_| crate::arrival::rebuild_ramp_on()),
        });
    }

    /// ★ WHETHER A CHUNK MAY BE BUILT AGAIN ON A FINER GROUND (ruling B86 item 7; ruling B95; WITH ITS SEA, slice S1): not
    /// building again
    /// already, and either resident on the rough ground with every 128 m tile it and its parents read here now (it is
    /// built again on the 128 m ground, or on the 16 m ground where that is here too), or resident on the 128 m ground
    /// under the 16 m level with every 16 m tile here now. So the login's loading screen, which waits for the rough
    /// chunks alone, never waits for a 16 m tile.
    #[must_use]
    pub fn upgradable(&self, realm: RealmId, key: ChunkKey) -> bool {
        let rough = self.rough.contains(&(realm, key));
        let coarse = self.coarse.contains(&(realm, key));
        let dry = self.dry.contains(&(realm, key));
        let far = self.far.contains(&(realm, key));
        let thin = self.unthinned.contains(&(realm, key));
        let canopy = self.canopy.get(&(realm, key));
        if !(rough | coarse | dry | far | thin | canopy.is_some())
            | self.upgrading.contains(&(realm, key))
        {
            return false;
        }
        // ★ A PIECE WAITING ONLY TO BE THINNED (ruling B127) goes while fewer than [`THINNING_IN_FLIGHT`] build.
        if !(rough | coarse | dry | far | canopy.is_some()) {
            return crate::thin::enabled()
                & self.thinning_allowed()
                & (self.thinning.len() < THINNING_IN_FLIGHT);
        }
        let (Some(body), Some(artifact)) = (self.bodies.get(&realm), self.artifacts.get(&realm))
        else {
            return false;
        };
        // ★ A PIECE WAITING ONLY FOR ITS CANOPY PLANES (ruling B379) goes once they are made (each one not made asked of the builder
        // ahead again); a piece waiting for its ground too goes with its ground, and waits again if a plane is still missing then.
        if let Some(tiles) = canopy.filter(|_| !(rough | coarse | dry | far)) {
            return crate::ecotone::planes_ready(realm, artifact, tiles);
        }
        // ★ A DRY CHUNK (slice S1) waits for its realm's coast mask, its wind (B109) and its season (B157); a dry chunk on the
        // finished ground needs nothing more.
        if dry
            & !(artifact.coast_held()
                & artifact.wind_held()
                & !waits_for_season(artifact, self.season_step(realm)))
        {
            return false;
        }
        // ★ A FAR PIECE (ruling B116 part 2) waits for its realm's far lakes; once they are folded in it needs nothing more.
        if far & !(rough | coarse | dry) {
            return artifact.far_applied();
        }
        if !(rough | coarse) {
            return true;
        }
        // ★ A ROUGH PIECE WAITS FOR ITS OWN GROUND ALONE (2026-10-23): its key's and its parents' tiles. The finer pieces
        // under it (its detail map's fine level, ruling B124) may stand past the fine ground's reach, whose tiles are
        // never asked for; built again, a piece whose map still starts on a coarser ground is a COARSE piece and waits for
        // them there, never holding the login's screen. MEASURED before: with the faster builders seven pieces at the
        // flights' stand were built before their tiles landed and stayed rough for good, and the screen never went.
        body.macro_lattice().is_some_and(|lattice| {
            let ready = |k: ChunkKey| {
                !artifact.is_rough(&lattice, k) && (rough || !artifact.is_coarse(&lattice, k))
            };
            std::iter::once(key)
                .chain(parent_keys(body, key))
                .all(ready)
                && (rough || crate::detail::finer_keys(body, key).into_iter().all(ready))
        })
    }

    /// Build a rough or coarse chunk again on a finer ground, at `priority`: the one standing stays resident and drawn
    /// until the new one lands in its place. Nothing for a chunk [`ChunkLane::upgradable`] refuses; a chunk found waiting
    /// is asked again only when its realm's artifact changed.
    pub fn upgrade(&mut self, realm: RealmId, key: ChunkKey, priority: u32) {
        let canopy = self.canopy.contains_key(&(realm, key));
        let ground = self.rough.contains(&(realm, key))
            | self.coarse.contains(&(realm, key))
            | self.dry.contains(&(realm, key))
            | self.far.contains(&(realm, key))
            | canopy;
        // ★ ONLY TO BE THINNED (ruling B127): asked below every other class of work, so the builders reach it only when
        // nothing sooner waits.
        let thin = !ground & self.unthinned.contains(&(realm, key));
        if !(ground | thin) {
            return;
        }
        let priority = if thin {
            THINNING_PRIORITY | (priority & !(3u32 << 30))
        } else {
            priority
        };
        // (★ B379: a piece waiting for its canopy planes is asked again when a plane is made, too.)
        let stamp = self.artifacts.get(&realm).map(|a| {
            (
                a.epoch,
                if canopy {
                    crate::ecotone::planes_made()
                } else {
                    0
                },
            )
        });
        if !thin & stamp.is_some() & (self.waiting_at.get(&(realm, key)) == stamp.as_ref()) {
            return;
        }
        if !self.upgradable(realm, key) {
            // A thinning waits for room in the queue, never for new ground: asked again on the next walk.
            if let Some(stamp) = stamp.filter(|_| !thin) {
                self.waiting_at.insert((realm, key), stamp);
            }
            return;
        }
        self.waiting_at.remove(&(realm, key));
        // A finer ground needs the realm's artifact; a thinning builds on whatever ground the piece stood on.
        let Some(body) = self.bodies.get(&realm) else {
            return;
        };
        let artifact = self.artifacts.get(&realm);
        if !thin & artifact.is_none() {
            return;
        }
        if !thin {
            withdraw_thinning(
                &mut self.thinning,
                &mut self.upgrading,
                &mut self.pending,
                self.workers.as_mut(),
            );
        }
        self.changes += 1;
        *self.realm_changes.entry(realm).or_insert(0) += 1;
        self.upgrading.insert((realm, key));
        if thin {
            self.thinning.insert((realm, key));
        }
        self.pending.insert((realm, key), priority);
        self.counters.rough_upgrades += u64::from(!thin);
        self.workers.submit(ChunkJob {
            realm,
            body: Arc::clone(body),
            key,
            parents: Arc::clone(&self.parents),
            priority,
            artifact: artifact.map(|a| build_view(a, body, key)),
            thin,
            snow: self.snow_line(realm),
            season: self.season_step(realm),
            before: self
                .old_ground
                .get(&(realm, key))
                .copied()
                .filter(|_| crate::arrival::rebuild_ramp_on()),
        });
    }

    /// ★ WHETHER ANY RESIDENT CHUNK OF A REALM MAY BE BUILT AGAIN ([`ChunkLane::upgrade`]: one on the rough ground, on the
    /// 128 m ground under the 16 m level, dry before its coast mask, or far before its far lakes) — none, and a walk asks
    /// no chunk of the realm to upgrade (the speed work, 2026-10-21: four lookups for every wanted chunk on every walk,
    /// the walk's largest share once the ground had landed).
    #[must_use]
    pub fn may_upgrade(&self, realm: RealmId) -> bool {
        // The least key: the first face, rung nought, the least coordinates — so the range starts at the realm's first.
        let first = ChunkKey {
            face: vd_seed::bend::Face::PosX,
            rung: 0,
            x: i32::MIN,
            y: i32::MIN,
            z: i32::MIN,
        };
        let of_realm = |set: &BTreeSet<(RealmId, ChunkKey)>| {
            set.range((realm, first)..)
                .next()
                .is_some_and(|(r, _)| *r == realm)
        };
        of_realm(&self.rough)
            | of_realm(&self.coarse)
            | of_realm(&self.dry)
            | of_realm(&self.far)
            | self.waits_for_planes(realm)
            | (crate::thin::enabled() & self.thinning_allowed() & of_realm(&self.unthinned))
    }

    /// ★ WHETHER A RESIDENT PIECE OF A REALM WAITS FOR ITS CANOPY PLANES (ruling B379) — a range lookup, never a scan.
    fn waits_for_planes(&self, realm: RealmId) -> bool {
        let first = ChunkKey {
            face: vd_seed::bend::Face::PosX,
            rung: 0,
            x: i32::MIN,
            y: i32::MIN,
            z: i32::MIN,
        };
        self.canopy
            .range((realm, first)..)
            .next()
            .is_some_and(|((r, _), _)| *r == realm)
    }

    /// ★ THE RESIDENT PIECES OF A REALM WAITING FOR THEIR CANOPY PLANES (ruling B379), for the dev state.
    #[must_use]
    pub fn canopy_waiting(&self, realm: RealmId) -> usize {
        self.canopy.keys().filter(|(r, _)| *r == realm).count()
    }

    /// ★ WHETHER THE BUILDERS ARE IDLE (ruling B127): nothing waits in their queue but thinnings — at rest, on a walk; never
    /// while a flight asks for ground.
    fn thinning_allowed(&self) -> bool {
        self.pending.len() == self.thinning.len()
    }

    /// How many resident chunks of a realm stand on the rough ground.
    #[must_use]
    pub fn rough_resident(&self, realm: RealmId) -> usize {
        self.rough.iter().filter(|(r, _)| *r == realm).count()
    }

    /// ★ THE RESIDENT CHUNKS ON THE 128 m GROUND UNDER THE 16 m LEVEL, by rung (the stamp's `coarse_per_rung`).
    #[must_use]
    pub fn coarse_per_rung(&self, realm: RealmId) -> Vec<(u8, u64)> {
        let mut counts: BTreeMap<u8, u64> = BTreeMap::new();
        for (_, key) in self.coarse.iter().filter(|(r, _)| *r == realm) {
            *counts.entry(key.rung).or_insert(0) += 1;
        }
        counts.into_iter().collect()
    }

    /// Whether a resident chunk stands on the rough ground (built while one of its fine tiles had not landed).
    #[must_use]
    pub fn is_rough(&self, realm: RealmId, key: ChunkKey) -> bool {
        self.rough.contains(&(realm, key))
    }

    /// Harvest up to `max` finished chunks. A chunk released while it was building is dropped
    /// here, never handed out.
    pub fn poll(&mut self, max: usize) -> Vec<ChunkReady> {
        self.poll_within(max, u64::MAX)
    }

    /// THE HARVEST WITHIN A BYTE BUDGET (ruling V15 item 2): finished chunks one at a time until
    /// `max` of them or until their upload bytes reach `budget_bytes` — a frame of small far
    /// chunks takes more of them, a frame of large near ones fewer, so no frame hitches on a bad
    /// mix. The first chunk always comes, whatever its size. The harvest counts as FULL when
    /// either bound stopped it.
    pub fn poll_within(&mut self, max: usize, budget_bytes: u64) -> Vec<ChunkReady> {
        // ★ A CANOPY PLANE MADE (ruling B379) asks the walk again of every realm with a piece waiting for one.
        let made = crate::ecotone::planes_made();
        if made != self.planes_seen {
            self.planes_seen = made;
            let waiting: Vec<RealmId> = self
                .bodies
                .keys()
                .copied()
                .filter(|r| self.waits_for_planes(*r))
                .collect();
            for realm in waiting {
                self.changed(realm, 1);
            }
        }
        let mut out = Vec::new();
        let mut bytes = 0u64;
        while out.len() < max && bytes < budget_bytes {
            let before = out.len();
            self.workers.drain(&mut out, 1);
            if out.len() == before {
                break;
            }
            bytes += out[before].geometry.upload_bytes();
        }
        self.counters.harvest_full +=
            u64::from((max > 0) & ((out.len() == max) | (bytes >= budget_bytes)));
        for ready in &out {
            self.changed(ready.realm, 1);
        }
        let polled = out.len();
        out.retain(|ready| {
            self.pending
                .remove(&(ready.realm, ready.geometry.key))
                .is_some()
        });
        self.counters.discarded += (polled - out.len()) as u64;
        // ★ A STALE BUILD IS REFUSED: built on another artifact than the realm's now (the recipe's
        // relief before the head, or an older head). Its pending entry is gone with the retain
        // above, so the next request submits it again, on the field.
        let stale = |lane: &ChunkLane, ready: &ChunkReady| {
            ready.geometry.built_on != lane.artifacts.get(&ready.realm).map(|a| a.stamp())
        };
        let mut kept = Vec::with_capacity(out.len());
        for ready in out {
            // An upgrade's chunk is resident already: it is counted held once, before and after.
            let upgrade = self.upgrading.remove(&(ready.realm, ready.geometry.key));
            if stale(self, &ready) {
                self.counters.stale_builds += 1;
                if !upgrade {
                    let left = self.held.entry(ready.realm).or_insert(1);
                    *left -= 1;
                }
                continue;
            }
            kept.push(ready);
        }
        let out = kept;
        // ★ THE LAND LATENCY (ruling B380): each piece asked at the path's class and landed now, from its stamp (a stale
        // build carries no reading: the request that builds it again on the field stamps it again).
        let clock_s = self.clock_s;
        let landed: Vec<f64> = out
            .iter()
            .filter_map(|ready| {
                self.asked_at
                    .remove(&(ready.realm, ready.geometry.key))
                    .map(|at| clock_s - at)
            })
            .collect();
        self.latency.note(clock_s, &landed, self.latency_window_s);
        for ready in &out {
            self.resident.insert((ready.realm, ready.geometry.key));
            if ready.geometry.rough {
                self.counters.rough_builds += 1;
                self.rough.insert((ready.realm, ready.geometry.key));
            } else {
                self.rough.remove(&(ready.realm, ready.geometry.key));
            }
            if ready.geometry.coarse {
                self.coarse.insert((ready.realm, ready.geometry.key));
            } else {
                self.coarse.remove(&(ready.realm, ready.geometry.key));
            }
            match ready.geometry.own_ground {
                Some(old) => self
                    .old_ground
                    .insert((ready.realm, ready.geometry.key), old),
                None => self.old_ground.remove(&(ready.realm, ready.geometry.key)),
            };
            if ready.geometry.dry {
                self.dry.insert((ready.realm, ready.geometry.key));
            } else {
                self.dry.remove(&(ready.realm, ready.geometry.key));
            }
            if ready.geometry.far {
                self.far.insert((ready.realm, ready.geometry.key));
            } else {
                self.far.remove(&(ready.realm, ready.geometry.key));
            }
            if ready.geometry.canopy_wait.is_empty() {
                self.canopy.remove(&(ready.realm, ready.geometry.key));
            } else {
                self.canopy.insert(
                    (ready.realm, ready.geometry.key),
                    ready.geometry.canopy_wait.clone(),
                );
            }
            self.thinning.remove(&(ready.realm, ready.geometry.key));
            if ready.geometry.thinned {
                self.unthinned.remove(&(ready.realm, ready.geometry.key));
            } else {
                self.unthinned.insert((ready.realm, ready.geometry.key));
            }
            self.waiting_at.remove(&(ready.realm, ready.geometry.key));
            // A piece is empty when it draws nothing: under the water's own surface (`crate::top`) a piece of open water
            // holds the water's triangles and no ground's.
            if ready.geometry.triangles.is_empty() & ready.geometry.sea.triangles.is_empty() {
                self.counters.empty_chunks += 1;
                self.empty_resident.insert(
                    (ready.realm, ready.geometry.key),
                    ready.geometry.field_level,
                );
                if self.empty_frame.len() < NAMED_PER_FRAME {
                    self.empty_frame.push((
                        ready.realm,
                        ready.geometry.key,
                        ready.geometry.field_level,
                    ));
                }
            }
        }
        self.counters.harvested += out.len() as u64;
        out
    }

    /// Drop a chunk: resident or still building (withdrawn from the workers). A lookup per realm,
    /// never a scan of every chunk held (SL9).
    pub fn release(&mut self, realm: RealmId, key: ChunkKey) {
        let was_resident = self.resident.remove(&(realm, key));
        self.empty_resident.remove(&(realm, key));
        self.rough.remove(&(realm, key));
        self.coarse.remove(&(realm, key));
        self.old_ground.remove(&(realm, key));
        self.dry.remove(&(realm, key));
        self.far.remove(&(realm, key));
        self.canopy.remove(&(realm, key));
        self.unthinned.remove(&(realm, key));
        self.thinning.remove(&(realm, key));
        self.upgrading.remove(&(realm, key));
        self.waiting_at.remove(&(realm, key));
        self.asked_at.remove(&(realm, key));
        let was_pending = self.pending.remove(&(realm, key)).is_some();
        if was_pending {
            self.workers.cancel(realm, key);
        }
        self.changed(realm, u64::from(was_resident | was_pending));
        if was_resident | was_pending {
            let left = self.held.entry(realm).or_insert(1);
            *left -= 1;
            if *left == 0 {
                self.held.remove(&realm);
            }
        }
    }

    /// Every chunk still building, with its realm — what the engine walks to withdraw the ones no
    /// longer wanted (the refuter's finding: only DRAWN chunks were released, so a moving eye left
    /// every stale job in the workers' queue and `pending` never drained).
    #[must_use]
    pub fn pending_all(&self) -> Vec<(RealmId, ChunkKey)> {
        self.pending.keys().copied().collect()
    }

    /// The chunks the lane holds for a realm.
    #[must_use]
    pub fn resident(&self, realm: RealmId) -> Vec<ChunkKey> {
        self.resident
            .iter()
            .filter(|(r, _)| *r == realm)
            .map(|(_, k)| *k)
            .collect()
    }
}

/// A body-frame position from a delivered row's placement and facing and the delivered eye, all
/// in the origin frame: `Fᵀ · (eye − centre)`. Display arithmetic on delivered data — no pose and no
/// velocity is derived (SL10 clause 7).
#[must_use]
pub fn body_frame_point(eye_m: [f64; 3], centre_m: [f64; 3], facing_xyzw: [f64; 4]) -> [f64; 3] {
    let q = vd_core::glam::DQuat::from_xyzw(
        facing_xyzw[0],
        facing_xyzw[1],
        facing_xyzw[2],
        facing_xyzw[3],
    )
    .normalize();
    let p = q.inverse()
        * vd_core::glam::DVec3::new(
            eye_m[0] - centre_m[0],
            eye_m[1] - centre_m[1],
            eye_m[2] - centre_m[2],
        );
    [p.x, p.y, p.z]
}

/// THE EYE'S GROUND TRUTH (8p, ruling V14 D8-7): the DRAWN ground under a body-frame point
/// ([`drawn_surface_m`]), the point's height over it, and the biome there. The stamp on every judged
/// picture states these, and the picture gate recomputes them from the state file — two readings of
/// one recipe that must agree (M8-4). The surface is read at rung 0, the true shape; a drawn rung
/// stands within its own bound of it. `None` at the body's centre (no direction) or for a non-finite
/// point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EyeSurface {
    /// The drawn ground's radius along the point's direction, in metres.
    pub surface_m: f64,
    /// The point's height over that surface, in metres (negative underground).
    pub altitude_m: f64,
    /// The biome of the column under the point.
    pub biome: vd_terrain::strata::Biome,
}

/// A finite length greater than zero — one expression, so a NaN reads as "no", never as a branch.
fn positive(x: f64) -> bool {
    x.partial_cmp(&0.0) == Some(std::cmp::Ordering::Greater)
}

/// ★ THE GROUND THE CHUNKS DRAW, under a direction, at rung 0 (2026-09-24, the believability arc's
/// reference stand): the eye stood 400 m over the solved ground while the ladder, the stamp and the
/// ruler all measured it 7 054 m over the recipe's OWN relief — the relief the artifact replaced —
/// so the ladder drew the ground under the eye at rung 3 instead of rung 0 and stated a horizon
/// four times too far. The ladder's descent and probe and the eye's ground truth read this:
/// [`drawn_field_m`] at rung 0, the ground. No water is drawn (ruling B22), so the eye over a sea
/// reads the sea floor. Example: a hull 20 m over the belt's sea reads about 6.9 km of height, and
/// the ladder draws the dry floor under it at the rung that height asks for.
///
/// A realm that states an artifact draws NOTHING until a field answers (the lane waits for the head
/// and refuses a build whose field is not here). For that window this answers the recipe's own relief
/// as a STAND-IN, so the ladder still wants a band and never releases the realm's chunks; the ruler
/// asks [`drawn_field_m`] itself and plants no ball on ground nobody draws.
#[must_use]
pub fn drawn_surface_m(
    body: &BodyDefinition,
    artifact: Option<&ArtifactCache>,
    dir: [f64; 3],
) -> f64 {
    drawn_field_m(body, artifact, dir, 0)
        .unwrap_or_else(|| vd_terrain::height::height_m(body, dir, 0))
}

/// ★ THE SURFACE DRAWN AT A RUNG, along a direction (2026-09-24): with no artifact (or a body with no
/// macro lattice) the recipe's own relief at the rung, which is what such a realm's chunks draw; with
/// one, the field that rung reads, else the finest whole pyramid level the cache holds, each through
/// [`vd_terrain::height::height_field_m`] — the ground the chunks draw, also under a sea (ruling B22:
/// no water is drawn). `None` where the realm states an artifact and no field it holds answers:
/// nothing is drawn there yet.
#[must_use]
pub fn drawn_field_m(
    body: &BodyDefinition,
    artifact: Option<&ArtifactCache>,
    dir: [f64; 3],
    rung: u8,
) -> Option<f64> {
    let recipe = || Some(vd_terrain::height::height_m(body, dir, rung));
    let Some(artifact) = artifact else {
        return recipe();
    };
    let Some(lattice) = body.macro_lattice() else {
        return recipe();
    };
    let drawn = |field: &dyn ZField| vd_terrain::height::height_field_m(body, field, dir, rung);
    artifact
        .field_at_rung(&lattice, rung)
        .and_then(|field| drawn(&*field))
        .or_else(|| {
            (1..=artifact.head.levels)
                .filter_map(|k| artifact.level(k))
                .find_map(|level| drawn(&**level))
        })
}

/// ★ THE DRAWN GROUND BETWEEN ITS CELLS (2026-12-01, the owner: "Is it me or the grass growing in rows?"): [`drawn_field_m`]
/// answers one height a rung-0 cell (the fine level's curve at the cell), a staircase the drawn mesh does not have — the mesh
/// runs between the cells' heights. A plant or a rock stood on the staircase floats or sinks by up to half a cell's rise
/// against the ground seen (half a metre on a 42° slope), and seen at a slant each row of cells gathers its objects into one
/// band: rows. This reads the four cells round `dir` at their centres and blends them by the place between them, as the
/// mesh draws it; `None` where any of the four is not drawn.
#[must_use]
pub fn drawn_between_m(
    body: &BodyDefinition,
    artifact: Option<&ArtifactCache>,
    dir: [f64; 3],
) -> Option<f64> {
    let face = vd_seed::bend::face_of(dir);
    let (t, s) = vd_seed::bend::face_coords(face, dir);
    let n0 = f64::from(body.ladder().cells_per_edge(0));
    let (cu, cv) = (
        (vd_seed::bend::unbend(t) + 1.0) / 2.0 * n0 - 0.5,
        (vd_seed::bend::unbend(s) + 1.0) / 2.0 * n0 - 0.5,
    );
    let (i, j) = (
        cu.floor().clamp(0.0, n0 - 2.0),
        cv.floor().clamp(0.0, n0 - 2.0),
    );
    let (a, b) = ((cu - i).clamp(0.0, 1.0), (cv - j).clamp(0.0, 1.0));
    let at = |di: f64, dj: f64| {
        let d = vd_seed::bend::direction(
            face,
            (i + di + 0.5) / n0 * 2.0 - 1.0,
            (j + dj + 0.5) / n0 * 2.0 - 1.0,
        );
        drawn_field_m(body, artifact, d, 0)
    };
    Some(
        at(0.0, 0.0)? * (1.0 - a) * (1.0 - b)
            + at(1.0, 0.0)? * a * (1.0 - b)
            + at(0.0, 1.0)? * (1.0 - a) * b
            + at(1.0, 1.0)? * a * b,
    )
}

#[must_use]
pub fn eye_surface(
    body: &BodyDefinition,
    artifact: Option<&ArtifactCache>,
    point_m: [f64; 3],
) -> Option<EyeSurface> {
    let len = (point_m[0] * point_m[0] + point_m[1] * point_m[1] + point_m[2] * point_m[2]).sqrt();
    if !positive(len) {
        return None;
    }
    let dir = [point_m[0] / len, point_m[1] / len, point_m[2] / len];
    let surface = drawn_surface_m(body, artifact, dir);
    Some(EyeSurface {
        surface_m: surface,
        altitude_m: len - surface,
        biome: vd_terrain::height::biome_at(body, dir, surface),
    })
}

/// THE RULER'S ANGULAR SIZE (8p, ruling V14 D8-7): the ball's radius over its distance from the eye,
/// `tan(2°)` (pinned by a test). A subject that subtends the same angle at every stand is readable
/// in every picture — MEASURED: on the ground a 1 m ball 29 m off, from 60 km up an 8.7 km ball
/// 245 km off — and the stamp states both numbers, so the owner reads the scale off the ball and
/// the gate reads the projection off its pixels. The two bytes of the probe saturate at 65 535
/// cells; a ball farther than that at its rung reads as 65 535, and the gate's distance check
/// would say so.
pub const RULER_TAN_HALF_ANGLE: f64 = 0.034_920_769_491_747_67;

/// The ruler: a ball of known size hovering over the recipe's surface where the eye's centre ray
/// meets it, in the body's frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ruler {
    /// The ball's centre in the body's frame, in metres: the hit point lifted by TWO radii along
    /// the radial, so the ball hovers one radius clear of the ground. A ball resting on a slope has
    /// its uphill side cut off by the ground, and a gate that measures its disc would then measure
    /// the slope; a ball clear of the ground is the whole disc, and its shadow still falls on the
    /// ground under it, which is the orienter.
    pub centre_m: [f64; 3],
    /// The ball's radius, in metres.
    pub radius_m: f64,
    /// The ball's centre's distance from the eye, in metres.
    pub distance_m: f64,
}

/// Bisection steps refining the hit between the last sample above the surface and the first below:
/// twelve halve one cell to a four-thousandth of it.
const RULER_REFINE_STEPS: u32 = 12;
/// THE MARCH'S OWN REACH, in cells of its rung: a ray that has met no ground within this many cells
/// plants no ball. The reach a caller states is the ladder's, hundreds of kilometres; at one metre
/// a cell that is a half-million-step march on the render thread for a ray that points at the sky
/// (the refuter's finding). Four thousand cells is 4 km on the ground and 17 000 km at the top
/// rung — every stand's ray meets ground well inside it, and a ray that does not gets no ruler.
pub const RULER_MAX_CELLS: f64 = 4096.0;

/// Where the centre ray from `eye_m` along `forward` meets the DRAWN surface AT THE DRAWN RUNG
/// ([`drawn_field_m`]: the artifact's field at that rung, else its finest level held; the recipe's own
/// relief only for a realm with no artifact) — so the ball rests on the drawn ground, not on a finer
/// shape it is not standing on, never under the solved ground the artifact put in the recipe's place,
/// and nowhere a realm draws nothing yet — marched one cell at a time out to `reach_m` and refined by
/// bisection. `None` when the ray leaves without
/// touching ground within reach (an eye looking at the sky), for a rung the ladder lacks, or for a
/// degenerate eye or direction. The ball's radius is the HIT's distance along the ray times
/// [`RULER_TAN_HALF_ANGLE`], never smaller than half a cell.
#[must_use]
pub fn ruler_on_surface(
    body: &BodyDefinition,
    artifact: Option<&ArtifactCache>,
    eye_m: [f64; 3],
    forward: [f64; 3],
    rung: u8,
    reach_m: f64,
) -> Option<Ruler> {
    let eye = vd_core::glam::DVec3::from_array(eye_m);
    let fwd = vd_core::glam::DVec3::from_array(forward).normalize_or_zero();
    if rung >= body.ladder().rungs || !positive(eye.length()) || !positive(fwd.length()) {
        return None;
    }
    let cell = f64::from(vd_seed::ladder::cell_m(rung));
    let reach_m = reach_m.min(cell * RULER_MAX_CELLS);
    let below = |t: f64| -> bool {
        let p = eye + fwd * t;
        let len = p.length();
        let dir = [p.x / len, p.y / len, p.z / len];
        drawn_field_m(body, artifact, dir, rung).is_some_and(|h| len <= h)
    };
    // An eye at or under the drawn surface plants nothing: the bracket would close on the eye and
    // the ball would stand at the nose (the refuter's finding 7). The stamp's altitude says why.
    if below(0.0) {
        return None;
    }
    // March: the first sample at or under the surface ends it.
    let mut above = 0.0_f64;
    let mut t = cell;
    while t <= reach_m && !below(t) {
        above = t;
        t += cell;
    }
    if t > reach_m {
        return None;
    }
    let mut lo = above;
    let mut hi = t;
    let mut n = 0;
    while n < RULER_REFINE_STEPS {
        let mid = f64::midpoint(lo, hi);
        // Branchless halving: the reading picks the side as a weight, so no arm depends on where
        // the seed happens to put the crossing (HR5 — a recipe change could not redden this).
        let under = f64::from(u8::from(below(mid)));
        hi += (mid - hi) * under;
        lo += (mid - lo) * (1.0 - under);
        n += 1;
    }
    let hit = eye + fwd * hi;
    let radial = hit.normalize_or_zero();
    let radius_m = (hi * RULER_TAN_HALF_ANGLE).max(cell * 0.5);
    let centre = hit + radial * (2.0 * radius_m);
    Some(Ruler {
        centre_m: centre.to_array(),
        radius_m,
        distance_m: (centre - eye).length(),
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// ★ A VERTEX'S QUARTER is the half of its chunk's cells it stands in along each face axis: the finer column over it.
    #[test]
    fn a_vertex_stands_over_the_quarter_of_its_half_cells() {
        let half = (CHUNK_EDGE as i16 / 2) * vd_terrain::VERTEX_QUANTUM as i16;
        assert_eq!(vertex_quarter([0, 0, 5]), 0);
        assert_eq!(vertex_quarter([half - 1, half - 1, 0]), 0);
        assert_eq!(vertex_quarter([half, 0, 0]), 1);
        assert_eq!(vertex_quarter([0, half, -3]), 2);
        assert_eq!(vertex_quarter([half, half, 0]), 3);
    }
    use vd_terrain::lattice::sample_box;

    /// The drawn ground's range of a home-moon artifact, as its head states it (ruling B55).
    fn drawn_of(artifact: &vd_terrain::artifact::Artifact) -> (i32, i32) {
        artifact.drawn_range_m(
            &vd_terrain::home::home_moon()
                .macro_lattice()
                .expect("a lattice"),
        )
    }
    use vd_seed::bend::Face;
    use vd_terrain::digest::surface_chunk_z;
    use vd_terrain::home::{HOME_PLANET_RADIUS_BITS, HOME_PLANET_SEED, home_planet};

    fn planet() -> RealmId {
        RealmId::Planet(HOME_PLANET_SEED)
    }

    /// The home planet's charter as its own realm states it: the words the census draws, and
    /// ABSENCE for the words a later stage draws.
    ///
    /// ★ THE TWO RELIEF WORDS ARE THE HOME PLANET'S OWN (slice 8b stage 3), because the lane now
    /// BUILDS THE BODY FROM THEM. They were the design's hand figures (9 821 and 5 514) while
    /// nobody read them; the moment the relief law read them the fixture's body stopped being the
    /// home planet, which is the measurement that says the charter reaches the shape.
    fn charter() -> vd_core::look::BodyCharter {
        vd_core::look::BodyCharter {
            gravity_mm_s2: vd_terrain::home::HOME_PLANET_GRAVITY_MM_S2,
            bulk_density_kgm3: vd_terrain::home::HOME_PLANET_BULK_DENSITY_KGM3,
            escape_velocity_mps: 11_190,
            insolation_q12: 3_065,
            t_eq_mk: 236_795,
            t_surface_mk: None,
            bond_albedo_q12: 1_228,
            mu_q8: Some(7_168),
            scale_height_m: Some(7_161),
            p_surf_pa: None,
            tau_vis_q12: None,
            tau_ir_q12: None,
            day_s: None,
            obliquity_cos_q1024: None,
            water_km3: None,
            sea_offset_mm: None,
            elastic_thickness_m: None,
            ecc_q16: 1_130,
            year_s: 34_766_100,
            flags: vd_core::look::CHARTER_FLAG_HAS_AIR | vd_core::look::CHARTER_FLAG_SOLID_SURFACE,
            gm_m3_s2: 398_600_441_800_000,
        }
    }

    fn surface(generator: u64) -> SurfaceStmt {
        SurfaceStmt {
            frame: FrameRef::PlanetCentered {
                planet_seed: HOME_PLANET_SEED,
            },
            generator,
        }
    }

    fn look() -> Boundary {
        Boundary::Shell {
            r: f64::from_bits(HOME_PLANET_RADIUS_BITS),
        }
    }

    fn lane() -> ChunkLane {
        ChunkLane::new(Box::new(InlineWorkers::default()), 77)
    }

    /// ★ A REALM MAY UPGRADE WHILE ONE OF ITS RESIDENT CHUNKS IS ROUGH, COARSE, DRY OR FAR ([`ChunkLane::may_upgrade`]) —
    /// and only its own: another realm's chunk, at a lower or a higher realm in the sets' order, never answers for it.
    ///
    /// **Example.** The pilot has landed and every piece stands on the finished ground: the walk asks none to be built
    /// again; one piece built while its coast mask was on its way stands dry, and the walk asks again.
    /// ★ A PIECE LANDS UNTHINNED AND IS BUILT AGAIN THINNED (ruling B127): its first build is the plain one; the lane then
    /// holds it as upgradable, asks its rebuild at the thinning class, and the thinned piece, with fewer vertices, is
    /// asked for nothing more.
    #[test]
    fn an_unthinned_piece_is_built_again_thinned_at_the_lowest_class() {
        let mut lane = lane();
        lane.state_surface(planet(), &surface(77), Some(&charter()), &look());
        let key = surface_key(&home_planet(), 4, 300, 700);
        lane.request(planet(), key, 0);
        let first = lane.poll(8);
        assert_eq!(first.len(), 1);
        assert!(!first[0].geometry.thinned, "a first build lands unthinned");
        assert!(lane.may_upgrade(planet()), "an unthinned piece waits");
        lane.upgrade(planet(), key, 5);
        assert_eq!(
            lane.pending.get(&(planet(), key)),
            Some(&(THINNING_PRIORITY | 5))
        );
        assert_eq!(lane.thinning.len(), 1);
        let again = lane.poll(8);
        assert_eq!(again.len(), 1);
        assert!(again[0].geometry.thinned);
        assert!(
            again[0].geometry.vertices.len() < first[0].geometry.vertices.len(),
            "{} against {}",
            again[0].geometry.vertices.len(),
            first[0].geometry.vertices.len()
        );
        assert!(
            !lane.may_upgrade(planet()),
            "a thinned piece waits for nothing"
        );
        assert!(lane.thinning.is_empty());
        // ★ ONLY WHILE THE BUILDERS ARE IDLE: a thinning waiting when ground is asked for is taken back, and none is asked
        // while anything else waits.
        lane.unthinned.insert((planet(), key));
        lane.upgrade(planet(), key, 5);
        assert_eq!(lane.thinning.len(), 1);
        let other = ChunkKey {
            x: key.x + 1,
            ..key
        };
        lane.request(planet(), other, 0);
        assert!(
            lane.thinning.is_empty(),
            "taken back for the ground the view needs"
        );
        assert!(!lane.pending.contains_key(&(planet(), key)));
        assert!(!lane.may_upgrade(planet()), "the builders are not idle");
        assert!(!lane.upgradable(planet(), key));
        let landed = lane.poll(8);
        assert!(
            landed.iter().all(|r| r.geometry.key == other),
            "the withdrawn thinning is discarded"
        );
        assert!(lane.may_upgrade(planet()), "idle again");
        // Released while thinning: nothing stays in the sets.
        lane.upgrade(planet(), key, 5);
        lane.release(planet(), key);
        assert!(lane.thinning.is_empty());
        assert!(!lane.unthinned.contains(&(planet(), key)));
    }

    /// ★ A SEASON READ FREES THE REALM'S WAITING PIECES (ruling B157): a dry piece found waiting at its artifact's epoch is
    /// asked again once its realm's season is read, though the artifact did not change; another realm's marks stay, and a
    /// season that only steps on frees nothing.
    ///
    /// **Example.** From orbit the sea's pieces are built before the drawn sky gives the season and wait dry; the season is
    /// read a few frames later and each is built again with its sea.
    #[test]
    fn a_season_read_frees_the_realms_waiting_pieces() {
        let home = RealmId::Planet(HOME_PLANET_SEED);
        let other = RealmId::Planet(0);
        let key = surface_key(&home_planet(), 4, 300, 700);
        let mut lane = lane();
        lane.waiting_at.insert((home, key), (3, 0));
        lane.waiting_at.insert((other, key), (3, 0));
        let changes = lane.changes;
        lane.set_season_step(home, Some(17));
        assert_eq!(lane.waiting_at.get(&(home, key)), None, "asked again");
        assert_eq!(lane.waiting_at.get(&(other, key)), Some(&(3, 0)));
        assert_eq!(lane.changes, changes + 1, "the walk runs again");
        lane.waiting_at.insert((home, key), (3, 0));
        lane.set_season_step(home, Some(18));
        assert_eq!(
            lane.waiting_at.get(&(home, key)),
            Some(&(3, 0)),
            "a step on"
        );
        assert_eq!(lane.changes, changes + 1);
        lane.set_season_step(home, None);
        assert_eq!(lane.waiting_at.get(&(home, key)), None, "forgotten");
        assert_eq!(lane.season_step(home), None);
    }

    /// ★ A PIECE WAITING FOR ITS CANOPY PLANES IS BUILT AGAIN ONCE THEY ARE MADE (ruling B379): harvested with a wait, the lane
    /// holds it and the realm may upgrade; with no ground it waits; on a ground whose 16 m book holds the tile and no plane is
    /// made it waits, marked at the artifact's epoch and the planes made then, and is asked again when a plane is made (the walk
    /// runs again only while a piece waits); on a ground that no longer holds the tile it is built again; harvested with no
    /// wait, the lane forgets it; released, nothing stays.
    #[test]
    fn a_piece_waiting_for_its_canopy_planes_is_built_again_once_they_are_made() {
        use crate::surface::tests::{six_blocks, tiny_cache, wet_charter};
        use vd_terrain::fine::l1::TileKey;
        /// Workers that build nothing, count the jobs and hand back what the test puts in.
        #[derive(Clone, Default)]
        struct Shared(Arc<std::sync::Mutex<(Vec<ChunkReady>, u64)>>);
        impl ChunkWorkers for Shared {
            fn submit(&mut self, _job: ChunkJob) {
                self.0.lock().expect("the queue").1 += 1;
            }
            fn drain(&mut self, out: &mut Vec<ChunkReady>, max: usize) {
                let mut q = self.0.lock().expect("the queue");
                let n = q.0.len().min(max);
                out.extend(q.0.drain(..n));
            }
            fn cancel(&mut self, _realm: RealmId, _key: ChunkKey) {}
            fn reprioritise(&mut self, _realm: RealmId, _key: ChunkKey, _priority: u32) {}
            fn built(&self) -> BuildCount {
                BuildCount::default()
            }
        }
        let home = RealmId::Planet(HOME_PLANET_SEED);
        let shared = Shared::default();
        let mut lane = ChunkLane::new(Box::new(shared.clone()), 77);
        lane.state_surface(home, &surface(77), Some(&wet_charter()), &look());
        let key = surface_key(&home_planet(), 4, 300, 700);
        let tile = TileKey {
            face: Face::PosX,
            tx: 0,
            ty: 0,
        };
        lane.request(home, key, 5);
        let mut g =
            geometry_with(&home_planet(), None, home, key, &ParentCache::default()).expect("built");
        g.canopy_wait = vec![(vd_terrain::fine::level::FineLevel::L2, tile)];
        shared
            .0
            .lock()
            .expect("the queue")
            .0
            .push(ChunkReady::of(home, g.clone()));
        assert_eq!(lane.poll(8).len(), 1);
        assert_eq!(
            lane.canopy.get(&(home, key)),
            Some(&vec![(vd_terrain::fine::level::FineLevel::L2, tile)])
        );
        assert_eq!(lane.canopy_waiting(home), 1);
        assert!(lane.may_upgrade(home));
        assert!(!lane.upgradable(home, key), "no ground yet");
        // A ground whose 16 m book holds the tile, no plane made for it: it waits, marked.
        let mut book = vd_terrain::fine::read::FineBook::with_side(
            vd_terrain::fine::level::FineLevel::L2,
            2,
            3,
            0,
        )
        .expect("a book");
        assert!(book.insert(tile, vec![vec![400; 64], vec![400; 16], vec![400; 4]]));
        lane.state_artifact(
            home,
            &tiny_cache(home, 0, Some(six_blocks())).with_finer(book),
        );
        assert!(!lane.upgradable(home, key), "the tile held, no plane made");
        let jobs = shared.0.lock().expect("the queue").1;
        lane.upgrade(home, key, 5);
        let epoch = lane.artifact(home).map(|a| a.epoch).expect("a ground");
        assert_eq!(
            lane.waiting_at.get(&(home, key)),
            Some(&(epoch, crate::ecotone::planes_made()))
        );
        assert_eq!(shared.0.lock().expect("the queue").1, jobs, "nothing asked");
        // A plane made: the walk runs again for the realm, and the piece is asked again (still waiting here).
        crate::ecotone::note_plane_made();
        let changes = lane.changes_of(home);
        assert!(lane.poll(8).is_empty());
        assert_eq!(lane.changes_of(home), changes + 1, "the walk runs again");
        lane.upgrade(home, key, 5);
        assert_eq!(
            lane.waiting_at.get(&(home, key)).map(|s| s.1),
            Some(crate::ecotone::planes_made())
        );
        // A ground that no longer holds the tile at its finest level: nothing to wait for — built again.
        lane.state_artifact(home, &tiny_cache(home, 0, Some(six_blocks())));
        assert!(lane.upgradable(home, key));
        lane.upgrade(home, key, 5);
        assert!(lane.upgrading.contains(&(home, key)));
        assert_eq!(
            shared.0.lock().expect("the queue").1,
            jobs + 1,
            "built again"
        );
        // Harvested with no wait: forgotten; a plane made then asks no walk of the realm.
        g.canopy_wait.clear();
        g.built_on = lane.artifact(home).map(|a| a.stamp());
        shared
            .0
            .lock()
            .expect("the queue")
            .0
            .push(ChunkReady::of(home, g));
        assert_eq!(lane.poll(8).len(), 1);
        assert!(!lane.canopy.contains_key(&(home, key)));
        assert!(!lane.waits_for_planes(home));
        crate::ecotone::note_plane_made();
        let changes = lane.changes_of(home);
        assert!(lane.poll(8).is_empty());
        assert_eq!(lane.changes_of(home), changes, "no piece waits");
        lane.canopy.insert(
            (home, key),
            vec![(vd_terrain::fine::level::FineLevel::L2, tile)],
        );
        lane.release(home, key);
        assert_eq!(lane.canopy_waiting(home), 0);
    }

    #[test]
    fn a_realm_may_upgrade_only_while_one_of_its_own_chunks_waits_for_finer_ground() {
        let home = RealmId::Planet(HOME_PLANET_SEED);
        let (low, high) = (RealmId::Planet(0), RealmId::Planet(u64::MAX));
        let key = surface_key(&home_planet(), 4, 300, 700);
        let mut lane = lane();
        assert!(!lane.may_upgrade(home), "nothing resident");
        lane.rough.insert((low, key));
        lane.far.insert((high, key));
        assert!(!lane.may_upgrade(home), "only other realms' chunks wait");
        for set in 0..4 {
            let mut lane = self::lane();
            let sets = [
                &mut lane.rough,
                &mut lane.coarse,
                &mut lane.dry,
                &mut lane.far,
            ];
            sets.into_iter()
                .nth(set)
                .expect("a set")
                .insert((home, key));
            assert!(lane.may_upgrade(home), "set {set}");
        }
    }

    /// ★ THE LANE HOLDS A REALM'S SNOW LINE (ruling B75 item 4) from the moment its artifact is whole, drops it when a
    /// head that is not whole replaces it, and forgets it with the realm; a body with no snow holds none.
    ///
    /// **Example.** The pilot logs in over the home planet: the head lands and no snow is painted; a second later the
    /// pyramid is whole and the line stands; the planet leaves the drawn set and the line goes with it.
    #[test]
    fn the_lane_holds_a_realms_snow_line_once_its_artifact_is_whole() {
        use crate::surface::tests::{six_blocks, tiny_cache, wet_charter};
        let realm = RealmId::Planet(HOME_PLANET_SEED);
        let mut lane = lane();
        lane.state_surface(realm, &surface(77), Some(&wet_charter()), &look());
        lane.state_artifact(realm, &tiny_cache(realm, 0, None));
        assert_eq!(lane.snow_line(realm), None, "the head alone");
        lane.state_artifact(realm, &tiny_cache(realm, 0, Some(six_blocks())));
        assert_eq!(
            lane.snow_line(realm).map(|l| l[3]),
            Some(1.0),
            "the whole artifact"
        );
        lane.state_artifact(realm, &tiny_cache(realm, 1, None));
        assert_eq!(lane.snow_line(realm), None, "a new head, not whole");
        lane.state_artifact(realm, &tiny_cache(realm, 1, Some(six_blocks())));
        assert_eq!(lane.snow_line(realm).map(|l| l[3]), Some(1.0));
        // ★ The substance laws' words ride the same statement: the charter's air and the census's age.
        assert_eq!(
            lane.parents().details().nodes().words(realm),
            Some(vd_terrain::substance::SubstanceWords {
                age_yr: vd_terrain::home::HOME_SYSTEM_AGE_YR,
                ..vd_terrain::substance::SubstanceWords::of(&crate::surface::charter_words(
                    &wet_charter()
                ))
            })
        );
        lane.forget(realm);
        assert_eq!(lane.snow_line(realm), None, "forgotten with the realm");
        assert_eq!(lane.parents().details().nodes().words(realm), None);
        // An artifact for a realm with no charter states no words.
        lane.state_artifact(realm, &tiny_cache(realm, 0, None));
        assert_eq!(lane.parents().details().nodes().words(realm), None);
        // The home planet's own charter states no water: no snow.
        let mut dry = self::lane();
        dry.state_surface(realm, &surface(77), Some(&charter()), &look());
        dry.state_artifact(realm, &tiny_cache(realm, 0, Some(six_blocks())));
        assert_eq!(dry.snow_line(realm), None);
    }

    /// ★ THE SEA FLOOR IS KEPT (2026-09-28, ruling B22; slice S1): a chunk under 20 km of sea built with no artifact (so no
    /// coast mask) keeps every ground triangle and holds no sheet; with a sheet, its deep floor only moves to the end of
    /// the list ([`sea_sheet`]).
    #[test]
    fn a_chunk_under_the_sea_draws_its_floor() {
        let wet = home_planet().with_sea_m(Some(20_000));
        let key = surface_key(&wet, 4, 300, 700);
        let g = geometry_with(&wet, None, planet(), key, &ParentCache::default()).expect("built");
        assert!(
            !g.triangles.is_empty(),
            "the floor under 20 km of sea is drawn"
        );
        assert_eq!((g.sea.clone(), g.dry), (SeaSheet::default(), false));
    }

    /// A cache of the home planet's own lattice whose head announces one coast part; with `mask`, the part is here; with
    /// `wind`, the head announces one wind part, and with its record that part is here (ruling B109).
    fn coast_cache(
        body: &BodyDefinition,
        mask: Option<Vec<u8>>,
        wind: Option<Option<vd_terrain::sea_wind::SeaWind>>,
    ) -> ArtifactCache {
        use crate::artifact_book::ArtifactReceiver;
        use vd_wire::channels::BulkMsg;
        let realm = planet();
        let edge = body.macro_lattice().expect("a lattice").edge;
        let mut rx = ArtifactReceiver::default();
        rx.accept(BulkMsg::ArtifactHead {
            realm,
            world_tag: 9,
            version: vd_terrain::artifact::ARTIFACT_VERSION,
            edge,
            digest: [5, 6],
            tiles_per_edge: 1,
            levels: 0,
            sea_m: body.sea_m().expect("a sea") as i16,
            coast_parts: 1,
            low_m: -100,
            high_m: 100,
            wind_parts: u32::from(wind.is_some()),
            records: false,
        });
        if let Some(bits) = mask {
            rx.accept(BulkMsg::ArtifactCoast {
                realm,
                part: 0,
                parts: 1,
                bits,
            });
        }
        if let Some(record) = wind.flatten() {
            rx.accept(BulkMsg::ArtifactWind {
                realm,
                part: 0,
                parts: 1,
                bytes: record.to_bytes(),
            });
        }
        rx.book().get(realm).cloned().expect("a cache")
    }

    /// A year's trade of one speed, blowing to the west, over the smallest climate grid (two rows of four cells).
    pub(crate) fn even_wind(speed_cms: u16) -> vd_terrain::sea_wind::SeaWind {
        vd_terrain::sea_wind::SeaWind {
            rows: 2,
            east_cms: vec![-(speed_cms as i16); 8],
            north_cms: vec![0; 8],
            speed_cms: vec![speed_cms; 8],
            seasons: 0,
            cover: Vec::new(),
            season_east_cms: Vec::new(),
            season_north_cms: Vec::new(),
            synoptic_m: 0,
            season_base_m: Vec::new(),
            season_spread_m: Vec::new(),
            season_depth_m: Vec::new(),
            season_top_spread_m: Vec::new(),
            season_t_k: Vec::new(),
            season_sun_w_m2: Vec::new(),
            // Each cell's humidity (a record's every cell carries one, version 11).
            rh: vec![0; 8],
            season_rain_share: Vec::new(),
            season_pet_share: Vec::new(),
            season_adiabatic: Vec::new(),
        }
    }

    /// ★ COX & MUNK's SLOPE VARIANCE (ruling B109): the clean surface's floor with no wind, and its rise with the speed.
    #[test]
    fn the_slope_variance_is_cox_and_munks() {
        assert_eq!(cox_munk_slope_var(0.0), 0.003);
        assert_eq!(cox_munk_slope_var(-1.0), 0.003);
        assert_eq!(cox_munk_slope_var(10.0), (0.003 + 0.0512) as f32);
    }

    /// ★ THE WATER'S RADIUS (slice S1, ruling W18's one-step hold): a point under the sea stands at the sea, or one step
    /// over its ground where the ground stands higher; a point over the sea at the sea, or one step under its ground.
    ///
    /// **Example.** A bay's floor 6 m under the sea: its water point at the sea; the beach 2 m over it: its water point at
    /// the sea, under the sand; a vertex the field calls wet 0.1 m over the level: one step over its own ground.
    #[test]
    fn the_water_stands_at_the_sea_and_one_step_off_its_ground() {
        assert_eq!(water_radius_m(true, 100.0, 94.0, 0.5), 100.0);
        assert_eq!(water_radius_m(true, 100.0, 100.1, 0.5), 100.6);
        assert_eq!(water_radius_m(false, 100.0, 102.0, 0.5), 100.0);
        assert_eq!(water_radius_m(false, 100.0, 99.9, 0.5), 99.4);
    }

    /// ★ NO SHEET WHERE NOTHING SAYS SEA (slice S1): a dry body, a body with no artifact, a body with no macro lattice, and
    /// a mask still on its way hold no sheet and keep every triangle; only the last says the chunk is built again.
    ///
    /// **Example.** The home moon holds no sea: no sheet. The home planet's head has landed and its coast mask has not:
    /// the chunk is built dry and marked, and built again when the mask lands.
    #[test]
    fn a_chunk_holds_no_sheet_until_the_sea_and_its_mask_are_here() {
        let key = ChunkKey {
            face: Face::PosZ,
            rung: 4,
            x: 0,
            y: 0,
            z: 0,
        };
        let tris = [[0u32, 1, 2]];
        let dirs = [vd_core::glam::DVec3::Z; 3];
        let (r, m) = ([1.0f64; 3], [0.0f32; 3]);
        let inputs = (&dirs[..], &r[..], &m[..]);
        let paint = (&[[0u8; 4]; 3][..], &[0.0f32; 3][..], &[0u8; 3][..]);
        let wet = home_planet().with_sea_m(Some(3_666));
        let waiting = coast_cache(&wet, None, None);
        let nodes = 6 * (wet.macro_lattice().expect("a lattice").edge as usize).pow(2);
        let sea_mask = vec![0x55; vd_terrain::artifact::coast_bytes(nodes)];
        let held = coast_cache(&wet, Some(sea_mask.clone()), None);
        // ★ The mask is here and the wind the head announced is not (ruling B109): built again when it lands.
        let windless = coast_cache(&wet, Some(sea_mask), Some(None));
        let unannounced = crate::surface::tests::tiny_cache(planet(), 3_666, None);
        for (body, cache, dry) in [
            (home_planet(), Some(&waiting), false),
            (wet, None, false),
            (wet.without_macro_lattice(), Some(&held), false),
            (wet, Some(&waiting), true),
            (wet, Some(&windless), true),
            (wet, Some(&unannounced), false),
        ] {
            assert_eq!(
                sea_sheet(&body, cache, key, &tris, inputs, paint, [0.0; 3]),
                (SeaSheet::default(), tris.to_vec(), dry)
            );
        }
    }

    /// ★ THE SEA'S SHEET ON THE GROUND'S OWN TRIANGLES (slice S1, ruling W18): a water triangle where a vertex holds the
    /// sea, each ground vertex one water point (shared between its triangles), a pocket's node dry, the morph read at the
    /// ground's target, and the floor no ray reaches moved to the end of the ground's list and counted.
    ///
    /// **Example.** Six triangles near the coast stand at rung 4: a deep bay (sheet, floor cut), the bay's edge and the
    /// beach (sheet), the dunes (no sheet), a salt pan in a pocket node on the far side of the planet (dry), and a deep
    /// vertex whose morph target stands over the sea (sheet; its floor stays drawn).
    #[test]
    fn the_sheet_stands_on_the_grounds_own_triangles_and_cuts_only_the_deep_floor() {
        use vd_core::glam::DVec3;
        use vd_terrain::artifact::coast_bytes;
        let body = home_planet().with_sea_m(Some(3_666));
        let lattice = body.macro_lattice().expect("a lattice");
        let sea_r = body.sea_radius_m();
        let key = ChunkKey {
            face: Face::PosZ,
            rung: 4,
            x: 0,
            y: 0,
            z: 0,
        };
        let q =
            f64::from(vd_seed::ladder::cell_m(4)) / vd_terrain::chunk::GAP_STEPS_PER_CELL as f64;
        // The coast stand's direction and its neighbours a few metres east; the pocket on the far side.
        let d0 = DVec3::new(-0.932_881_8, -0.224_127_5, -0.281_954_6).normalize();
        let east = DVec3::Z.cross(d0).normalize();
        let near = |k: f64| (d0 + east * (k * 1e-6)).normalize();
        let pocket = -d0;
        let pan = |k: f64| (pocket + east * (k * 1e-6)).normalize();
        let mut mask = vec![0x55u8; coast_bytes(6 * (lattice.edge as usize).pow(2))];
        for k in 0..3 {
            let p = node_under(&lattice, pan(f64::from(k)).to_array()) as usize;
            mask[p / 4] = (mask[p / 4] & !(3 << (2 * (p % 4)))) | (2 << (2 * (p % 4)));
        }
        let cache = coast_cache(&body, Some(mask), Some(Some(even_wind(700))));
        let dirs = [
            near(0.0),
            near(1.0),
            near(2.0),
            near(3.0),
            near(4.0),
            near(5.0),
            near(6.0),
            pan(0.0),
            pan(1.0),
            pan(2.0),
            near(7.0),
        ];
        let r = [
            sea_r - 50.0,
            sea_r - 50.0,
            sea_r - 50.0,
            sea_r + 0.1,
            sea_r + 30.0,
            sea_r - 0.1,
            sea_r + 40.0,
            sea_r - 50.0,
            sea_r - 50.0,
            sea_r - 50.0,
            sea_r - 50.0,
        ];
        let mut morph = [0.0f32; 11];
        morph[10] = 100.0;
        let (a, b, c, d, e, f) = (
            [0u32, 1, 2],
            [1, 2, 5],
            [3, 4, 5],
            [3, 4, 6],
            [7, 8, 9],
            [0, 1, 10],
        );
        let origin = (d0 * sea_r).to_array();
        // Each ground vertex's paint words: its index in the first byte, and its height.
        let surface: Vec<[u8; 4]> = (0..11u8).map(|i| [i, 0, 0, 0]).collect();
        let heights: Vec<f32> = (0..11).map(|i| -(i as f32)).collect();
        let (sheet, ground, dry) = sea_sheet(
            &body,
            Some(&cache),
            key,
            &[a, b, c, d, e, f],
            (&dirs, &r, &morph),
            (&surface, &heights, &[]),
            origin,
        );
        assert!(!dry);
        assert_eq!(
            sheet.triangles,
            vec![[0, 1, 2], [1, 2, 3], [4, 5, 3], [0, 1, 6]],
            "the bay, its edge, the beach and the rising floor; the dunes and the pocket none"
        );
        assert_eq!(sheet.floor_cut, 1);
        assert_eq!(ground, vec![b, c, d, e, f, a], "the deep bay's floor last");
        // The bay's water stands at the sea; the bay's edge, wet 0.1 m under the level, one step over its ground; the
        // beach, dry 0.1 m over it, one step under its ground; the dunes' foot at the sea, under its sand.
        let at = |g: usize, radius: f64| {
            let w = dirs[g] * radius - DVec3::from_array(origin);
            [w.x as f32, w.y as f32, w.z as f32]
        };
        assert_eq!(sheet.vertices[0], at(0, sea_r));
        assert_eq!(sheet.vertices[3], at(5, sea_r - 0.1 + q));
        assert_eq!(sheet.vertices[4], at(3, sea_r + 0.1 - q));
        assert_eq!(sheet.vertices[5], at(4, sea_r));
        assert_eq!(sheet.radials[6], dirs[10].as_vec3().to_array());
        // The rising floor's water point morphs to one step over its target, 50 m over the sea.
        assert_eq!(sheet.morph_m[6], (50.0 + q) as f32);
        assert_eq!(sheet.morph_m[0], 0.0);
        // ★ THE DEPTH AND THE FLOOR (ruling B109): the bay 50 m deep at both ends; the dry beach point at the water's
        // edge, nought; the rising floor's target one step deep; each point the paint of its own ground vertex.
        assert_eq!(sheet.depth_m[0], [50.0, 50.0]);
        assert_eq!(sheet.depth_m[4], [0.0, 0.0]);
        assert_eq!(sheet.depth_m[6], [50.0, q as f32]);
        assert_eq!(
            sheet.floor_surface,
            vec![
                [0, 0, 0, 0],
                [1, 0, 0, 0],
                [2, 0, 0, 0],
                [5, 0, 0, 0],
                [3, 0, 0, 0],
                [4, 0, 0, 0],
                [10, 0, 0, 0]
            ]
        );
        assert_eq!(sheet.floor_height_m[3], -5.0);
        // ★ THE GLINT'S SLOPE VARIANCE from the even 7 m/s trade, at every point.
        assert!(
            sheet
                .slope_var
                .iter()
                .all(|v| (v - cox_munk_slope_var(7.0)).abs() < 1e-6),
            "{:?}",
            sheet.slope_var
        );
    }

    /// A sheet of `n × n` vertices on the home planet's sphere over the pole, `cell` metres apart, its ground vertices
    /// spanning the piece's box (so the outer band is the seam), every vertex `depth(i, j)` metres deep at both ends of the
    /// hand-over over soil, under a 5 m/s wind; with each ground vertex's sheet vertex and its quanta.
    fn sheet_patch(
        n: usize,
        cell: f64,
        depth: impl Fn(usize, usize) -> f32,
    ) -> (SeaSheet, Vec<u32>, Vec<[i16; 3]>) {
        let r = 6.3e6;
        let origin = [0.0, 0.0, r];
        let mut sheet = SeaSheet::default();
        let mut quanta = Vec::new();
        let q = f64::from(vd_terrain::VERTEX_QUANTUM);
        let span = q * f64::from(CHUNK_EDGE as u32) / (n - 1) as f64;
        for j in 0..n {
            for i in 0..n {
                let (x, y) = (
                    (i as f64 - n as f64 / 2.0) * cell,
                    (j as f64 - n as f64 / 2.0) * cell,
                );
                let len = (x * x + y * y + r * r).sqrt();
                let d = [x / len, y / len, r / len];
                sheet.vertices.push([
                    (d[0] * r - origin[0]) as f32,
                    (d[1] * r - origin[1]) as f32,
                    (d[2] * r - origin[2]) as f32,
                ]);
                sheet.radials.push([d[0] as f32, d[1] as f32, d[2] as f32]);
                sheet.morph_m.push(0.0);
                sheet.depth_m.push([depth(i, j); 2]);
                sheet.floor_surface.push([0; 4]);
                sheet.floor_height_m.push(-depth(i, j));
                sheet.slope_var.push(cox_munk_slope_var(5.0));
                sheet.wind.push([5.0, 0.0, 0.0]);
                sheet.river.push([0.0; 4]);
                sheet.quarters.push(0);
                quanta.push([
                    (i as f64 * span) as i16,
                    (j as f64 * span) as i16,
                    (q * 8.0) as i16,
                ]);
            }
        }
        for j in 0..n - 1 {
            for i in 0..n - 1 {
                let v = |a: usize, b: usize| (b * n + a) as u32;
                sheet
                    .triangles
                    .push([v(i, j), v(i + 1, j), v(i + 1, j + 1)]);
                sheet
                    .triangles
                    .push([v(i, j), v(i + 1, j + 1), v(i, j + 1)]);
            }
        }
        let sheet_of = (0..(n * n) as u32).collect();
        (sheet, sheet_of, quanta)
    }

    /// ★ THE SEA SHEET THINNED OVER THE DEEP SEA (the speed step, part ten): a 40 × 40 sheet 4 m apart over a calm sea 1 km
    /// deep keeps every seam vertex and under a fifth of the others (MEASURED 156 of 1 296: the fold's own limits, its fans
    /// and slivers, hold the rest), and covers the same area (no hole); a strip 10 m
    /// deep across it keeps every vertex of the strip and of the triangles that touch it, so the shallow water's colour and
    /// waves are drawn from the very same vertices. ★ UNDER THE WAVES' HEIGHT (on with the top, ruling B157) a 5 m/s sea
    /// moves its vertices by more than the fold's tolerance at 4 m cells, so the same sheet keeps every vertex.
    #[test]
    fn the_sheet_thins_over_the_deep_sea_alone() {
        let body = home_planet();
        let area = |s: &SeaSheet| -> f64 {
            s.triangles
                .iter()
                .map(|t| {
                    let p = |k: usize| {
                        vd_core::glam::Vec3::from_array(s.vertices[t[k] as usize]).as_dvec3()
                    };
                    (p(1) - p(0)).cross(p(2) - p(0)).length() / 2.0
                })
                .sum()
        };
        let calm = |sheet: &mut SeaSheet| sheet.wind.iter_mut().for_each(|w| *w = [0.0; 3]);
        let (mut windy, sheet_of, quanta) = sheet_patch(40, 4.0, |_, _| 1_000.0);
        let kept = windy.vertices.len();
        thin_sheet(&mut windy, &sheet_of, &quanta, &body, (2, None));
        assert_eq!(
            windy.vertices.len() == kept,
            crate::top::height_on(),
            "the waves' height keeps every vertex, and only it"
        );
        let (mut deep, sheet_of, quanta) = sheet_patch(40, 4.0, |_, _| 1_000.0);
        calm(&mut deep);
        let before = deep.clone();
        let seam: Vec<[f32; 3]> = (0..before.vertices.len())
            .filter(|&i| {
                let q = i32::from(vd_terrain::VERTEX_QUANTUM as i16);
                quanta[i]
                    .iter()
                    .any(|&c| (i32::from(c) < 2 * q) | (i32::from(c) > (CHUNK_EDGE as i32 - 3) * q))
            })
            .map(|i| before.vertices[i])
            .collect();
        thin_sheet(&mut deep, &sheet_of, &quanta, &body, (2, None));
        let inner_before = before.vertices.len() - seam.len();
        let inner_kept = deep.vertices.len() - seam.len();
        assert!(
            inner_kept * 5 < inner_before,
            "{inner_kept} of {inner_before} inner vertices kept"
        );
        for v in &seam {
            assert!(deep.vertices.contains(v), "the seam vertex {v:?} kept");
        }
        assert_eq!(deep.vertices.len(), deep.wind.len());
        assert_eq!(deep.vertices.len(), deep.depth_m.len());
        assert!(
            (area(&deep) / area(&before) - 1.0).abs() < 1e-4,
            "the same area"
        );
        // A strip 10 m deep across rows 18–21: its vertices and its neighbours' (rows 17–22) all kept.
        let (mut strip, sheet_of, quanta) =
            sheet_patch(
                40,
                4.0,
                |_, j| if (18..22).contains(&j) { 10.0 } else { 1_000.0 },
            );
        calm(&mut strip);
        let before = strip.clone();
        thin_sheet(&mut strip, &sheet_of, &quanta, &body, (2, None));
        for j in 17..23 {
            for i in 0..40 {
                let v = before.vertices[j * 40 + i];
                assert!(
                    strip.vertices.contains(&v),
                    "the vertex ({i}, {j}) beside the shallow water kept"
                );
            }
        }
        assert!(
            strip.vertices.len() < before.vertices.len(),
            "the deep rest thinned"
        );
    }

    /// ★ THE FLOOR TINTS THE SEA BY THE SHADER'S LAW: under the law colours (ruling B180 item 2) over soil the sheet draws as
    /// the deep sea from about 98 m, over rock from about 183 m, over snow (the realm's line under the floor) from about
    /// 285 m — and never where the waves still feel the floor.
    #[test]
    fn the_floor_tints_the_sea_by_the_shaders_law() {
        let one = |depth: f32, rock: u8, law: Option<&crate::sea_floor::SeaFloorLaw>, wind: f32| {
            let sheet = SeaSheet {
                vertices: vec![[0.0; 3]],
                radials: vec![[0.0, 0.0, 1.0]],
                morph_m: vec![0.0],
                depth_m: vec![[depth; 2]],
                floor_surface: vec![[rock, rock, 0, 0]],
                floor_height_m: vec![-depth],
                slope_var: vec![0.0],
                wind: vec![[wind, 0.0, 0.0]],
                quarters: vec![0],
                ..SeaSheet::default()
            };
            sheet_vertex_deep(&sheet, 0, 9.81, law)
        };
        // ★ The sea's Case 1 water and the sea floor's sediment (rulings B332–B335): the floor's tint passes under a third of a
        // level at ~64 m over the sea sand (no law: the sand), ~40 m over mud, ~74 m over rock, ~93 m over carbonate sand.
        let mud = crate::sea_floor::SeaFloorLaw {
            mud_line_m: 1.0,
            warm: false,
            photic_m: 100.0,
        };
        let warm = crate::sea_floor::SeaFloorLaw {
            warm: true,
            photic_m: 1_000.0,
            ..mud
        };
        assert!(
            !one(60.0, 0, None, 5.0) & one(68.0, 0, None, 5.0),
            "sand: about 64 m"
        );
        assert!(
            !one(37.0, 0, Some(&mud), 5.0) & one(44.0, 0, Some(&mud), 5.0),
            "mud: about 40 m"
        );
        assert!(
            !one(71.0, 255, None, 5.0) & one(78.0, 255, None, 5.0),
            "rock: about 74 m"
        );
        assert!(
            !one(89.0, 0, Some(&warm), 5.0) & one(97.0, 0, Some(&warm), 5.0),
            "carbonate: about 93 m"
        );
        assert!(
            !one(1_000.0, 0, None, 40.0),
            "a gale's waves reach 1.1 km down"
        );
    }

    /// ★ THE SHEET'S BOX (slice S1): nought for no sheet; else every point, its morph target and its two sunk places.
    #[test]
    fn the_sheets_box_holds_its_points_their_targets_and_their_sinks() {
        assert_eq!(
            sea_bounds(&SeaSheet::default(), 1.0, 2.0),
            ([0.0; 3], [0.0; 3])
        );
        let sheet = SeaSheet {
            vertices: vec![[0.0, 0.0, 10.0], [4.0, 0.0, 10.0]],
            radials: vec![[0.0, 0.0, 1.0]; 2],
            morph_m: vec![3.0, -1.0],
            triangles: vec![],
            depth_m: vec![],
            floor_surface: vec![],
            floor_height_m: vec![],
            slope_var: vec![],
            wind: vec![],
            river: vec![],
            bounds: ([0.0; 3], [0.0; 3]),
            floor_cut: 0,
            quarters: vec![],
            share: vec![],
            ground_of: vec![],
        };
        assert_eq!(
            sea_bounds(&sheet, 2.0, 5.0),
            ([0.0, 0.0, 5.0], [4.0, 0.0, 13.0])
        );
    }

    /// Inline workers whose cancel does nothing: a job already on a thread.
    struct LateWorkers(InlineWorkers);
    impl ChunkWorkers for LateWorkers {
        fn submit(&mut self, job: ChunkJob) {
            self.0.submit(job);
        }
        fn drain(&mut self, out: &mut Vec<ChunkReady>, max: usize) {
            self.0.drain(out, max);
        }
        fn cancel(&mut self, _realm: RealmId, _key: ChunkKey) {}
        fn reprioritise(&mut self, realm: RealmId, key: ChunkKey, priority: u32) {
            self.0.reprioritise(realm, key, priority);
        }
        fn built(&self) -> BuildCount {
            self.0.built()
        }
    }

    /// ★ THE MOON UNDER [`LateWorkers`]: its realm, its artifact, the receiver that took the artifact whole, a lane that knows
    /// the moon's body and not its artifact, and a key of its coarse ground.
    fn late_moon() -> (
        RealmId,
        vd_terrain::artifact::Artifact,
        crate::artifact_book::ArtifactReceiver,
        ChunkLane,
        ChunkKey,
    ) {
        use crate::artifact_book::ArtifactReceiver;
        use vd_terrain::home::{
            HOME_MOON_BULK_DENSITY_KGM3, HOME_MOON_GRAVITY_MM_S2, HOME_MOON_RADIUS_BITS,
            HOME_MOON_SEED, HOME_SYSTEM_AGE_YR, home_moon, home_moon_solve_words,
        };
        use vd_terrain::solve::Schedule;
        use vd_wire::channels::BulkMsg;
        let moon = home_moon();
        let lattice = moon.macro_lattice().expect("a lattice");
        let words = home_moon_solve_words();
        let (state, facies, _) =
            crate::test_solves::solved(&moon, &words, Schedule::standard(HOME_SYSTEM_AGE_YR));
        let climate =
            vd_terrain::climate::climate(&moon, &lattice, &words, &state.z, Some(state.sea_view()));
        let artifact =
            vd_terrain::artifact::Artifact::of(&state, &facies, &climate, words.water_km3 > 0);
        let realm = RealmId::Planet(HOME_MOON_SEED);
        let mut rx = ArtifactReceiver::default();
        rx.accept(BulkMsg::ArtifactHead {
            realm,
            world_tag: 9,
            version: artifact.version,
            edge: artifact.edge,
            digest: artifact.digest(),
            tiles_per_edge: artifact.tiles_per_edge(),
            levels: artifact.pyramid.len() as u32,
            sea_m: artifact.sea_m,
            coast_parts: 0,
            low_m: drawn_of(&artifact).0,
            high_m: drawn_of(&artifact).1,
            wind_parts: 0,
            records: false,
        });
        for (k, level) in artifact.pyramid.iter().enumerate().rev() {
            rx.accept(BulkMsg::ArtifactPyramid {
                realm,
                level: k as u32 + 1,
                part: 0,
                parts: 1,
                z_m: level.clone(),
                water_m: artifact.pyramid_water[k].clone(),
            });
        }
        let moon_charter = vd_core::look::BodyCharter {
            gravity_mm_s2: HOME_MOON_GRAVITY_MM_S2,
            bulk_density_kgm3: HOME_MOON_BULK_DENSITY_KGM3,
            ..charter()
        };
        let surface = SurfaceStmt {
            frame: FrameRef::PlanetCentered {
                planet_seed: HOME_MOON_SEED,
            },
            generator: 77,
        };
        let look = Boundary::Shell {
            r: f64::from_bits(HOME_MOON_RADIUS_BITS),
        };
        let mut lane = ChunkLane::new(Box::new(LateWorkers(InlineWorkers::default())), 77);
        lane.state_surface(realm, &surface, Some(&moon_charter), &look);
        let top = lane.body(realm).expect("a body").ladder().rungs - 1;
        let key = ChunkKey {
            face: Face::PosX,
            rung: top - 1,
            x: 0,
            y: 0,
            z: vd_terrain::digest::surface_chunk_z(&moon, Face::PosX, top - 1, 0, 0),
        };
        (realm, artifact, rx, lane, key)
    }

    /// ★ THE LANE ON THE ARTIFACT (slice 8c stage C4c, C5): the moon's artifact stated to the lane
    /// gives its body the solved sea; a coarse chunk reads a pyramid level and builds; a fine
    /// chunk whose tiles are not here waits (counted) while the same request with the tiles held
    /// builds; a first head after chunks were built drops them (counted); a second statement of
    /// the same cache is a no-op; the parents and the morph fallback read the field.
    /// ★ A STALE BUILD IS REFUSED (2026-09-20): a job the workers were already running on the
    /// recipe's relief when the realm's head arrived lands after the rebuild dropped the realm's
    /// chunks, under the fresh request's pending entry. Workers that keep a finished job through
    /// a cancel stand in for the running thread. The lane refuses it, counts it, and the next
    /// request builds the chunk on the field; a chunk built on the field is kept.
    #[test]
    fn a_chunk_built_on_the_recipe_that_lands_after_the_head_is_refused_and_rebuilt() {
        let (realm, artifact, rx, mut lane, key) = late_moon();
        let cache = rx.book().get(realm).cloned().expect("a cache");
        // Built on the recipe before the head, sitting finished in the workers: then the head
        // lands, the rebuild drops the realm's chunks, and the same key is asked again.
        lane.request(realm, key, 0);
        assert_eq!(lane.counters().submitted, 1);
        // The same key asked again while it builds is never submitted twice: the lane states the
        // new priority to the workers, and what they built stands at one chunk.
        lane.request(realm, key, 7);
        assert_eq!(lane.counters().submitted, 1);
        assert_eq!(lane.built().chunks, 1);
        lane.state_artifact(realm, &cache);
        assert_eq!(lane.counters().artifact_rebuilds, 1);
        lane.request(realm, key, 0);
        assert_eq!(lane.counters().submitted, 2);
        // The first to land is the recipe's build: refused, not resident, counted. Its landing
        // took the fresh request's pending entry with it, so the fresh build that lands next is
        // dropped too (the lane cannot tell which job an entry belongs to), the key is neither
        // resident nor pending, and the next request builds it once more — one build wasted per
        // stale key, once per head, never a chunk standing on the wrong ground.
        let first = lane.poll(1);
        assert_eq!(first.len(), 0, "the stale build is refused");
        assert_eq!(lane.counters().stale_builds, 1);
        assert!(!lane.is_resident(realm, key));
        let second = lane.poll(1);
        assert_eq!(
            second.len(),
            0,
            "the fresh build lands under no pending entry"
        );
        assert!(!lane.holds(realm, key));
        lane.request(realm, key, 0);
        assert_eq!(lane.counters().submitted, 3);
        let third = lane.poll(1);
        assert_eq!(third.len(), 1);
        assert_eq!(third[0].geometry.built_on, Some((artifact.digest(), 0)));
        assert!(lane.is_resident(realm, key));
        assert_eq!(lane.counters().stale_builds, 1);
        // The held count is one chunk: a release empties the realm.
        lane.release(realm, key);
        assert_eq!(lane.resident(realm), vec![]);
    }

    /// ★ A LATE RECORD BUILDS EVERY STANDING PIECE AGAIN (2026-12-22): the moon's climate record lands after its ground was
    /// built, under the head the lane holds. The piece standing stays drawn and may be built again; the build in flight on
    /// the cache before it is refused as it lands; what is built after stands on the record. ★ THE CONTROL: another tile or
    /// level of the same artifact builds nothing again.
    ///
    /// **Example.** A new world: a pilot stands on the home planet while its climate is still computed, on bare ground under a
    /// clear sky; the record lands, and grass, trees and the sea's waves come piece by piece where she stands.
    #[test]
    fn a_late_record_builds_the_standing_pieces_again_and_refuses_a_build_in_flight() {
        use vd_wire::channels::BulkMsg;
        let (realm, artifact, mut rx, mut lane, key) = late_moon();
        let first = rx.book().get(realm).cloned().expect("a cache");
        lane.state_artifact(realm, &first);
        lane.request(realm, key, 0);
        assert_eq!(
            lane.poll(1)[0].geometry.built_on,
            Some((artifact.digest(), 0))
        );
        // A second piece is still building when the cache moves on. (Each cache of one digest has epochs of its own.)
        let beside = ChunkKey { x: 1, ..key };
        lane.request(realm, beside, 0);
        let mut moved = first.clone();
        moved.epoch += 1;
        lane.state_artifact(realm, &moved);
        assert!(
            !lane.dry.contains(&(realm, key)),
            "no late record: nothing owed"
        );
        let whole = rx.accept(BulkMsg::ArtifactWind {
            realm,
            part: 0,
            parts: 1,
            bytes: even_wind(400).to_bytes(),
        });
        assert_eq!(
            whole,
            crate::artifact_book::ArtifactIngest::ArtifactWhole {
                realm,
                digest: artifact.digest()
            }
        );
        let mut late = rx.book().get(realm).cloned().expect("a cache");
        late.epoch = moved.epoch + 1;
        lane.state_artifact(realm, &late);
        assert!(lane.is_resident(realm, key), "drawn as it is until then");
        assert!(lane.upgradable(realm, key));
        assert_eq!(lane.poll(1).len(), 0, "the build on the cache before it");
        assert_eq!(lane.counters().stale_builds, 1);
        assert!(!lane.is_resident(realm, beside));
        lane.upgrade(realm, key, 0);
        assert_eq!(
            lane.poll(1)[0].geometry.built_on,
            Some((artifact.digest(), 1))
        );
        assert!(
            !lane.dry.contains(&(realm, key)),
            "built again: nothing owed"
        );
        assert_eq!(lane.counters().artifact_rebuilds, 0, "nothing was dropped");
    }

    /// ★ A CHUNK WAITS FOR THE TILES ITS PARENTS READ (2026-10-01, the picture gate on the solved
    /// ground): on the moon, a rung-0 chunk whose own stencil reads tile (0, 0) of +X while one of
    /// its parents' reads tile (1, 0) too. With tile (0, 0) alone it is refused, NAMED with its
    /// parent's tile; once that tile lands it builds, its morph targets on its parents' meshes. RED
    /// before: the chunk built with no parent mesh, and every vertex fell back to the field.
    #[test]
    fn a_chunk_waits_for_the_tiles_its_parents_read() {
        use crate::artifact_book::ArtifactReceiver;
        use vd_terrain::home::{
            HOME_MOON_BULK_DENSITY_KGM3, HOME_MOON_GRAVITY_MM_S2, HOME_MOON_RADIUS_BITS,
            HOME_MOON_SEED, HOME_SYSTEM_AGE_YR, home_moon, home_moon_solve_words,
        };
        use vd_terrain::solve::Schedule;
        use vd_wire::channels::BulkMsg;
        let moon = home_moon();
        let lattice = moon.macro_lattice().expect("a lattice");
        let words = home_moon_solve_words();
        let (state, facies, _) =
            crate::test_solves::solved(&moon, &words, Schedule::standard(HOME_SYSTEM_AGE_YR));
        let climate =
            vd_terrain::climate::climate(&moon, &lattice, &words, &state.z, Some(state.sea_view()));
        let artifact =
            vd_terrain::artifact::Artifact::of(&state, &facies, &climate, words.water_km3 > 0);
        let realm = RealmId::Planet(HOME_MOON_SEED);
        let mut rx = ArtifactReceiver::default();
        rx.accept(BulkMsg::ArtifactHead {
            realm,
            world_tag: 9,
            version: artifact.version,
            edge: artifact.edge,
            digest: artifact.digest(),
            tiles_per_edge: artifact.tiles_per_edge(),
            levels: artifact.pyramid.len() as u32,
            sea_m: artifact.sea_m,
            coast_parts: 0,
            low_m: drawn_of(&artifact).0,
            high_m: drawn_of(&artifact).1,
            wind_parts: 0,
            records: false,
        });
        for (k, level) in artifact.pyramid.iter().enumerate().rev() {
            rx.accept(BulkMsg::ArtifactPyramid {
                realm,
                level: k as u32 + 1,
                part: 0,
                parts: 1,
                z_m: level.clone(),
                water_m: artifact.pyramid_water[k].clone(),
            });
        }
        let tile = |tx: u32, ty: u32| BulkMsg::ArtifactTile {
            realm,
            face: Face::PosX.index(),
            tx,
            ty,
            rows: artifact.tile(Face::PosX, tx, ty).to_bytes(),
        };
        rx.accept(tile(0, 0));
        let moon_charter = vd_core::look::BodyCharter {
            gravity_mm_s2: HOME_MOON_GRAVITY_MM_S2,
            bulk_density_kgm3: HOME_MOON_BULK_DENSITY_KGM3,
            ..charter()
        };
        let surface = SurfaceStmt {
            frame: FrameRef::PlanetCentered {
                planet_seed: HOME_MOON_SEED,
            },
            generator: 77,
        };
        let look = Boundary::Shell {
            r: f64::from_bits(HOME_MOON_RADIUS_BITS),
        };
        let mut lane = lane();
        lane.state_surface(realm, &surface, Some(&moon_charter), &look);
        let cache = rx.book().get(realm).cloned().expect("a cache");
        lane.state_artifact(realm, &cache);
        let body = *lane.body(realm).expect("a body").as_ref();
        let own = (Face::PosX.index(), 0, 0);
        let next = (Face::PosX.index(), 1, 0);
        // The column: rung 0, a third of the face up, the first along +u whose own stencil reads
        // tile (0, 0) alone while a parent's reads tile (1, 0) as well; its slices on the field.
        let y = (lattice.edge as i32 / 3) * lattice.cells_per_node as i32 / CHUNK_EDGE as i32;
        let at = |x: i32, z: i32| ChunkKey {
            face: Face::PosX,
            rung: 0,
            x,
            y,
            z,
        };
        let x = (0..body.ladder().cells_per_edge(0) as i32 / CHUNK_EDGE as i32)
            .find(|x| {
                let mine = vd_terrain::artifact::tiles_of_chunk(&lattice, at(*x, 0));
                (mine.len() == 1)
                    & mine.contains(&own)
                    & parent_keys(&body, at(*x, 0))
                        .iter()
                        .any(|p| vd_terrain::artifact::tiles_of_chunk(&lattice, *p).contains(&next))
            })
            .expect("a column at the tile's edge");
        let (span, _) = crate::ladder_view::column_span(
            &body,
            Some(&cache),
            crate::ladder_view::Column {
                face: Face::PosX,
                rung: 0,
                x,
                y,
            },
        );
        let slices: Vec<ChunkKey> = (span.lo..=span.hi).map(|z| at(x, z)).collect();
        for k in &slices {
            lane.request(realm, *k, 0);
        }
        assert_eq!(lane.counters().awaiting_artifact, slices.len() as u64);
        assert!(lane.poll(64).is_empty());
        let named = lane.take_awaiting();
        assert_eq!(named.len(), slices.len().min(NAMED_PER_FRAME));
        assert!(
            named.iter().all(|n| n.2 == vec![next]),
            "the parent's tile, never the chunk's own: {named:?}"
        );
        // The parent's tile lands: the same requests build, on their parents' meshes.
        rx.accept(tile(1, 0));
        let cache = rx.book().get(realm).cloned().expect("a cache");
        lane.state_artifact(realm, &cache);
        for k in &slices {
            lane.request(realm, *k, 0);
        }
        assert_eq!(lane.counters().awaiting_artifact, slices.len() as u64);
        let mut built = Vec::new();
        while built.len() < slices.len() {
            let more = lane.poll(64);
            assert!(!more.is_empty(), "every slice builds");
            built.extend(more);
        }
        let (fallbacks, vertices) = built.iter().fold((0u64, 0u64), |(f, v), b| {
            (
                f + u64::from(b.geometry.morph_fallbacks),
                v + b.geometry.vertices.len() as u64,
            )
        });
        assert!(vertices > 0, "the column holds ground");
        assert!(
            fallbacks * 100 <= vertices,
            "{fallbacks} of {vertices} fell back"
        );
    }

    #[test]
    fn the_lane_builds_on_the_artifacts_field_and_waits_for_its_tiles() {
        use crate::artifact_book::ArtifactReceiver;
        use vd_terrain::home::{
            HOME_MOON_BULK_DENSITY_KGM3, HOME_MOON_GRAVITY_MM_S2, HOME_MOON_RADIUS_BITS,
            HOME_MOON_SEED, HOME_SYSTEM_AGE_YR, home_moon, home_moon_solve_words,
        };
        use vd_terrain::solve::Schedule;
        use vd_wire::channels::BulkMsg;
        let moon = home_moon();
        let lattice = moon.macro_lattice().expect("a lattice");
        let words = home_moon_solve_words();
        let (state, facies, _) =
            crate::test_solves::solved(&moon, &words, Schedule::standard(HOME_SYSTEM_AGE_YR));
        let climate =
            vd_terrain::climate::climate(&moon, &lattice, &words, &state.z, Some(state.sea_view()));
        let artifact =
            vd_terrain::artifact::Artifact::of(&state, &facies, &climate, words.water_km3 > 0);
        let realm = RealmId::Planet(HOME_MOON_SEED);
        let mut rx = ArtifactReceiver::default();
        rx.accept(BulkMsg::ArtifactHead {
            realm,
            world_tag: 9,
            version: artifact.version,
            edge: artifact.edge,
            digest: artifact.digest(),
            tiles_per_edge: artifact.tiles_per_edge(),
            levels: artifact.pyramid.len() as u32,
            sea_m: artifact.sea_m,
            coast_parts: 0,
            low_m: drawn_of(&artifact).0,
            high_m: drawn_of(&artifact).1,
            wind_parts: 0,
            records: false,
        });
        for (k, level) in artifact.pyramid.iter().enumerate().rev() {
            rx.accept(BulkMsg::ArtifactPyramid {
                realm,
                level: k as u32 + 1,
                part: 0,
                parts: 1,
                z_m: level.clone(),
                water_m: artifact.pyramid_water[k].clone(),
            });
        }
        let moon_charter = vd_core::look::BodyCharter {
            gravity_mm_s2: HOME_MOON_GRAVITY_MM_S2,
            bulk_density_kgm3: HOME_MOON_BULK_DENSITY_KGM3,
            ..charter()
        };
        let surface = SurfaceStmt {
            frame: FrameRef::PlanetCentered {
                planet_seed: HOME_MOON_SEED,
            },
            generator: 77,
        };
        let look = Boundary::Shell {
            r: f64::from_bits(HOME_MOON_RADIUS_BITS),
        };
        let mut lane = lane();
        lane.state_surface(realm, &surface, Some(&moon_charter), &look);
        assert_eq!(lane.body(realm).expect("a body").sea_m(), None);
        // A chunk built before the head: the recipe's own relief.
        let top = lane.body(realm).expect("a body").ladder().rungs - 1;
        let key = |rung: u8, x: i32, y: i32| ChunkKey {
            face: Face::PosX,
            rung,
            x,
            y,
            z: vd_terrain::digest::surface_chunk_z(&moon, Face::PosX, rung, x, y),
        };
        lane.request(realm, key(top, 0, 0), 0);
        assert_eq!(lane.poll(8).len(), 1);
        assert_eq!(lane.artifact(realm), None);
        // The head arrives: the chunks are dropped and rebuilt; the body takes the sea.
        let cache = rx.book().get(realm).cloned().expect("a cache");
        lane.state_artifact(realm, &cache);
        assert_eq!(lane.counters().artifact_rebuilds, 1);
        assert_eq!(lane.resident(realm), vec![]);
        assert!(lane.artifact(realm).is_some());
        assert_eq!(lane.body(realm).expect("a body").sea_m(), artifact.sea());
        // ★ THE SLICES UNDER THE BAND THE HEAD SIZED (ruling B55): the solved moon's craters reach
        // under the recipe's band, so the head moved its floor; from here on a slice is named on the
        // lane's own body, as the lane names it.
        let banded = **lane.body(realm).expect("a body");
        assert_ne!(
            banded.ladder().floor_m,
            moon.ladder().floor_m,
            "the craters moved the floor"
        );
        let key = |rung: u8, x: i32, y: i32| ChunkKey {
            face: Face::PosX,
            rung,
            x,
            y,
            z: vd_terrain::digest::surface_chunk_z(&banded, Face::PosX, rung, x, y),
        };
        lane.state_artifact(realm, &cache);
        assert_eq!(
            lane.counters().artifact_rebuilds,
            1,
            "the same cache again is nothing"
        );
        // A coarse chunk reads the pyramid and builds; its parent (the top rung) reads the field
        // for the morph targets.
        lane.request(realm, key(top - 1, 0, 0), 0);
        let built = lane.poll(8);
        assert_eq!(built.len(), 1);
        assert_eq!(built[0].geometry.key.rung, top - 1);
        assert_eq!(lane.counters().awaiting_artifact, 0);
        // A fine chunk waits for its tiles — and the refusal is NAMED with the tiles it waits for.
        lane.request(realm, key(0, 4_000, 4_000), 0);
        assert_eq!(lane.counters().awaiting_artifact, 1);
        assert!(lane.poll(8).is_empty());
        let named = lane.take_awaiting();
        assert_eq!(named.len(), 1);
        assert_eq!((named[0].0, named[0].1), (realm, key(0, 4_000, 4_000)));
        assert_eq!(
            named[0].2,
            cache.missing_tiles(&lattice, key(0, 4_000, 4_000)),
            "the tiles the stencil waits for"
        );
        assert!(!named[0].2.is_empty());
        // The missing tiles are counted once each, by how many waiting chunks read them — the
        // counts the renderer's gap readout names.
        let hist = lane.take_missing_hist();
        assert_eq!(hist.len(), named[0].2.len());
        assert!(
            named[0]
                .2
                .iter()
                .all(|(f, tx, ty)| hist.get(&(realm, *f, *tx, *ty)) == Some(&1))
        );
        assert!(lane.take_missing_hist().is_empty(), "taken once");
        assert!(
            cache.missing_tiles(&lattice, key(top - 1, 0, 0)).is_empty(),
            "a rung that reads a level waits for no tile"
        );
        assert!(lane.take_awaiting().is_empty(), "taken once");
        // The cap: thirteen refusals name twelve.
        for i in 0..13 {
            lane.request(realm, key(0, 4_000 + i, 4_000), 0);
        }
        assert_eq!(lane.take_awaiting().len(), NAMED_PER_FRAME);
        // The tiles land: the same request builds.
        for tx in 0..artifact.tiles_per_edge() {
            for ty in 0..artifact.tiles_per_edge() {
                rx.accept(BulkMsg::ArtifactTile {
                    realm,
                    face: Face::PosX.index(),
                    tx,
                    ty,
                    rows: artifact.tile(Face::PosX, tx, ty).to_bytes(),
                });
            }
        }
        let cache = rx.book().get(realm).cloned().expect("a cache");
        lane.state_artifact(realm, &cache);
        assert_eq!(
            lane.counters().artifact_rebuilds,
            1,
            "a later cache drops nothing"
        );
        lane.request(realm, key(0, 4_000, 4_000), 0);
        assert_eq!(lane.counters().awaiting_artifact, 14);
        assert!(
            lane.take_awaiting().is_empty(),
            "nothing refused once the tiles are here"
        );
        let built = lane.poll(8);
        assert_eq!(built.len(), 1);
        assert_eq!(built[0].geometry.key.rung, 0);
        // ★ THE RECIPE'S OWN SLICE BUILDS EMPTY ON THE ARTIFACT (the coast flight, 2026-09-20):
        // `key` asked the slice the recipe's relief stands in, the chunk was built on the field,
        // and it holds NO triangle — a hole in the drawn ground, counted and named now.
        assert!(built[0].geometry.triangles.is_empty());
        assert_eq!(built[0].geometry.field_level, 0, "built on the rows");
        assert_eq!(built[0].geometry.built_on, Some((artifact.digest(), 0)));
        assert_eq!(lane.counters().empty_chunks, 1);
        assert_eq!(lane.take_empty(), vec![(realm, key(0, 4_000, 4_000), 0)]);
        assert!(lane.take_empty().is_empty(), "taken once");
        // The FIELD span's slices hold the ground: at least one of them builds with triangles, and
        // the empty count grows by exactly the slices that hold none.
        let with_sea = **lane.body(realm).expect("a body");
        let span = vd_terrain::digest::surface_column_field(
            &with_sea,
            &artifact,
            Face::PosX,
            0,
            4_000,
            4_000,
        )
        .expect("a span");
        let span_keys: Vec<ChunkKey> = (span.lo..=span.hi)
            .map(|z| ChunkKey {
                face: Face::PosX,
                rung: 0,
                x: 4_000,
                y: 4_000,
                z,
            })
            .filter(|k| *k != key(0, 4_000, 4_000))
            .collect();
        for k in &span_keys {
            lane.request(realm, *k, 0);
        }
        let built = lane.poll(8);
        assert_eq!(built.len(), span_keys.len());
        let with_ground = built
            .iter()
            .filter(|b| !b.geometry.triangles.is_empty())
            .count();
        assert!(with_ground > 0, "the field span holds the ground");
        let empties = built.len() - with_ground;
        assert_eq!(lane.counters().empty_chunks, 1 + empties as u64);
        assert_eq!(lane.take_empty().len(), empties);
        // ★ THE HOLE COLUMNS: the column holds an empty chunk and one with ground within the rule's
        // reach ([`HOLE_SIBLING_SLICES`]) — no hole; release every chunk with ground and the column
        // is a hole, named by its empty key; release the empty ones too and nothing is left to be a
        // hole. The recipe's own slice, asked before the field said where the ground stands, is
        // released first: on generator 26's moon it stands farther from the solved ground than the
        // rule's reach, and alone it is a hole of its own. The column's empty chunks are the two air
        // slices right over the field's span: one column with two empty chunks is one hole, named
        // once.
        lane.release(realm, key(0, 4_000, 4_000));
        let air = [1, 2].map(|up| ChunkKey {
            z: span.hi + up,
            ..key(0, 4_000, 4_000)
        });
        for k in air {
            lane.request(realm, k, 0);
        }
        let over = lane.poll(8);
        assert_eq!(over.len(), 2);
        assert!(
            over.iter().all(|b| b.geometry.triangles.is_empty()),
            "the air over the span"
        );
        let _ = lane.take_empty();
        assert_eq!(lane.hole_columns(realm), (0, vec![]));
        for b in built.iter().filter(|b| !b.geometry.triangles.is_empty()) {
            lane.release(realm, b.geometry.key);
        }
        let (holes, named) = lane.hole_columns(realm);
        assert_eq!(holes, 1);
        assert_eq!(
            named.len(),
            1,
            "one column, named once for its two empty chunks"
        );
        assert_eq!(
            (
                named[0].0.face,
                named[0].0.rung,
                named[0].0.x,
                named[0].0.y,
                named[0].1
            ),
            (Face::PosX, 0, 4_000, 4_000, 0)
        );
        // Release the empty ones too — the air and any slice of the span that holds no ground.
        let empty: Vec<ChunkKey> = built
            .iter()
            .filter(|b| b.geometry.triangles.is_empty())
            .map(|b| b.geometry.key)
            .chain(air)
            .collect();
        for k in empty {
            lane.release(realm, k);
        }
        assert_eq!(lane.hole_columns(realm), (0, vec![]));
        // ★ THE CAPS ON THE STAMP: thirteen columns whose asked slice holds no ground name twelve
        // empty chunks and twelve holes, while the counters carry all thirteen.
        let thirteen: Vec<ChunkKey> = (0..13).map(|i| key(0, 4_000 + i, 4_000)).collect();
        for k in &thirteen {
            lane.request(realm, *k, 0);
        }
        let built = lane.poll(16);
        assert_eq!(built.len(), thirteen.len());
        let empties = built
            .iter()
            .filter(|b| b.geometry.triangles.is_empty())
            .count();
        assert_eq!(
            empties,
            thirteen.len(),
            "the recipe's slice holds no ground"
        );
        assert_eq!(lane.take_empty().len(), NAMED_PER_FRAME);
        let (holes, named) = lane.hole_columns(realm);
        assert_eq!(holes, thirteen.len() as u64);
        assert_eq!(named.len(), NAMED_PER_FRAME);
        for k in &thirteen {
            lane.release(realm, *k);
        }
        assert_eq!(lane.hole_columns(realm), (0, vec![]));
        // A realm's rebuild (a NEW head) drops its empty chunks with the rest: no phantom hole.
        lane.request(realm, key(0, 4_000, 4_000), 0);
        assert_eq!(lane.poll(8).len(), 1);
        assert_eq!(lane.hole_columns(realm).0, 1);
        let mut other = cache.head;
        other.digest = [other.digest[0] ^ 1, other.digest[1]];
        let fresh = {
            let mut rx2 = ArtifactReceiver::default();
            rx2.accept(BulkMsg::ArtifactHead {
                realm,
                world_tag: 9,
                version: other.version,
                edge: other.edge,
                digest: other.digest,
                tiles_per_edge: other.tiles_per_edge,
                levels: other.levels,
                sea_m: other.sea_m,
                coast_parts: 0,
                low_m: other.low_m,
                high_m: other.high_m,
                wind_parts: 0,
                records: false,
            });
            rx2.book().get(realm).cloned().expect("a cache")
        };
        lane.state_artifact(realm, &fresh);
        assert_eq!(lane.counters().artifact_rebuilds, 2);
        assert_eq!(lane.hole_columns(realm), (0, vec![]));
        // The field pick and the fallback height, directly.
        let body = **lane.body(realm).expect("a body");
        let picked = |f: Option<Option<SharedField>>| f.map(|f| f.map(|f| f.level()));
        assert_eq!(
            picked(field_of(&body, Some(&cache), key(0, 4_000, 4_000))),
            Some(Some(0))
        );
        assert_eq!(
            picked(field_of(&body, None, key(0, 4_000, 4_000))),
            Some(None)
        );
        let dir = [1.0, 0.0, 0.0];
        assert!(coarser_field_m(&body, Some(&cache), dir, top).is_some());
        assert!(coarser_field_m(&body, None, dir, top).is_some());
        // A body too small for a macro lattice reads the recipe whatever it holds.
        let pebble = body.without_macro_lattice();
        assert!(pebble.macro_lattice().is_none());
        assert_eq!(
            picked(field_of(&pebble, Some(&cache), key(0, 0, 0))),
            Some(None)
        );
        assert!(coarser_field_m(&pebble, Some(&cache), dir, 0).is_some());
        // The level the two top rungs read (level 1 on the moon) still assembling, the level
        // above it here: the child builds with no parent mesh and its morph fallback reads
        // nothing through the level, so it keeps its own radius.
        let mut half = ArtifactReceiver::default();
        half.accept(BulkMsg::ArtifactHead {
            realm,
            world_tag: 9,
            version: artifact.version,
            edge: artifact.edge,
            digest: artifact.digest(),
            tiles_per_edge: artifact.tiles_per_edge(),
            levels: artifact.pyramid.len() as u32,
            sea_m: artifact.sea_m,
            coast_parts: 0,
            low_m: drawn_of(&artifact).0,
            high_m: drawn_of(&artifact).1,
            wind_parts: 0,
            records: false,
        });
        half.accept(BulkMsg::ArtifactPyramid {
            realm,
            level: 2,
            part: 0,
            parts: 1,
            z_m: artifact.pyramid[1].clone(),
            water_m: artifact.pyramid_water[1].clone(),
        });
        let half_cache = half.book().get(realm).cloned().expect("a cache");
        assert!(ParentMesh::build(&body, Some(&half_cache), key(top - 1, 0, 0)).is_none());
        assert_eq!(
            coarser_field_m(&body, Some(&half_cache), dir, top - 1),
            None
        );
        assert!(
            geometry_with(
                &body,
                Some(&half_cache),
                realm,
                key(top - 1, 0, 0),
                &ParentCache::default()
            )
            .is_none(),
            "a waiting field builds nothing"
        );
        let mut lane2 = ChunkLane::new(Box::new(InlineWorkers::default()), 77);
        // A head stated before the body and before any chunk: nothing dropped, nothing rebuilt.
        lane2.state_artifact(realm, &half_cache);
        assert_eq!(lane2.counters().artifact_rebuilds, 0);
        lane2.state_surface(realm, &surface, Some(&moon_charter), &look);
        lane2.state_artifact(realm, &cache);
        assert_eq!(lane2.counters().artifact_rebuilds, 0);
        assert_eq!(lane2.body(realm).expect("a body").sea_m(), artifact.sea());
        // ★ THE EXPECTATION (the far-view ship): a realm that states an artifact at a digest the
        // lane does not hold builds NOTHING — not the recipe's relief; once the head at that
        // digest is here it builds; a changed digest drops what was built; `None` lets the
        // recipe build again.
        let mut lane3 = ChunkLane::new(Box::new(InlineWorkers::default()), 77);
        lane3.state_surface(realm, &surface, Some(&moon_charter), &look);
        lane3.expect_artifact(realm, Some(artifact.digest()));
        assert_eq!(lane3.expected_artifact(realm), Some(artifact.digest()));
        // Before its head lane3 holds the recipe's band: its slices are named on the recipe's body.
        lane3.request(realm, surface_key(&moon, top, 0, 0), 0);
        assert_eq!(lane3.counters().awaiting_artifact, 1);
        assert!(lane3.poll(8).is_empty());
        // The cap holds on the head's own refusal too: thirteen more refusals name twelve, and
        // the counter carries them all.
        for i in 0..13 {
            lane3.request(realm, surface_key(&moon, 0, 4_000 + i, 4_000), 0);
        }
        assert_eq!(lane3.counters().awaiting_artifact, 14);
        assert_eq!(lane3.take_awaiting().len(), NAMED_PER_FRAME);
        lane3.state_artifact(realm, &cache);
        lane3.request(realm, key(top, 0, 0), 0);
        assert_eq!(lane3.poll(8).len(), 1);
        lane3.expect_artifact(realm, Some(artifact.digest()));
        assert_eq!(
            lane3.counters().artifact_rebuilds,
            0,
            "the same digest again is nothing"
        );
        lane3.expect_artifact(realm, Some([9, 9]));
        assert_eq!(
            lane3.counters().artifact_rebuilds,
            1,
            "a new digest drops the chunks"
        );
        assert_eq!(lane3.resident(realm), vec![]);
        lane3.request(realm, key(top, 0, 0), 0);
        assert_eq!(lane3.counters().awaiting_artifact, 15);
        lane3.expect_artifact(realm, None);
        assert_eq!(lane3.expected_artifact(realm), None);
        lane3.request(realm, key(top, 0, 0), 0);
        assert_eq!(lane3.poll(8).len(), 1);
        lane3.forget(realm);
        assert_eq!(lane3.expected_artifact(realm), None);
        // Forgetting the realm drops the artifact with the body.
        lane.forget(realm);
        assert_eq!(lane.artifact(realm), None);
    }

    fn surface_key(body: &BodyDefinition, rung: u8, x: i32, y: i32) -> ChunkKey {
        ChunkKey {
            face: Face::PosX,
            rung,
            x,
            y,
            z: surface_chunk_z(body, Face::PosX, rung, x, y),
        }
    }

    /// A refused statement is counted ONCE: the second frame's statement is ignored, and after a
    /// forget the realm is judged afresh.
    #[test]
    fn a_refused_surface_is_counted_once_until_the_realm_is_forgotten() {
        let body = home_planet();
        let declared = vd_terrain::declared_world_tag(vd_terrain::home::HOME_UNIVERSE_SEED);
        let mut lane = ChunkLane::new(Box::new(InlineWorkers::default()), declared);
        let foreign = SurfaceStmt {
            generator: declared ^ 1,
            frame: FrameRef::PlanetCentered {
                planet_seed: body.seed(),
            },
        };
        let look = Boundary::Shell {
            r: body.ladder().radius_m(),
        };
        lane.state_surface(planet(), &foreign, Some(&charter()), &look);
        lane.state_surface(planet(), &foreign, Some(&charter()), &look);
        assert_eq!(lane.counters().foreign_generator, 1);
        assert!(lane.body(planet()).is_none());
        lane.forget(planet());
        lane.state_surface(planet(), &foreign, Some(&charter()), &look);
        assert_eq!(lane.counters().foreign_generator, 2);
        // A frame without a seed: no body, counted once too.
        let seedless = SurfaceStmt {
            generator: declared,
            frame: FrameRef::SystemSpace { system_seed: 7 },
        };
        let system = RealmId::System(7);
        lane.state_surface(system, &seedless, Some(&charter()), &look);
        lane.state_surface(system, &seedless, Some(&charter()), &look);
        assert_eq!(lane.counters().no_body, 1);
    }

    #[test]
    fn a_surface_statement_becomes_the_home_planet_and_a_foreign_one_is_refused() {
        let mut lane = lane();
        lane.state_surface(planet(), &surface(77), Some(&charter()), &look());
        assert_eq!(lane.body(planet()).map(|b| **b), Some(home_planet()));
        assert_eq!(
            lane.charter(planet()),
            Some(&charter()),
            "the charter is held beside the body"
        );
        // Stated again: the same body, nothing counted but the one charter already held.
        lane.state_surface(planet(), &surface(77), Some(&charter()), &look());
        assert_eq!(
            lane.counters(),
            ChunkCounters {
                charters_held: 1,
                ..ChunkCounters::default()
            }
        );
        // A foreign recipe tag: refused, counted, no body.
        let other = RealmId::Planet(5);
        lane.state_surface(other, &surface(78), Some(&charter()), &look());
        assert!(lane.body(other).is_none());
        assert_eq!(lane.counters().foreign_generator, 1);
        // A frame without a seed, and a radius the ladder refuses: no body. Each on its own realm —
        // a refused realm is counted once and then ignored (see the test above).
        lane.state_surface(
            RealmId::Planet(6),
            &SurfaceStmt {
                frame: FrameRef::SystemSpace { system_seed: 1 },
                generator: 77,
            },
            Some(&charter()),
            &look(),
        );
        lane.state_surface(
            RealmId::Planet(7),
            &surface(77),
            Some(&charter()),
            &Boundary::Shell { r: -1.0 },
        );
        assert_eq!(lane.counters().no_body, 2);
        // A box look is not a round body.
        lane.state_surface(
            RealmId::Planet(8),
            &surface(77),
            Some(&charter()),
            &Boundary::Aabb {
                half: vd_core::glam::DVec3::ONE,
            },
        );
        assert_eq!(lane.counters().no_body, 3);
        lane.forget(planet());
        assert!(lane.body(planet()).is_none());
        assert!(
            lane.charter(planet()).is_none(),
            "a forgotten realm's charter goes with its body"
        );
    }

    /// ★ G-REFUSE (slice 8b stage 1): a realm that states a surface and NO CHARTER gets no body, and
    /// the counter says so. The observed-failing control of the A1 crossing — without it a client
    /// would build a planet from numbers nobody authored. ★ AND IT WAITS (2026-10-31, ruling B140): the
    /// charter is the parent's statement and may land frames after the surface, so the body is built
    /// the frame it does — no forgetting needed.
    #[test]
    fn a_surface_without_a_charter_waits_for_it_and_is_counted() {
        let mut lane = lane();
        lane.state_surface(planet(), &surface(77), None, &look());
        assert_eq!(lane.counters().no_charter, 1, "the wait is counted");
        assert!(lane.waits_for_charter(planet()));
        assert!(lane.body(planet()).is_none(), "no body is built");
        assert!(lane.charter(planet()).is_none());
        // Counted ONCE a wait.
        lane.state_surface(planet(), &surface(77), None, &look());
        assert_eq!(lane.counters().no_charter, 1);
        assert_eq!(lane.counters().charters_held, 0);
        // The charter lands: the body is built and the charter is held.
        lane.state_surface(planet(), &surface(77), Some(&charter()), &look());
        assert_eq!(lane.body(planet()).map(|b| **b), Some(home_planet()));
        assert_eq!(lane.charter(planet()), Some(&charter()));
        assert!(!lane.waits_for_charter(planet()));
        assert_eq!(lane.counters().charters_held, 1);
        assert_eq!(lane.counters().no_charter, 1);
        // Forgotten, then stated alone again: a new wait, counted again.
        lane.forget(planet());
        lane.state_surface(planet(), &surface(77), None, &look());
        assert_eq!(lane.counters().no_charter, 2);
        assert!(lane.body(planet()).is_none());
    }

    /// A synthetic box of rung `rung`: rock (gap −20) under the layer `ground`, air (gap 20) over
    /// it, every column alike.
    fn layered_box(rung: u8, ground: i32) -> vd_terrain::lattice::SampleBox {
        use vd_terrain::lattice::{BOX_CELLS, BOX_EDGE, SampleBox, Site};
        let mut cells = vec![
            vd_terrain::chunk::Cell {
                stratum: vd_terrain::strata::Stratum::Air,
                gap: 20,
            };
            BOX_CELLS
        ];
        for c in BOX_LO..=BOX_HI {
            for b in BOX_LO..=BOX_HI {
                for a in BOX_LO..=BOX_HI {
                    if c < ground {
                        cells[SampleBox::index(a, b, c)] = vd_terrain::chunk::Cell {
                            stratum: vd_terrain::strata::Stratum::Granite,
                            gap: -20,
                        };
                    }
                }
            }
        }
        SampleBox {
            key: ChunkKey {
                face: Face::PosX,
                rung,
                x: 0,
                y: 0,
                z: 0,
            },
            cells,
            sites: vec![
                Site {
                    face: 0,
                    i: 0,
                    j: 0
                };
                BOX_EDGE * BOX_EDGE
            ],
            dirs: vec![Default::default(); BOX_EDGE * BOX_EDGE],
        }
    }

    /// ★ THE SEALED HOLLOWS ARE DRAWN AS ROCK (ruling B22 step 2): a pocket of air under rock in
    /// its own column becomes rock of the stratum over it; the open air over the ground stays; a
    /// hollow at the box's top, whose roof would be in the chunk above, stays; a box with no
    /// hollow, and a rung that carves nothing, give no copy.
    #[test]
    fn a_sealed_hollow_is_drawn_as_rock_and_the_open_air_is_kept() {
        use vd_terrain::lattice::SampleBox;
        let body = home_planet();
        // A ground at layer 40 with a pocket at layers 10–12 under columns (5..=7, 5..=7).
        let mut samples = layered_box(0, 40);
        for c in 10..=12 {
            for b in 5..=7 {
                for a in 5..=7 {
                    samples.cells[SampleBox::index(a, b, c)].gap = 30;
                }
            }
        }
        assert!(has_sealed_hollow(&samples));
        let sealed = sealed_hollows(&body, &samples).expect("rung 0 carves, and it holds a hollow");
        assert!(!has_sealed_hollow(&sealed));
        let pocket = sealed.cells[SampleBox::index(6, 6, 11)];
        assert_eq!(pocket.gap, -1);
        assert_eq!(pocket.stratum, vd_terrain::strata::Stratum::Granite);
        // The open air over the ground and the rock itself are as they were.
        assert_eq!(sealed.cells[SampleBox::index(6, 6, 50)].gap, 20);
        assert_eq!(sealed.cells[SampleBox::index(6, 6, 30)].gap, -20);
        // Every cell outside the pocket is untouched.
        let changed = samples
            .cells
            .iter()
            .zip(sealed.cells.iter())
            .filter(|(before, after)| before != after)
            .count();
        assert_eq!(changed, 27);
        // A box with no hollow gives no copy; a hollow at the box's top with its roof beyond the
        // box is not sealed here.
        let ground_only = layered_box(0, 40);
        assert!(sealed_hollows(&body, &ground_only).is_none());
        let mut roofless = layered_box(0, BOX_HI + 1);
        roofless.cells[SampleBox::index(3, 3, BOX_HI)].gap = 5;
        assert!(!has_sealed_hollow(&roofless));
        // A rung too coarse to carve gives no copy, whatever its cells hold.
        let coarse_rung = (0..body.ladder().rungs)
            .find(|r| {
                !vd_terrain::carve::tubes_carve_at(&body, *r)
                    & !vd_terrain::carve::caverns_carve_at(&body, *r)
            })
            .expect("a rung that carves nothing");
        let mut coarse = layered_box(coarse_rung, 40);
        coarse.cells[SampleBox::index(6, 6, 11)].gap = 30;
        assert!(has_sealed_hollow(&coarse));
        assert!(sealed_hollows(&body, &coarse).is_none());
    }

    /// ★ A RE-REQUEST AT THE SAME PRIORITY LEAVES THE QUEUE ALONE (ruling B22 step 2): the
    /// engine asks for every wanted chunk not yet resident on every frame; the lane re-keys a
    /// waiting job only when its priority changed.
    #[test]
    fn a_re_request_at_the_same_priority_does_not_touch_the_queue() {
        use std::sync::atomic::{AtomicU64, Ordering};
        /// Workers that keep every job waiting and count the re-keys.
        struct Counting(InlineWorkers, Arc<AtomicU64>);
        impl ChunkWorkers for Counting {
            fn submit(&mut self, _job: ChunkJob) {}
            fn drain(&mut self, out: &mut Vec<ChunkReady>, max: usize) {
                self.0.drain(out, max);
            }
            fn cancel(&mut self, _realm: RealmId, _key: ChunkKey) {}
            fn reprioritise(&mut self, _realm: RealmId, _key: ChunkKey, _priority: u32) {
                self.1.fetch_add(1, Ordering::Relaxed);
            }
            fn built(&self) -> BuildCount {
                self.0.built()
            }
        }
        let rekeys = Arc::new(AtomicU64::new(0));
        let mut lane = ChunkLane::new(
            Box::new(Counting(InlineWorkers::default(), Arc::clone(&rekeys))),
            77,
        );
        lane.state_surface(planet(), &surface(77), Some(&charter()), &look());
        let k0 = surface_key(&home_planet(), 0, 300, 700);
        lane.request(planet(), k0, 5);
        lane.request(planet(), k0, 5);
        lane.request(planet(), k0, 5);
        assert_eq!(
            rekeys.load(Ordering::Relaxed),
            0,
            "the same priority: no re-key"
        );
        lane.request(planet(), k0, 4);
        assert_eq!(
            rekeys.load(Ordering::Relaxed),
            1,
            "a new priority: one re-key"
        );
        lane.request(planet(), k0, 4);
        assert_eq!(rekeys.load(Ordering::Relaxed), 1);
        assert_eq!(lane.pending_count(), 1);
        assert!(lane.poll(8).is_empty(), "nothing was built");
        assert_eq!(lane.built().chunks, 0);
        lane.release(planet(), k0);
        assert_eq!(lane.pending_count(), 0);
    }

    /// ★ THE LAND LATENCY (ruling B380): a piece asked at the path's class is stamped at the frame's moment, a piece moved
    /// into that class at the moment it moved, and the harvest reads the median of their latencies over the window; a
    /// piece asked at another class, one moved out of the path's, and one released carry no reading, and a harvest that
    /// lands none leaves the last one standing.
    #[test]
    fn the_land_latency_is_read_from_the_request_at_the_path_s_class_to_the_harvest() {
        let mut lane = lane();
        lane.state_surface(planet(), &surface(77), Some(&charter()), &look());
        let body = home_planet();
        let margin = 2u32 << 30;
        let k0 = surface_key(&body, 4, 300, 700);
        let k1 = surface_key(&body, 4, 310, 700);
        let k2 = surface_key(&body, 4, 320, 700);
        let k3 = surface_key(&body, 4, 330, 700);
        let k4 = surface_key(&body, 4, 340, 700);
        assert_eq!(lane.land_latency_s(), None);
        lane.set_clock(1.0, 10.0);
        lane.request(planet(), k0, 0);
        lane.request(planet(), k1, margin);
        lane.request(planet(), k2, margin);
        assert_eq!(lane.asked_at.len(), 1, "only the path's class is stamped");
        // Moved into the path's class half a second later: stamped then.
        lane.set_clock(1.5, 10.0);
        lane.request(planet(), k2, 5);
        assert_eq!(lane.asked_at.get(&(planet(), k2)), Some(&1.5));
        // A piece released while building leaves no stamp behind.
        lane.request(planet(), k3, 0);
        lane.release(planet(), k3);
        assert!(!lane.asked_at.contains_key(&(planet(), k3)));
        lane.set_clock(2.0, 10.0);
        let landed = lane.poll(8);
        assert_eq!(landed.len(), 3);
        // k0 took a second, k2 half of one; k1 was never measured.
        assert_eq!(lane.land_latency_s(), Some(0.75));
        assert!(lane.asked_at.is_empty());
        // A piece moved OUT of the path's class is measured no more; its landing leaves the reading as it stood.
        lane.request(planet(), k4, 0);
        lane.request(planet(), k4, margin);
        assert!(lane.asked_at.is_empty());
        lane.set_clock(9.0, 10.0);
        assert_eq!(lane.poll(8).len(), 1);
        assert_eq!(lane.land_latency_s(), Some(0.75));
        // A realm forgotten drops its stamps.
        lane.request(planet(), surface_key(&body, 4, 350, 700), 0);
        assert_eq!(lane.asked_at.len(), 1);
        lane.forget(planet());
        assert!(lane.asked_at.is_empty());
    }

    #[test]
    fn the_lane_builds_holds_and_releases_chunks_of_every_rung() {
        let mut lane = lane();
        let body = home_planet();
        // No body yet: refused and counted.
        let k0 = surface_key(&body, 0, 300, 700);
        lane.request(planet(), k0, 0);
        assert_eq!(lane.counters().no_body, 1);
        lane.state_surface(planet(), &surface(77), Some(&charter()), &look());
        // Outside the ladder: refused.
        lane.request(
            planet(),
            ChunkKey {
                face: Face::PosX,
                rung: 0,
                x: -1,
                y: 0,
                z: 0,
            },
            0,
        );
        assert_eq!(lane.counters().outside, 1);
        // A second request of the same key is not queued twice.
        lane.request(planet(), k0, 0);
        lane.request(planet(), k0, 0);
        assert!(lane.holds(planet(), k0));
        assert!(!lane.is_resident(planet(), k0));
        assert_eq!(lane.counters().submitted, 1);
        // A second rung beside the first: served (step 2 — every rung at once).
        let k3 = surface_key(&body, 3, 30, 70);
        lane.request(planet(), k3, 0);
        assert!(lane.holds(planet(), k3));
        assert_eq!(lane.counters().submitted, 2);
        // Harvest: both chunks are resident, each with geometry relative to its origin.
        let ready = lane.poll(8);
        assert_eq!(ready.len(), 2);
        assert_eq!(ready[0].realm, planet());
        let mut got: Vec<ChunkKey> = ready.iter().map(|r| r.geometry.key).collect();
        got.sort();
        let mut want = vec![k0, k3];
        want.sort();
        assert_eq!(got, want);
        assert_eq!(lane.resident(planet()), want);
        assert!(lane.is_resident(planet(), k0));
        assert!(lane.is_resident(planet(), k3));
        assert_eq!(lane.counters().harvested, 2);
        // The build count and the harvest cap (M8-2a): two built, no poll filled its cap of 8.
        assert_eq!(
            lane.built(),
            BuildCount {
                chunks: 2,
                nanos: 0,
                peak_nanos: 0,
                peak_key: None
            }
        );
        assert_eq!(lane.counters().harvest_full, 0);
        // Two rung-0 chunks read their parents through the cache: some built, none waited; the
        // cache is the lane's own.
        assert!(lane.parent_stats().builds > 0);
        assert_eq!(lane.parent_stats().waits, 0);
        assert_eq!(lane.parents().stats(), lane.parent_stats());
        // A request of a chunk already resident changes nothing.
        lane.request(planet(), k0, 9);
        assert_eq!(lane.counters().submitted, 2);
        // A poll with a cap of zero harvests nothing and counts no full cap.
        assert!(lane.poll(0).is_empty());
        assert_eq!(lane.counters().harvest_full, 0);
        assert!(lane.poll(8).is_empty());
        // Release both; a chunk released while building is never handed out.
        lane.release(planet(), k0);
        lane.release(planet(), k3);
        assert!(!lane.holds(planet(), k0));
        lane.request(planet(), k3, 0);
        assert!(lane.holds(planet(), k3));
        assert!(!lane.is_resident(planet(), k3));
        lane.release(planet(), k3);
        assert!(lane.poll(8).is_empty());
        assert!(lane.resident(planet()).is_empty());
        // A bounded harvest: two chunks queued, one per poll.
        let k1 = surface_key(&body, 0, 301, 700);
        lane.request(planet(), k0, 0);
        lane.request(planet(), k1, 0);
        assert_eq!(lane.pending_count(), 2);
        let mut building = lane.pending_all();
        building.sort();
        assert_eq!(building, vec![(planet(), k0), (planet(), k1)]);
        assert_eq!(lane.poll(1).len(), 1);
        assert_eq!(lane.pending_count(), 1);
        assert_eq!(lane.poll(1).len(), 1);
        assert_eq!(lane.pending_count(), 0);
        // Both polls filled their cap of one; a re-request of a pending chunk re-keys it (the
        // inline workers have nothing waiting, so this is the seam's no-op).
        assert_eq!(lane.counters().harvest_full, 2);
        lane.request(planet(), k3, 7);
        lane.request(planet(), k3, 3);
        assert_eq!(lane.counters().submitted, 6);
        assert_eq!(lane.resident(planet()).len(), 2);
        // Releasing ONE of two keeps the other; another rung is served beside it.
        lane.release(planet(), k0);
        lane.request(planet(), k3, 0);
        assert!(lane.holds(planet(), k3));
        lane.release(planet(), k3);
        // A release of a chunk never held changes nothing.
        lane.release(planet(), k3);
        assert_eq!(lane.resident(planet()), vec![k1]);
        // Forgetting a realm withdraws what is still building: nothing is ever handed out for it.
        lane.request(planet(), k0, 0);
        lane.forget(planet());
        assert!(lane.poll(8).is_empty());
        assert_eq!(lane.pending_count(), 0);
        // The job and the finished chunk are plain data (their derives are exercised here).
        let job = ChunkJob {
            realm: planet(),
            body: Arc::new(home_planet()),
            key: k0,
            parents: Arc::new(ParentCache::default()),
            priority: 0,
            artifact: None,
            thin: false,
            snow: None,
            season: None,
            before: None,
        };
        assert!(format!("{:?}", job.clone()).contains("ChunkJob"));
        let mut inline = InlineWorkers::default();
        inline.submit(job);
        let mut out = Vec::new();
        inline.drain(&mut out, 8);
        assert_eq!(out.len(), 1);
        assert_eq!(inline.built().chunks, 1);
        assert!(format!("{:?}", inline.built()).contains("BuildCount"));
        assert_eq!(out[0].clone(), out[0]);
        assert!(format!("{:?}", out[0]).contains("ChunkReady"));
    }

    /// THE TRIM GATE (ruling S7-10): what the engine draws is the extractor's vertex, to the float's
    /// own rounding — the client moved nothing.
    #[test]
    fn the_geometry_is_the_extractors_positions_around_the_chunks_origin() {
        let body = home_planet();
        let key = surface_key(&body, 0, 300, 700);
        let g = geometry_of(&body, key).expect("in the band");
        let samples = sample_box(&body, None, key).expect("in the band");
        // The box the drawn mesh reads: its sealed hollows as rock (`sealed_hollows`).
        let samples = sealed_hollows(&body, &samples).unwrap_or(samples);
        let mesh = extract(&samples);
        assert_eq!(&g.triangles[..mesh.triangles.len()], &mesh.triangles[..]);
        assert!(g.vertices.len() >= mesh.vertices.len());
        assert_eq!(g.normals.len(), g.vertices.len());
        let mut worst = 0.0f64;
        for (v, rel) in mesh.vertices.iter().zip(g.vertices.iter()) {
            let p = vertex_position_m(&body, &samples, *v);
            let mut k = 0;
            while k < 3 {
                let drawn = g.origin_m[k] + f64::from(rel[k]);
                worst = worst.max((drawn - p[k]).abs());
                k += 1;
            }
            // Relative to the origin, a chunk is at most 62 m wide: the float holds micrometres.
            assert!(rel.iter().all(|c| c.abs() < 2.0 * CHUNK_EDGE as f32));
        }
        assert!(
            worst < 1e-4,
            "the drawn vertex is the extractor's: {worst} m"
        );
        // The origin is the middle cell's centre, on the body's radius scale.
        let r = (g.origin_m[0] * g.origin_m[0]
            + g.origin_m[1] * g.origin_m[1]
            + g.origin_m[2] * g.origin_m[2])
            .sqrt();
        assert!((r - body.ladder().radius_m()).abs() < 20_000.0, "{r}");
        // Every normal is unit length and points away from the planet on a surface chunk (rock
        // below, air above): the dot with the outward direction is positive for most.
        let mut outward = 0;
        for (n, rel) in g.normals.iter().zip(g.vertices.iter()) {
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            assert!((len - 1.0).abs() < 1e-3, "{n:?}");
            let p = [
                g.origin_m[0] + f64::from(rel[0]),
                g.origin_m[1] + f64::from(rel[1]),
                g.origin_m[2] + f64::from(rel[2]),
            ];
            // Branchless (HR5): on the earth-like home every normal of this chunk faces outward,
            // so an `if` here would carry an arm no world reaches.
            let dot = f64::from(n[0]) * p[0] + f64::from(n[1]) * p[1] + f64::from(n[2]) * p[2];
            outward += usize::from(dot > 0.0);
        }
        let total = g.normals.len();
        assert!(outward * 2 > total, "{outward} of {total} face outward");
        // A key outside the body: none.
        assert_eq!(
            geometry_of(
                &body,
                ChunkKey {
                    face: Face::PosX,
                    rung: 99,
                    x: 0,
                    y: 0,
                    z: 0
                }
            ),
            None
        );
    }

    #[test]
    fn smooth_normals_average_the_adjoining_faces_and_leave_an_unused_vertex_at_zero() {
        // A square in the a–b plane, cut into two triangles, both facing +c.
        let v = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [5.0, 5.0, 5.0],
        ];
        let n = smooth_normals(&v, &[[0, 1, 2], [0, 2, 3]]);
        for nn in n.iter().take(4) {
            assert_eq!(*nn, [0.0, 0.0, 1.0]);
        }
        assert_eq!(
            n[4],
            [0.0, 0.0, 0.0],
            "an unused vertex keeps a zero normal"
        );
    }

    #[test]
    fn a_body_frame_point_undoes_the_rows_placement_and_facing() {
        // The planet sits at (100, 0, 0) turned a quarter turn about +Z; the eye at (100, 10, 0).
        let q = vd_core::glam::DQuat::from_rotation_z(std::f64::consts::FRAC_PI_2);
        let p = body_frame_point([100.0, 10.0, 0.0], [100.0, 0.0, 0.0], [q.x, q.y, q.z, q.w]);
        // In the body's frame the eye is at (10, 0, 0): the inverse quarter turn of (0, 10, 0).
        assert!((p[0] - 10.0).abs() < 1e-9, "{p:?}");
        assert!(p[1].abs() < 1e-9);
        assert!(p[2].abs() < 1e-9);
    }

    #[test]
    fn a_radial_meets_a_triangle_inside_it_and_on_its_edge_and_misses_it_beside() {
        let p0 = DVec3::new(100.0, -1.0, -1.0);
        let p1 = DVec3::new(100.0, 3.0, -1.0);
        let p2 = DVec3::new(100.0, -1.0, 3.0);
        // Through the inside: at the plane, 100 m out.
        let t = ray_triangle_m(DVec3::X, p0, p1, p2).expect("inside");
        assert!((t - 100.0).abs() < 1e-9, "{t}");
        // Along an edge (y = −1): still a crossing.
        let along = DVec3::new(100.0, -1.0, 1.0).normalize();
        assert!(ray_triangle_m(along, p0, p1, p2).is_some());
        // Beside the triangle: none. Parallel to it: none. Behind the centre: none.
        assert_eq!(
            ray_triangle_m(DVec3::new(100.0, 5.0, 5.0).normalize(), p0, p1, p2),
            None
        );
        assert_eq!(ray_triangle_m(DVec3::Y, p0, p1, p2), None);
        assert_eq!(ray_triangle_m(DVec3::NEG_X, p0, p1, p2), None);
    }

    #[test]
    fn two_triangles_on_one_radial_answer_the_nearer_one_and_a_tie_the_lower() {
        // A hand-built parent: two level triangles on the +x radial, at 100 m and 130 m, both
        // in bucket (0, 0).
        let tri = |r: f32| -> [[f32; 3]; 3] { [[r, -1.0, -1.0], [r, 3.0, -1.0], [r, -1.0, 3.0]] };
        let (near, far) = (tri(100.0), tri(130.0));
        // Both triangles in the bucket of cell (0, 0) and no other: the table's starts step from
        // 0 to 2 right after that cell.
        let one_bucket = |a: i32, b: i32, tris: Vec<u32>| -> (Vec<u32>, Vec<u32>) {
            let c = parent_bucket(a, b).expect("inside the box");
            let mut start = vec![0u32; (PARENT_CELLS * PARENT_CELLS) as usize + 1];
            let mut i = c + 1;
            while i < start.len() {
                start[i] = tris.len() as u32;
                i += 1;
            }
            (start, tris)
        };
        let (bucket_start, bucket_tris) = one_bucket(0, 0, vec![0, 1]);
        let pm = ParentMesh {
            rough: false,
            coarse: false,
            key: ChunkKey {
                face: Face::PosX,
                rung: 1,
                x: 0,
                y: 0,
                z: 0,
            },
            origin: DVec3::ZERO,
            positions: vec![near[0], near[1], near[2], far[0], far[1], far[2]],
            normals: vec![oct_encode([1.0, 0.0, 0.0]); 6],
            triangles: ParentTriangles::pack(vec![[0, 1, 2], [3, 4, 5]], 6),
            bucket_start: bucket_start.clone(),
            bucket_tris: bucket_tris.clone(),
        };
        // Asked near 128: the far one; near 102: the near one; at 115 (a tie): the lower.
        assert_eq!(pm.radial_hit_m(0, 0, DVec3::X, 128.0), Some(130.0));
        // The radial meets the mesh twice there (the relief's multi-sheet column), never in another cell.
        assert_eq!(pm.radial_crossings_m(0, 0, DVec3::X), vec![100.0, 130.0]);
        assert!(pm.radial_crossings_m(5, 5, DVec3::X).is_empty());
        assert_eq!(pm.radial_hit_m(0, 0, DVec3::X, 102.0), Some(100.0));
        assert_eq!(pm.radial_hit_m(0, 0, DVec3::X, 115.0), Some(100.0));
        // The same triangles the other way round meet the same tie the same way.
        let swapped = ParentMesh {
            rough: false,
            coarse: false,
            key: pm.key,
            origin: DVec3::ZERO,
            positions: vec![far[0], far[1], far[2], near[0], near[1], near[2]],
            // The far triangle shaded along Y, the near one along X (item 20).
            normals: vec![
                oct_encode([0.0, 1.0, 0.0]),
                oct_encode([0.0, 1.0, 0.0]),
                oct_encode([0.0, 1.0, 0.0]),
                oct_encode([1.0, 0.0, 0.0]),
                oct_encode([1.0, 0.0, 0.0]),
                oct_encode([1.0, 0.0, 0.0]),
            ],
            triangles: ParentTriangles::pack(vec![[0, 1, 2], [3, 4, 5]], 6),
            bucket_start,
            bucket_tris,
        };
        assert_eq!(swapped.radial_hit_m(0, 0, DVec3::X, 115.0), Some(100.0));
        // THE PARENT'S SHADE AT THE HIT (item 20): the near triangle's X, the far one's Y.
        let (near_hit, near_shade) = swapped.radial_hit(0, 0, DVec3::X, 102.0).expect("near");
        assert_eq!(near_hit, 100.0);
        assert!((near_shade - DVec3::X).length() < 1e-3, "{near_shade:?}");
        let (far_hit, far_shade) = swapped.radial_hit(0, 0, DVec3::X, 128.0).expect("far");
        assert_eq!(far_hit, 130.0);
        assert!((far_shade - DVec3::Y).length() < 1e-3, "{far_shade:?}");
    }

    #[test]
    fn a_vertex_on_the_face_edge_reads_the_field_from_both_faces() {
        let body = home_planet();
        let cache = ParentCache::default();
        // A chunk at the face's low x edge: its vertices at the edge read the field.
        let edge = surface_key(&body, 0, 0, 700);
        let g = geometry_with(&body, None, planet(), edge, &cache).expect("the edge chunk");
        assert!(g.morph_seam > 0, "no seam vertex on an edge chunk");
        let (fallbacks, vertices) = (g.morph_fallbacks, g.vertices.len() as u32);
        assert!(
            fallbacks * 100 < vertices,
            "{fallbacks} fallbacks of {vertices}"
        );
        let samples = sample_box(&body, None, edge).expect("in the band");
        let mesh = extract(&samples);
        let o = DVec3::from_array(g.origin_m);
        let mut checked = 0;
        for (v, m) in mesh.vertices.iter().zip(g.morph_targets().iter()) {
            if v[0] <= 0 {
                let t = o + DVec3::new(f64::from(m[0]), f64::from(m[1]), f64::from(m[2]));
                let dir = t.normalize();
                let field = vd_terrain::height::height_m(&body, [dir.x, dir.y, dir.z], 1);
                let radius = t.length();
                assert!((radius - field).abs() < 0.01, "{radius} vs {field}");
                checked += 1;
            }
        }
        assert!(checked > 0);
        // A chunk in the middle of the face has no seam vertex.
        let mid = geometry_with(
            &body,
            None,
            planet(),
            surface_key(&body, 0, 300, 700),
            &cache,
        )
        .expect("a middle chunk");
        assert_eq!(mid.morph_seam, 0);
    }

    #[test]
    fn the_parent_mesh_stands_within_the_sink_of_its_field_on_every_radial() {
        // THE SINK'S CLAIM, MEASURED: along every radial of a chunk's own vertices, the parent
        // mesh's hit and the coarser field stand apart by less than the two cells the sink adds
        // to the gap bound — the extractor's placement, read on the surface a radial meets, not
        // only at a vertex.
        let body = home_planet();
        let cache = ParentCache::default();
        let mut worst: f64 = 0.0;
        let mut measured = 0;
        let mut over = 0usize;
        for (x, y) in [(300, 700), (301, 700), (150, 350), (2506, 1781)] {
            let rung = if x > 1000 {
                5
            } else if x < 200 {
                1
            } else {
                0
            };
            let key = surface_key(&body, rung, x, y);
            let coarser = rung + 1;
            let samples = sample_box(&body, None, key).expect("in the band");
            // The box the drawn mesh reads: its sealed hollows as rock (`sealed_hollows`).
            let samples = sealed_hollows(&body, &samples).unwrap_or(samples);
            let mesh = extract(&samples);
            let parents: Vec<Arc<ParentMesh>> = parent_keys(&body, key)
                .into_iter()
                .filter_map(|p| cache.get(planet(), &body, None, p))
                .collect();
            for v in mesh.vertices.iter().step_by(7) {
                let p = vertex_position_m(&body, &samples, *v);
                let pv = DVec3::new(p[0], p[1], p[2]);
                let len = pv.length();
                let dir = pv / len;
                let field = vd_terrain::height::height_m(&body, [dir.x, dir.y, dir.z], coarser);
                // The hit nearest the FIELD's own radius: the coarser surface, not a cave.
                let hit = parents.iter().fold(None, |best: Option<f64>, pm| {
                    let (a, b) = parent_cell(key, pm.key(), *v);
                    match (best, pm.radial_hit_m(a, b, dir, field)) {
                        (Some(b), Some(h)) if (h - field).abs() < (b - field).abs() => Some(h),
                        (None, Some(h)) => Some(h),
                        (b, _) => b,
                    }
                });
                // Branchless (HR5): a radial with no hit adds nothing.
                let met = hit.is_some();
                let gap = (hit.unwrap_or(field) - field).abs();
                let cells = f64::from(vd_seed::ladder::cell_m(coarser))
                    + f64::from(vd_seed::ladder::cell_m(rung));
                over += usize::from(gap > cells);
                worst = worst.max(gap);
                measured += usize::from(met);
            }
        }
        // ★ THE FEW RADIALS THAT DO NOT, RE-MEASURED 2026-09-21 on slice 8d step 1 (EACH BED ITS
        // OWN HARDNESS): 4 128 of the 4 134 radials stand inside the sink; SIX stand outside it,
        // the worst at 55.85 m. Half the bed tops stopped pulling, so the ground under this box
        // moved and more radials slip past the hill into a cave.
        //
        // The number moves at every stage that moves the ground, and it has moved seven times now:
        // SIX of 4 142 radials (worst 210.26 m) before the spectrum; NINETEEN of 5 284 (worst
        // 170.28 m) at 8a stage 1; THREE of 3 242 (worst 136.21 m) at stage 2; THIRTEEN of 6 180
        // (worst 128.91 m) at stage 3; FIFTEEN of 5 630 (worst 197.08 m) at stage 4; ONE of 4 476
        // (worst 31.29 m) at 8b stage 3, where the relief law halved the mountains and the caves
        // under this box with them; SIX of 4 134 (worst 55.85 m) here. The RADIAL COUNT is
        // the field's own roughness read back: a
        // smoother column carries more vertices over the parent's cells that answer a radial at
        // all, and the factor lowers the fine half of nine columns in ten.
        //
        // THE RESIDUE WAS ONE CLASS, MEASURED while it lasted: every outside hit stood BELOW its field
        // and inside the body's own CAVE BAND (8 m to 370 m under the surface) — the radial slipped
        // past the hill into a cave and reported the cave's depth, never a misplaced parent mesh.
        //
        // ⚠ OWED, THE OWNER'S CALL: whether a morph target should follow its parent into a cave at
        // all. ★ ANSWERED BY THE SEALED HOLLOWS (2026-09-28, ruling B22 step 2): the drawn meshes —
        // the chunk's and its parents' — read their boxes with the caves as rock, so no radial can
        // meet a cave. MEASURED: 0 of 2 744 radials outside the sink, the worst 4.14 m (before: 6 of
        // 4 134, the worst 55.85 m, every one in a cave); the radials are fewer because the caves'
        // own vertices are gone. With no residue left, the two cave discriminators that explained it
        // (below the field, inside the cave band) retire: `over` is nought, so each would read an
        // empty list.
        assert_eq!(
            over, 0,
            "{over} of {measured} radials outside the sink, the worst {worst:.2} m"
        );
        assert!(
            worst < 5.0,
            "the worst radial stands {worst:.2} m from its field"
        );
        assert!(measured > 1000, "{measured}");
    }

    #[test]
    fn a_parent_mesh_answers_the_radials_over_its_cells_nearest_the_asked_radius() {
        let body = home_planet();
        let key = surface_key(&body, 1, 150, 350);
        let pm = ParentMesh::build(&body, None, key).expect("the parent");
        assert_eq!(pm.key(), key);
        assert!(pm.triangle_count() > 0);
        // Every vertex of the parent's own mesh is met by its own radial, at its own radius,
        // within the cell it lies in (a vertex is on its triangles).
        let samples = sample_box(&body, None, key).expect("in the band");
        // The box the drawn mesh reads: its sealed hollows as rock (`sealed_hollows`).
        let samples = sealed_hollows(&body, &samples).unwrap_or(samples);
        let mesh = extract_all_edges(&samples);
        let q = i32::from(vd_terrain::VERTEX_QUANTUM as i16);
        let mut met = 0;
        for v in mesh.vertices.iter().step_by(41) {
            let p = vertex_position_m(&body, &samples, *v);
            let p = DVec3::new(p[0], p[1], p[2]);
            let (a, b) = (i32::from(v[0]).div_euclid(q), i32::from(v[1]).div_euclid(q));
            let r = p.length();
            let hit = pm.radial_hit_m(a, b, p / r, r).expect("its own radial");
            assert!((hit - r).abs() < 1e-3, "{hit} vs {r}");
            met += 1;
        }
        assert!(met > 50);
        // A cell with no triangle: no hit. Out of the body: no parent.
        assert_eq!(pm.radial_hit_m(1000, 1000, DVec3::X, 1.0), None);
        let outside = ChunkKey { z: -1, ..key };
        assert!(ParentMesh::build(&body, None, outside).is_none());
    }

    #[test]
    fn the_parent_cache_shares_a_build_and_forgets_the_oldest() {
        let body = home_planet();
        let cache = ParentCache::default();
        assert!(cache.is_empty());
        let key = surface_key(&body, 1, 150, 350);
        let a = cache.get(planet(), &body, None, key).expect("built");
        let b = cache.get(planet(), &body, None, key).expect("cached");
        assert!(Arc::ptr_eq(&a, &b));
        assert_eq!(cache.len(), 1);
        // The same key inserted again keeps one entry (and one place in the order).
        cache.insert(planet(), key, Arc::clone(&a));
        assert_eq!(cache.len(), 1);
        // A key outside the body builds nothing and keeps nothing.
        assert!(
            cache
                .get(planet(), &body, None, ChunkKey { z: -1, ..key })
                .is_none()
        );
        assert_eq!(cache.len(), 1);
        // A hit refreshes its place: after the cap is passed by fresh keys, the hit one stays
        // and the oldest untouched one leaves.
        let second = ChunkKey { x: 151, ..key };
        let b2 = cache.get(planet(), &body, None, second).expect("built");
        let _ = cache
            .get(planet(), &body, None, key)
            .expect("hit, refreshed");
        let mut i = 0;
        while i < PARENT_CACHE_ENTRIES - 1 {
            cache.insert(
                planet(),
                ChunkKey {
                    x: 20_000 + i as i32,
                    ..key
                },
                Arc::clone(&a),
            );
            i += 1;
        }
        assert_eq!(cache.len(), PARENT_CACHE_ENTRIES);
        assert!(
            cache
                .get(planet(), &body, None, key)
                .is_some_and(|c| Arc::ptr_eq(&c, &a))
        );
        assert!(
            cache
                .get(planet(), &body, None, second)
                .is_some_and(|c| !Arc::ptr_eq(&c, &b2))
        );
        // The capacity is settable: a smaller bound drops the oldest at once.
        assert_eq!(cache.capacity(), PARENT_CACHE_ENTRIES);
        cache.set_capacity(PARENT_CACHE_ENTRIES + 10);
        assert_eq!(cache.capacity(), PARENT_CACHE_ENTRIES + 10);
        cache.set_capacity(PARENT_CACHE_ENTRIES);
        assert_eq!(cache.len(), PARENT_CACHE_ENTRIES);
        cache.set_capacity(0);
        assert_eq!(cache.capacity(), 1);
        assert_eq!(cache.len(), 1);
        cache.set_capacity(PARENT_CACHE_ENTRIES);
        // The bound: one more than the cap, and the first one is gone.
        let mut i = 0;
        while i < PARENT_CACHE_ENTRIES {
            cache.insert(
                planet(),
                ChunkKey {
                    x: 10_000 + i as i32,
                    ..key
                },
                Arc::clone(&a),
            );
            i += 1;
        }
        assert_eq!(cache.len(), PARENT_CACHE_ENTRIES);
        assert!(
            cache
                .get(planet(), &body, None, key)
                .is_some_and(|c| !Arc::ptr_eq(&c, &a))
        );
        // Forgetting a realm drops its meshes and nobody else's.
        cache.insert(RealmId::Planet(1), key, Arc::clone(&a));
        cache.forget(planet());
        assert_eq!(cache.len(), 1);
        cache.forget(RealmId::Planet(1));
        assert!(cache.is_empty());
    }

    #[test]
    fn the_parents_are_the_coarser_chunk_and_its_neighbour_on_the_side_faced() {
        let body = home_planet();
        let top = body.ladder().rungs - 1;
        assert!(parent_keys(&body, surface_key(&body, top, 3, 3)).is_empty());
        let even = ChunkKey {
            face: Face::PosX,
            rung: 0,
            x: 301,
            y: 700,
            z: 276,
        };
        // x odd faces +x, y even faces −y, z even faces down: eight parents.
        let ps = parent_keys(&body, even);
        assert_eq!(ps.len(), 8);
        assert_eq!((ps[0].rung, ps[0].x, ps[0].y, ps[0].z), (1, 150, 350, 138));
        let xs: BTreeSet<i32> = ps.iter().map(|p| p.x).collect();
        let ys: BTreeSet<i32> = ps.iter().map(|p| p.y).collect();
        let zs: BTreeSet<i32> = ps.iter().map(|p| p.z).collect();
        assert_eq!(xs, [150, 151].into_iter().collect());
        assert_eq!(ys, [349, 350].into_iter().collect());
        assert_eq!(zs, [137, 138].into_iter().collect());
        let odd = ChunkKey { z: 277, ..even };
        let zs: BTreeSet<i32> = parent_keys(&body, odd).iter().map(|p| p.z).collect();
        assert_eq!(zs, [138, 139].into_iter().collect(), "an odd z faces up");
        // At the band's floor, the face's edge and the band's top the outside is left out.
        assert_eq!(parent_keys(&body, ChunkKey { z: 0, ..even }).len(), 4);
        assert_eq!(parent_keys(&body, ChunkKey { x: 0, ..even }).len(), 4);
        let top_z = vd_terrain::digest::top_chunk_z(&body, 0);
        let top_parent = vd_terrain::digest::top_chunk_z(&body, 1);
        let at_top = ChunkKey { z: top_z, ..even };
        let ps = parent_keys(&body, at_top);
        assert!(ps.iter().all(|p| p.z <= top_parent));
        // The parent cell under a finer vertex: the finer chunk's cell halved, in the parent's
        // box — a low halo vertex of an even chunk reads the parent's halo column −1.
        assert_eq!(parent_cell(even, ps[0], [0, 0, 0]), (31, 0));
        let even_x = ChunkKey { x: 300, ..even };
        let parent = parent_keys(&body, even_x)[0];
        assert_eq!(parent_cell(even_x, parent, [-256, 0, 0]), (-1, 0));
        assert_eq!(parent_cell(even, parent, [62 * 256, 0, 0]), (62, 0));
    }

    #[test]
    fn the_morph_targets_stand_on_the_parent_mesh_and_neighbours_share_them() {
        let body = home_planet();
        let cache = ParentCache::default();
        let left = surface_key(&body, 0, 300, 700);
        let right = ChunkKey { x: 301, ..left };
        let gl = geometry_with(&body, None, planet(), left, &cache).expect("left");
        let gr = geometry_with(&body, None, planet(), right, &cache).expect("right");
        // Near nothing fell back to the field.
        let fallbacks = gl.morph_fallbacks;
        let vertices = gl.vertices.len() as u32;
        assert!(
            fallbacks * 100 < vertices,
            "{fallbacks} fallbacks of {vertices}"
        );
        // The two chunks share their parent builds: eight parents each, twelve at most in all.
        assert!(cache.len() <= 12, "{}", cache.len());
        // Every target lies ON a parent triangle: the radial through it meets the parent mesh
        // at its own radius.
        let parents: Vec<Arc<ParentMesh>> = parent_keys(&body, left)
            .into_iter()
            .filter_map(|p| cache.get(planet(), &body, None, p))
            .collect();
        let samples = sample_box(&body, None, left).expect("in the band");
        // The box the drawn mesh reads: its sealed hollows as rock (`sealed_hollows`).
        let samples = sealed_hollows(&body, &samples).unwrap_or(samples);
        let mesh = extract(&samples);
        let o = DVec3::from_array(gl.origin_m);
        let mut checked = 0;
        let mut deep = 0u32;
        for (v, m) in mesh.vertices.iter().zip(gl.morph_targets().iter()) {
            // The exact radial of the vertex (the target's own is rounded through f32).
            let p = vertex_position_m(&body, &samples, *v);
            let dir = DVec3::new(p[0], p[1], p[2]).normalize();
            let t = o + DVec3::new(f64::from(m[0]), f64::from(m[1]), f64::from(m[2]));
            let r = t.length();
            let on = parents.iter().any(|pm| {
                let (a, b) = parent_cell(left, pm.key(), *v);
                pm.radial_hit_m(a, b, dir, r)
                    .is_some_and(|h| (h - r).abs() < 0.01)
            });
            checked += u32::from(on);
            // ★ A VERTEX IN A CAVE READS THE FIELD BY RULE, and the builder does not count it as a
            // fallback (`missing & ((field − len).abs() <= reach_m)`). The test names the same rule
            // through the same function, so the two can never drift apart. Counted branch-free: the
            // sealed box holds none (below), so the old per-vertex check of a cave vertex's SHADE
            // (the parent's shade nearest its target, else the coarser field's) has no vertex here —
            // a synthetic test of that rule is owed (DEFERRED, THE SPEED STEP (5)).
            let len = DVec3::new(p[0], p[1], p[2]).length();
            let field = vd_terrain::height::height_m(&body, [dir.x, dir.y, dir.z], left.rung + 1);
            let reach = sink_m(&body, left.rung + 1);
            deep += u32::from(!on & ((field - len).abs() > reach));
        }
        // The extractor's own vertices; the skirts' targets are their tops' dropped.
        let targets = mesh.vertices.len() as u32;
        // ★ RE-MEASURED 2026-09-17 on slice 8a stage 4 (the cap-rock bench): the targets of this
        // box lie on a parent triangle but for TWO, which stand IN A CAVE; 0 are recorded fallbacks
        // and 0 stand on a box seam. None is none of the four — the claim is whole. (Stage 3 read
        // 8 572 of 8 579 with SEVEN in a cave; the bench moves the ground, so it moves which
        // vertices fall through it.)
        //
        // ★ THE CAVE ARM IS NAMED HERE FOR THE FIRST TIME, and a PROBE found it rather than an
        // argument. The builder's own rule is explicit: a vertex whose coarser field stands farther
        // than the SINK away is "a cave's own and reads the field by nature", so it is neither a
        // parent hit nor a counted fallback. The seven stand 26.42 m to 45.85 m UNDER their coarser
        // field — inside the body's own cave band — and their targets sit EXACTLY on that field
        // (a gap of 0.000 m). Six have no parent hit in their cell at all; the seventh's only hit is
        // 27.49 m below, which is the cave's far wall.
        //
        // This box held no such vertex on the earlier ground, so the two-way claim happened to hold.
        // The test now reads the SAME `sink_m` the builder reads, so the two can never drift apart.
        //
        // (2026-09-18, slice 8b stage 3, THE RELIEF LAW: the box now holds FOUR cave vertices, not
        // two, and the deepest stands 26.57 m under its field — still inside the body's own cave
        // band. The mountains halved, so more of this box's ground sits at the depth the caves are
        // carved at.)
        //
        // (2026-09-21, slice 8d step 1, EACH BED ITS OWN HARDNESS: the box now holds ONE cave
        // vertex, and it stands 30.49 m under its field — still inside the cave band. Half the bed
        // tops stopped pulling, so most of this box's ground rose off the depth the caves are
        // carved at.)
        //
        // (2026-09-15, the earlier reading: 4 489 of 4 493 on a parent triangle, four fallbacks.
        // Before the crust rule the same box held 8 189 targets and two fell into a CAVE MOUTH in
        // the parent.)
        //
        // ★ (2026-09-28, ruling B22 step 2, THE SEALED HOLLOWS ARE DRAWN AS ROCK: the drawn mesh
        // reads this box with its caves as rock, so the box holds NO cave vertex; the one of step 1,
        // 30.49 m under its field, is gone with its cave, and no target can follow a parent into a
        // cave any more.)
        let seam = gl.morph_seam;
        assert_eq!(
            checked + fallbacks + seam + deep,
            targets,
            "{checked} on the parent of {targets}, {fallbacks} fallbacks, {seam} on a seam, {deep} in a cave"
        );
        assert_eq!(seam, 0, "this box holds no seam vertex");
        assert_eq!(deep, 0, "the drawn box holds no cave vertex");
        // A vertex the two chunks share (the same world position) has the same target.
        let ol = DVec3::from_array(gl.origin_m);
        let or = DVec3::from_array(gr.origin_m);
        let mut shared = 0;
        let mut right_at: BTreeMap<[i64; 3], DVec3> = BTreeMap::new();
        for (v, m) in gr.vertices.iter().zip(gr.morph_targets().iter()) {
            let p = or + DVec3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2]));
            let k = [
                (p.x * 1000.0).round() as i64,
                (p.y * 1000.0).round() as i64,
                (p.z * 1000.0).round() as i64,
            ];
            right_at.insert(
                k,
                or + DVec3::new(f64::from(m[0]), f64::from(m[1]), f64::from(m[2])),
            );
        }
        for (v, m) in gl.vertices.iter().zip(gl.morph_targets().iter()) {
            let p = ol + DVec3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2]));
            let k = [
                (p.x * 1000.0).round() as i64,
                (p.y * 1000.0).round() as i64,
                (p.z * 1000.0).round() as i64,
            ];
            if let Some(tr) = right_at.get(&k) {
                let tl = ol + DVec3::new(f64::from(m[0]), f64::from(m[1]), f64::from(m[2]));
                assert!((tl - *tr).length() < 0.01, "{tl} vs {tr}");
                shared += 1;
            }
        }
        assert!(shared > 10, "{shared} shared vertices");
    }

    #[test]
    fn the_skirts_reach_the_sunk_coarser_ground_under_every_boundary_edge_facing_outward() {
        let body = home_planet();
        let key = surface_key(&body, 0, 300, 700);
        let samples = sample_box(&body, None, key).expect("in the band");
        // The box the drawn mesh reads: its sealed hollows as rock (`sealed_hollows`).
        let samples = sealed_hollows(&body, &samples).unwrap_or(samples);
        let mesh = extract(&samples);
        let g = geometry_of(&body, key).expect("the chunk");
        // The boundary edges of the extractor's mesh, by a count of their uses.
        let mut uses: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        for t in &mesh.triangles {
            for i in 0..3 {
                let (a, b) = (t[i], t[(i + 1) % 3]);
                *uses.entry((a.min(b), a.max(b))).or_insert(0) += 1;
            }
        }
        let boundary = uses.values().filter(|c| **c == 1).count();
        assert!(boundary > 100, "{boundary} boundary edges");
        // ★ ONE BOTTOM A BOUNDARY VERTEX (every skirt of this sealed box hangs down, below): the edges that meet at a
        // vertex share its bottom, and every edge still hangs its two triangles.
        let tops: BTreeSet<u32> = uses
            .iter()
            .filter(|(_, c)| **c == 1)
            .flat_map(|((a, b), _)| [*a, *b])
            .collect();
        assert_eq!(g.vertices.len(), mesh.vertices.len() + tops.len());
        assert_eq!(g.triangles.len(), mesh.triangles.len() + 2 * boundary);
        // Every skirt vertex hangs the skirt's drop under a top vertex along its radial — deeper than
        // the coarser rung sinks under this one, so a missing neighbour leaves no crack — keeps its
        // normal, and its morph target is the top's target dropped the same.
        let o = DVec3::from_array(g.origin_m);
        let drop = skirt_drop_m(&body, key.rung);
        assert!(
            drop > sink_m(&body, key.rung + 1),
            "{drop} m against the sink"
        );
        let ceiling = 2.0 * f64::from(vd_seed::ladder::cell_m(key.rung));
        assert!(drop >= ceiling);
        let (mut down, mut up) = (0u32, 0u32);
        let mut i = mesh.vertices.len();
        while i < g.vertices.len() {
            let q = o + DVec3::from(g.vertices[i].map(f64::from));
            // The top: the vertex of the base mesh at the same radial — the drop OVER the skirt
            // vertex under a sky-facing edge, the ceiling's two cells UNDER it over a ceiling's.
            let hang = |p: DVec3| -> f64 { (p - q).dot(p.normalize()) };
            let top = g.vertices[..mesh.vertices.len()]
                .iter()
                .enumerate()
                .find(|(_, v)| {
                    let p = o + DVec3::from(v.map(f64::from));
                    let along = (p - q).normalize().dot(p.normalize()).abs() > 0.999_999;
                    along & (((hang(p) - drop).abs() < 0.01) | ((hang(p) + ceiling).abs() < 0.01))
                })
                .map(|(j, _)| j)
                .expect("a top vertex over the skirt vertex");
            let p_top = o + DVec3::from(g.vertices[top].map(f64::from));
            let is_down = hang(p_top) > 0.0;
            down += u32::from(is_down);
            up += u32::from(!is_down);
            // Every skirt of this sealed box hangs DOWN (below), so its depth is the drop.
            let depth = drop;
            assert_eq!(g.normals[i], g.normals[top]);
            let (si, st) = (
                DVec3::from(g.sink_of(i).map(f64::from)),
                DVec3::from(g.sink_of(top).map(f64::from)),
            );
            assert!((si - st).length() < 1e-3);
            let mt = o + DVec3::from(g.morph_target(top).map(f64::from));
            let ms = o + DVec3::from(g.morph_target(i).map(f64::from));
            assert!(((mt - ms).length() - depth).abs() < 0.01);
            i += 1;
        }
        // This box's ground faces the sky and its hollows are sealed (`sealed_hollows`), so it holds
        // no cave roof: every skirt hangs down. (Before the sealing its caves' roofs rose; the
        // ceiling's own rule is `a_ceilings_skirt_hangs_up_and_a_grounds_hangs_down`.)
        assert!(down > 0, "{down} down");
        assert_eq!(up, 0, "{down} down, {up} up");
        // Every skirt triangle faces away from the chunk: its normal points away from the base
        // triangle's third corner (checked through the winding rule the builder applied).
        let mut outward = 0;
        for t in &g.triangles[mesh.triangles.len()..] {
            let p = |k: u32| o + DVec3::from(g.vertices[k as usize].map(f64::from));
            let n = (p(t[1]) - p(t[0])).cross(p(t[2]) - p(t[0]));
            // The strip is radial: its normal is across the radial, never along it.
            let radial = p(t[0]).normalize();
            let along = n.normalize().dot(radial);
            assert!(along.abs() < 0.2, "{along}");
            outward += 1;
        }
        assert_eq!(outward, 2 * boundary);
    }

    #[test]
    fn the_sink_is_the_gap_bound_plus_a_cell_of_each_rung_and_rung_zero_sinks_nowhere() {
        let body = home_planet();
        assert_eq!(sink_m(&body, 0), 0.0);
        let s1 = sink_m(&body, 1);
        let gap = body.dropped_bound_m(1) - body.dropped_bound_m(0);
        assert!((s1 - (gap + 2.0 + 1.0)).abs() < 1e-9, "{s1}");
        assert!(sink_m(&body, 3) > sink_m(&body, 1));
        // THE STAND-IN'S SINK (slice R1c): the next coarser rung's sink, nought at the top rung.
        let top = body.ladder().rungs - 1;
        assert_eq!(stand_in_sink_m(&body, 0), sink_m(&body, 1));
        assert_eq!(stand_in_sink_m(&body, top - 1), sink_m(&body, top));
        assert_eq!(stand_in_sink_m(&body, top), 0.0);
        // On a chunk: rung 0 carries zeros; rung 1 carries its radial times the sink.
        let g0 = geometry_of(&body, surface_key(&body, 0, 300, 700)).expect("rung 0");
        assert_eq!(g0.sink_m, 0.0);
        assert_eq!(g0.stand_in_sink_m, sink_m(&body, 1) as f32);
        assert!((0..g0.vertices.len()).all(|i| g0.sink_of(i) == [0.0, 0.0, 0.0]));
        let g1 = geometry_of(&body, surface_key(&body, 1, 150, 350)).expect("rung 1");
        assert_eq!(g1.morph_m.len(), g1.vertices.len());
        assert!((f64::from(g1.sink_m) - s1).abs() < 1e-3);
        let o = vd_core::glam::DVec3::from_array(g1.origin_m);
        for (i, v) in g1.vertices.iter().enumerate() {
            let s = g1.sink_of(i);
            let pv =
                o + vd_core::glam::DVec3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2]));
            let sv = vd_core::glam::DVec3::new(f64::from(s[0]), f64::from(s[1]), f64::from(s[2]));
            assert!((sv.length() - s1).abs() < 1e-3, "{} vs {s1}", sv.length());
            assert!(sv.normalize().dot(pv.normalize()) > 0.999_999);
        }
    }

    /// THE PACKING IS EXACT (step 5, ruling V16): the target the vector form carried — the hit's
    /// radial distance times the radial, less the origin, narrowed once — and the target the
    /// metre form reconstructs — the narrowed vertex plus its radial times the metre — differ by
    /// the narrowing alone. MEASURED here over every vertex of two chunks, with the bound the
    /// gate holds: under a tenth of a millimetre, a thousandth of the finest cell.
    #[test]
    fn the_morph_metre_reconstructs_the_target_vector_to_float_rounding() {
        let body = home_planet();
        let mut widest = 0.0f64;
        let mut counted = 0;
        for key in [
            surface_key(&body, 0, 300, 700),
            surface_key(&body, 1, 150, 350),
        ] {
            let g = geometry_of(&body, key).expect("the chunk");
            let o = vd_core::glam::DVec3::from_array(g.origin_m);
            for (i, v) in g.vertices.iter().enumerate() {
                // The vector form's target, as step 3 computed it: from the absolute position.
                let abs = o + vd_core::glam::DVec3::new(
                    f64::from(v[0]),
                    f64::from(v[1]),
                    f64::from(v[2]),
                );
                let len = abs.length();
                let dir = abs / len;
                let target_m = len + f64::from(g.morph_m[i]);
                let t = dir * target_m - o;
                let vector_form = [t.x as f32, t.y as f32, t.z as f32];
                let metre_form = g.morph_target(i);
                let mut k = 0;
                while k < 3 {
                    widest =
                        widest.max((f64::from(vector_form[k]) - f64::from(metre_form[k])).abs());
                    k += 1;
                }
                counted += 1;
            }
        }
        assert!(counted > 5_000, "{counted} vertices");
        assert!(widest < 1e-4, "the two forms differ by {widest} m");
    }

    /// The angle between two unit vectors, in 64-bit from the cross product (an `acos` of a
    /// 32-bit dot reads a rounding of 6e-8 as 3.5e-4 rad).
    fn angle_between(a: [f32; 3], b: [f32; 3]) -> f64 {
        let a = DVec3::new(f64::from(a[0]), f64::from(a[1]), f64::from(a[2]));
        let b = DVec3::new(f64::from(b[0]), f64::from(b[1]), f64::from(b[2]));
        a.cross(b).length().atan2(a.dot(b))
    }

    /// The coarse key two rungs up holds the fine chunk's volume (each axis quartered), agrees
    /// with two parent steps, and is refused past the top rung or off the coarser grid.
    #[test]
    fn the_coarse_key_holds_the_fine_chunk_and_stops_at_the_top() {
        let body = home_planet();
        let fine = surface_key(&body, 1, 150, 350);
        let coarse = coarse_key(&body, fine, 2).expect("two rungs up");
        assert_eq!((coarse.rung, coarse.x, coarse.y), (3, 37, 87));
        assert_eq!(coarse.z, fine.z.div_euclid(4));
        // One step agrees with the parent that holds the chunk.
        let one = coarse_key(&body, fine, 1).expect("one rung up");
        assert!(parent_keys(&body, fine).contains(&one));
        // Zero steps is the key itself.
        assert_eq!(coarse_key(&body, fine, 0), Some(fine));
        // Past the top rung: refused.
        let rungs = body.ladder().rungs;
        assert_eq!(coarse_key(&body, fine, rungs), None);
        assert_eq!(coarse_key(&body, fine, u8::MAX), None);
        // Off the grid: a key below zero stays below zero after the halving.
        let off = ChunkKey { z: -8, ..fine };
        assert_eq!(coarse_key(&body, off, 2), None);
    }

    /// The upload bytes: the packed stride times the vertices plus the indices at 16 bits for a
    /// chunk under 65 536 vertices, and at 32 bits past it.
    #[test]
    fn the_upload_bytes_follow_the_stride_and_the_index_width() {
        let body = home_planet();
        let g = geometry_of(&body, surface_key(&body, 1, 150, 350)).expect("rung 1");
        assert_eq!(
            g.upload_bytes(),
            g.vertices.len() as u64 * UPLOAD_VERTEX_BYTES + g.triangles.len() as u64 * 6
        );
        let mut wide = ChunkGeometry {
            key: g.key,
            origin_m: g.origin_m,
            morph_m: Vec::new(),
            morph_fallbacks: 0,
            morph_seam: 0,
            sink_m: 0.0,
            stand_in_sink_m: 0.0,
            vertices: vec![[0.0; 3]; 70_000],
            normals: Vec::new(),
            packed_normals: Vec::new(),
            morph_normals: Vec::new(),
            surface: Vec::new(),
            heights: Vec::new(),
            quarters: Vec::new(),
            detail_uv: Vec::new(),
            detail: None,
            radials: Vec::new(),
            triangles: vec![[0, 1, 2]],
            bounds: ([0.0; 3], [0.0; 3]),
            skirt_start: 0,
            field_level: NO_FIELD,
            built_on: None,
            rough: false,
            coarse: false,
            coarse_ground: false,
            canopy_wait: Vec::new(),
            own_ground: None,
            previous_m: Vec::new(),
            sea: SeaSheet::default(),
            dry: false,
            far: false,
            thinned: true,
            floor: None,
        };
        assert_eq!(wide.upload_bytes(), 70_000 * UPLOAD_VERTEX_BYTES + 12);
        wide.vertices.truncate(3);
        assert_eq!(wide.upload_bytes(), 3 * UPLOAD_VERTEX_BYTES + 6);
    }

    /// ★ THE PIECE'S OWN GROUND WORD (B373): a build on the coarse view reads its own ground on the 128 m view, one with no
    /// artifact or on the whole cache does not; that word makes the piece coarse AND incomplete, while a coarseness from
    /// its detail map or a parent's mesh alone leaves it complete; the rough ground is incomplete too.
    #[test]
    fn only_its_own_ground_on_the_coarse_view_makes_a_coarse_piece_incomplete() {
        let body = home_planet();
        let key = surface_key(&body, 1, 150, 350);
        let cache = crate::surface::tests::tiny_cache(planet(), 0, None);
        assert!(own_ground_coarse(&body, Some(&cache.coarse_view()), key));
        assert!(!own_ground_coarse(&body, None, key));
        let whole = geometry_of(&body, key).expect("rung 1");
        assert!(!(whole.coarse | whole.coarse_ground | whole.incomplete()));
        // A detail map that starts on a coarser ground (or a parent's mesh on it): coarse, complete.
        let mut detail_only = whole.clone();
        detail_only.coarse = true;
        mark_own_ground(&mut detail_only, false);
        assert_eq!(
            (detail_only.coarse, detail_only.coarse_ground),
            (true, false)
        );
        assert!(!detail_only.incomplete());
        // Its own ground on the coarse view: coarse and incomplete.
        let mut own = whole.clone();
        mark_own_ground(&mut own, true);
        assert_eq!((own.coarse, own.coarse_ground), (true, true));
        assert!(own.incomplete());
        let rough = ChunkGeometry {
            rough: true,
            ..whole
        };
        assert!(rough.incomplete());
    }

    /// THE BYTE BUDGET (ruling V15 item 2): a budget under one chunk's bytes hands out exactly
    /// one chunk and counts the harvest as full; a budget past every chunk's bytes hands out what
    /// the count allows and counts full only at the count; an empty queue counts nothing.
    #[test]
    fn the_harvest_stops_within_its_byte_budget() {
        let mut lane = lane();
        let body = home_planet();
        lane.state_surface(planet(), &surface(77), Some(&charter()), &look());
        for x in 0..3 {
            lane.request(planet(), surface_key(&body, 0, 302 + x, 700), 0);
        }
        let one = lane.poll_within(8, 1);
        assert_eq!(one.len(), 1);
        assert!(one[0].geometry.upload_bytes() > 1);
        assert_eq!(lane.counters().harvest_full, 1);
        let rest = lane.poll_within(8, u64::MAX);
        assert_eq!(rest.len(), 2);
        assert_eq!(lane.counters().harvest_full, 1);
        assert!(lane.poll_within(8, 1).is_empty());
        assert_eq!(lane.counters().harvest_full, 1);
        // The count bound within a wide budget still counts full.
        for x in 0..2 {
            lane.request(planet(), surface_key(&body, 0, 310 + x, 700), 0);
        }
        assert_eq!(lane.poll_within(2, u64::MAX).len(), 2);
        assert_eq!(lane.counters().harvest_full, 2);
    }

    /// The skirt start: every vertex before it is the surface's, every one from it a skirt copy of
    /// a surface vertex (its radial and normal equal), and the split is not at either end.
    #[test]
    fn the_skirt_start_splits_the_surface_from_the_skirt() {
        let body = home_planet();
        let g = geometry_of(&body, surface_key(&body, 1, 150, 350)).expect("rung 1");
        let start = g.skirt_start as usize;
        assert!(start > 0);
        assert!(start < g.vertices.len());
        let mut copied = 0usize;
        for i in start..g.vertices.len() {
            let same =
                (0..start).any(|j| g.normals[j] == g.normals[i] && g.radials[j] == g.radials[i]);
            copied += usize::from(same);
        }
        assert_eq!(copied, g.vertices.len() - start);
    }

    /// Every vertex a triangle uses has a unit normal. A zero one draws dark on the exact path
    /// (the shader's normalise of a zero) and LIT under the packed one (a zero folds to the
    /// square's centre, which unfolds to "up") — a whole-range change no tolerance allows. So
    /// the extractor may never hand a used vertex a zero normal: asserted over every rung of the
    /// home planet at four columns. (The black specks once blamed on this were the overlay's
    /// tick readout, refutation N-3; no zero normal was ever measured.)
    #[test]
    fn no_used_vertex_of_a_chunk_has_a_zero_normal() {
        let body = home_planet();
        let mut zero = 0usize;
        let mut total = 0usize;
        for rung in 0..body.ladder().rungs {
            for (x, y) in [(150, 350), (151, 350), (150, 351), (37, 88)] {
                let g = geometry_of(&body, surface_key(&body, rung, x >> rung, y >> rung))
                    .expect("in the ladder");
                assert_eq!(g.packed_normals.len(), g.normals.len());
                let mut used = vec![false; g.vertices.len()];
                for t in &g.triangles {
                    for i in t {
                        used[*i as usize] = true;
                    }
                }
                for (n, u) in g.normals.iter().zip(used.iter()) {
                    total += usize::from(*u);
                    zero += usize::from(*u) * usize::from(*n == [0.0, 0.0, 0.0]);
                }
            }
        }
        assert_eq!(
            zero, 0,
            "{zero} of {total} used vertices carry a zero normal"
        );
    }

    /// THE PACKED NORMAL (ruling V18): every normal of a real chunk unpacks within
    /// `OCT_NORMAL_STEP_RAD` of itself; the square's four quadrants, the lower hemisphere's fold,
    /// the axes and a zero normal each round-trip.
    #[test]
    fn the_packed_normal_unpacks_within_its_step_on_every_vertex() {
        let body = home_planet();
        let g = geometry_of(&body, surface_key(&body, 1, 150, 350)).expect("rung 1");
        let mut widest = 0.0f64;
        let mut widest_plain = 0.0f64;
        // The chunk's normals and twelve synthetic ones (both hemispheres, the axes, the
        // quadrants), so the fold's both arms run below.
        let s = 1.0 / 3.0f32.sqrt();
        let samples = [
            [s, s, s],
            [-s, s, s],
            [s, -s, s],
            [-s, -s, s],
            [s, s, -s],
            [-s, s, -s],
            [s, -s, -s],
            [-s, -s, -s],
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ];
        for n in g.normals.iter().copied().chain(samples) {
            let back = oct_decode(oct_encode(n));
            let angle = angle_between(n, back);
            assert!(
                angle <= OCT_NORMAL_STEP_RAD,
                "{n:?} -> {back:?}: {angle} rad"
            );
            widest = widest.max(angle);
            // The plain rounding of the folded coordinates, for the comparison the precise
            // search must win.
            let sum = n[0].abs() + n[1].abs() + n[2].abs();
            let (mut x, mut y) = (n[0] / sum, n[1] / sum);
            if n[2] < 0.0 {
                let (fx, fy) = ((1.0 - y.abs()) * sign_of(x), (1.0 - x.abs()) * sign_of(y));
                x = fx;
                y = fy;
            }
            widest_plain = widest_plain.max(angle_between(n, oct_decode([snorm16(x), snorm16(y)])));
        }
        // MEASURED on this chunk: 4.2e-5 rad precise against 6.3e-5 plain.
        eprintln!(
            "the packed normal's widest angle over a real chunk: {widest:.3e} rad (plain rounding \
             {widest_plain:.3e})"
        );
        // Strict: the precise search wins on this chunk by a third (4.2e-5 against 6.3e-5).
        assert!(widest < widest_plain, "{widest} >= {widest_plain}");
        assert!(widest <= OCT_NORMAL_STEP_RAD, "{widest} rad");
        assert_eq!(oct_encode([0.0, 0.0, 0.0]), [0, 0]);
        assert_eq!(oct_decode([0, 0]), [0.0, 0.0, 1.0]);
        assert_eq!(oct_encode([0.0, 0.0, -1.0]), [i16::MAX, i16::MAX]);
        assert_eq!(snorm16(2.0), i16::MAX);
        assert_eq!(snorm16(-2.0), -i16::MAX);
    }

    /// THE VERTEX'S RADIAL (step 5): every vertex's narrowed radial stands within
    /// `RADIAL_STEP_RAD` of the exact one, and a skirt vertex carries its top's.
    #[test]
    fn the_narrowed_radial_stands_within_its_step_of_the_exact_one() {
        let body = home_planet();
        let g = geometry_of(&body, surface_key(&body, 1, 150, 350)).expect("rung 1");
        assert_eq!(g.radials.len(), g.vertices.len());
        let mut widest = 0.0f64;
        for i in 0..g.vertices.len() {
            let exact = g.radial(i);
            let r = g.radials[i];
            let narrowed =
                DVec3::new(f64::from(r[0]), f64::from(r[1]), f64::from(r[2])).normalize();
            widest = widest.max(exact.dot(narrowed).clamp(-1.0, 1.0).acos());
        }
        assert!(widest <= RADIAL_STEP_RAD, "{widest} rad");
    }

    #[test]
    fn the_morph_targets_stand_on_the_coarser_surface_and_the_top_rung_is_its_own() {
        let body = home_planet();
        let key = surface_key(&body, 0, 300, 700);
        let g = geometry_of(&body, key).expect("the golden chunk");
        assert_eq!(g.morph_m.len(), g.vertices.len());
        // THE BOUNDS hold every vertex, every target and every sunk position, on a chunk that
        // sinks (rung 1) as on one that does not; the worker's box is the measured box; an empty
        // geometry has none.
        for g in [
            &g,
            &geometry_of(&body, surface_key(&body, 1, 150, 350)).expect("rung 1"),
        ] {
            let (lo, hi) = g.bounds;
            assert_eq!(g.bounds, g.measure_bounds());
            for (i, v) in g.vertices.iter().enumerate() {
                let t = g.morph_target(i);
                let s = g.sink_of(i);
                let mut k = 0;
                while k < 3 {
                    assert!(lo[k] <= v[k]);
                    assert!(v[k] <= hi[k]);
                    assert!(lo[k] <= t[k]);
                    assert!(t[k] <= hi[k]);
                    assert!(lo[k] <= v[k] - s[k]);
                    assert!(v[k] - s[k] <= hi[k]);
                    let r = g.ramp_start(i);
                    assert!(lo[k] <= r[k]);
                    assert!(r[k] <= hi[k]);
                    k += 1;
                }
            }
        }
        let empty = ChunkGeometry {
            key,
            origin_m: g.origin_m,
            morph_m: Vec::new(),
            morph_fallbacks: 0,
            morph_seam: 0,
            sink_m: 0.0,
            stand_in_sink_m: 0.0,
            vertices: Vec::new(),
            normals: Vec::new(),
            packed_normals: Vec::new(),
            morph_normals: Vec::new(),
            surface: Vec::new(),
            heights: Vec::new(),
            quarters: Vec::new(),
            detail_uv: Vec::new(),
            detail: None,
            radials: Vec::new(),
            triangles: Vec::new(),
            bounds: ([0.0; 3], [0.0; 3]),
            skirt_start: 0,
            field_level: NO_FIELD,
            built_on: None,
            rough: false,
            coarse: false,
            coarse_ground: false,
            canopy_wait: Vec::new(),
            own_ground: None,
            previous_m: Vec::new(),
            sea: SeaSheet::default(),
            dry: false,
            far: false,
            thinned: true,
            floor: None,
        };
        assert_eq!(empty.measure_bounds(), ([0.0; 3], [0.0; 3]));
        assert!(empty.morph_targets().is_empty());
        // The gap between a vertex and its target is radial and within the octave dropped between
        // rung 0 and rung 1 — the recipe's own bound — plus a cell of each rung for the two
        // extractors' placement, and at least one target differs.
        let bound = (body.dropped_bound_m(1) - body.dropped_bound_m(0)) + 3.0;
        let o = vd_core::glam::DVec3::from_array(g.origin_m);
        let mut moved = 0;
        let mut on_surface = 0;
        for (v, m) in g.vertices.iter().zip(g.morph_targets().iter()) {
            let pv =
                o + vd_core::glam::DVec3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2]));
            let pm =
                o + vd_core::glam::DVec3::new(f64::from(m[0]), f64::from(m[1]), f64::from(m[2]));
            let radial = pv.normalize();
            let gap = pm - pv;
            let along = gap.dot(radial);
            let across = (gap - radial * along).length();
            assert!(across < 0.01, "{across} m across the radial");
            // The bound holds for a SURFACE vertex; a vertex of a sealed cave under the surface
            // (the world has them) morphs to the parent's surface above it, as far as that is.
            let surface = vd_terrain::height::height_m(&body, [radial.x, radial.y, radial.z], 0);
            let on = (pv.length() - surface).abs() < 2.0;
            on_surface += i32::from(on);
            // Branchless (HR5): a cave vertex's limit is beyond any target.
            let limit = bound + 0.01 + (1.0 - f64::from(u8::from(on))) * 1.0e9;
            assert!(along.abs() <= limit, "{along} m along, bound {bound}");
            moved += i32::from(on & (along.abs() > 1e-3));
        }
        assert!(on_surface > 100, "{on_surface}");
        assert!(moved > 0);
        let top = body.ladder().rungs - 1;
        // The top rung is ONE CHUNK a face edge since 2026-09-15, so the face's only column is (0, 0).
        let top_key = surface_key(&body, top, 0, 0);
        let g = geometry_of(&body, top_key).expect("the top chunk");
        assert!(g.morph_m.iter().all(|m| *m == 0.0));
        assert_eq!(g.morph_targets(), g.vertices);
    }

    #[test]
    fn the_eye_surface_reads_the_recipe_under_the_eye_and_refuses_the_centre() {
        let body = home_planet();
        let d = vd_seed::bend::normalize([1.0, 0.31, -0.22]);
        let dir = [d[0], d[1], d[2]];
        let surface = vd_terrain::height::height_m(&body, dir, 0);
        let eye = [
            d[0] * (surface + 3.4),
            d[1] * (surface + 3.4),
            d[2] * (surface + 3.4),
        ];
        let read = eye_surface(&body, None, eye).expect("a direction");
        assert_eq!(eye_surface(&body, None, eye), Some(read));
        assert!((read.surface_m - surface).abs() < 1e-6, "{read:?}");
        assert!((read.altitude_m - 3.4).abs() < 1e-6, "{read:?}");
        assert_eq!(
            read.biome,
            vd_terrain::height::biome_at(&body, dir, surface)
        );
        assert_eq!(eye_surface(&body, None, [0.0, 0.0, 0.0]), None);
        assert_eq!(eye_surface(&body, None, [f64::NAN, 0.0, 0.0]), None);
    }

    /// ★ THE HOME MOON'S ARTIFACT IN THREE AMOUNTS (2026-09-24, the drawn ground): the head alone,
    /// the head and its pyramid, and all of it with the tiles of one face — the three states a
    /// realm's cache passes through while its parts land.
    fn moon_caches() -> (BodyDefinition, [ArtifactCache; 3]) {
        use crate::artifact_book::ArtifactReceiver;
        use vd_terrain::home::{
            HOME_MOON_SEED, HOME_SYSTEM_AGE_YR, home_moon, home_moon_solve_words,
        };
        use vd_terrain::solve::Schedule;
        use vd_wire::channels::BulkMsg;
        let moon = home_moon();
        let lattice = moon.macro_lattice().expect("a lattice");
        let words = home_moon_solve_words();
        let (state, facies, _) =
            crate::test_solves::solved(&moon, &words, Schedule::standard(HOME_SYSTEM_AGE_YR));
        let climate =
            vd_terrain::climate::climate(&moon, &lattice, &words, &state.z, Some(state.sea_view()));
        let artifact =
            vd_terrain::artifact::Artifact::of(&state, &facies, &climate, words.water_km3 > 0);
        let realm = RealmId::Planet(HOME_MOON_SEED);
        let mut rx = ArtifactReceiver::default();
        rx.accept(BulkMsg::ArtifactHead {
            realm,
            world_tag: 9,
            version: artifact.version,
            edge: artifact.edge,
            digest: artifact.digest(),
            tiles_per_edge: artifact.tiles_per_edge(),
            levels: artifact.pyramid.len() as u32,
            sea_m: artifact.sea_m,
            coast_parts: 0,
            low_m: drawn_of(&artifact).0,
            high_m: drawn_of(&artifact).1,
            wind_parts: 0,
            records: false,
        });
        let head = rx.book().get(realm).cloned().expect("a head");
        for (k, level) in artifact.pyramid.iter().enumerate().rev() {
            rx.accept(BulkMsg::ArtifactPyramid {
                realm,
                level: k as u32 + 1,
                part: 0,
                parts: 1,
                z_m: level.clone(),
                water_m: artifact.pyramid_water[k].clone(),
            });
        }
        let pyramid = rx.book().get(realm).cloned().expect("a pyramid");
        for tx in 0..artifact.tiles_per_edge() {
            for ty in 0..artifact.tiles_per_edge() {
                rx.accept(BulkMsg::ArtifactTile {
                    realm,
                    face: Face::PosX.index(),
                    tx,
                    ty,
                    rows: artifact.tile(Face::PosX, tx, ty).to_bytes(),
                });
            }
        }
        let whole = rx.book().get(realm).cloned().expect("the tiles");
        (moon, [head, pyramid, whole])
    }

    /// A direction on the face whose tiles land in [`moon_caches`].
    const MOON_DIR: [f64; 3] = [0.957_826, 0.201_144, -0.124_518];

    #[test]
    fn the_coarser_fields_normal_faces_out_and_is_absent_where_no_row_answers() {
        let (moon, [head, _, whole]) = moon_caches();
        let dir = DVec3::from_array(vd_seed::bend::normalize(MOON_DIR));
        let n = field_normal(&moon, Some(&whole), dir, 1).expect("the tiles answer");
        assert!((n.length() - 1.0).abs() < 1e-9, "{n:?}");
        assert!(n.dot(dir) > 0.0, "the normal faces out: {n:?}");
        // The recipe's own relief (no artifact) answers too; a head alone answers nothing.
        assert!(field_normal(&moon, None, dir, 1).is_some());
        assert_eq!(field_normal(&moon, Some(&head), dir, 1), None);
    }

    #[test]
    fn a_skirt_reaches_past_the_coarser_sink_and_the_top_rung_hangs_the_least() {
        let body = home_planet();
        let top = body.ladder().rungs - 1;
        for rung in 0..top {
            let cell = f64::from(vd_seed::ladder::cell_m(rung));
            assert_eq!(
                skirt_drop_m(&body, rung),
                (2.0 * cell).max(sink_m(&body, rung + 1) + cell)
            );
        }
        assert_eq!(
            skirt_drop_m(&body, top),
            2.0 * f64::from(vd_seed::ladder::cell_m(top))
        );
    }

    /// ★ A CEILING'S SKIRT HANGS UP INTO THE ROCK (2026-09-24): one triangle whose face turns to the
    /// body's centre — a cave's roof, a tunnel's ceiling — is all boundary; each of its three edges
    /// hangs a skirt OUTWARD from the centre, never down into the open space under it; the same
    /// triangle wound to face the sky hangs its skirts down. The side is the surface's, read from the
    /// vertices' normals as the build derives them (`smooth_normals` over the triangles).
    #[test]
    fn a_ceilings_skirt_hangs_up_and_a_grounds_hangs_down() {
        let skirted = |tri: [u32; 3]| -> ChunkGeometry {
            let vertices = vec![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            let normals = smooth_normals(&vertices, &[tri]);
            let mut g = ChunkGeometry {
                key: surface_key(&home_planet(), 0, 300, 700),
                origin_m: [1_000_000.0, 0.0, 0.0],
                morph_m: vec![0.0; 3],
                morph_fallbacks: 0,
                morph_seam: 0,
                sink_m: 0.0,
                stand_in_sink_m: 0.0,
                // A small triangle across the radial +X, a metre on a side.
                vertices,
                normals,
                packed_normals: vec![[0, 0]; 3],
                morph_normals: vec![[0, 0]; 3],
                surface: vec![[0, 0, 0, 0]; 3],
                heights: vec![0.0; 3],
                quarters: vec![0; 3],
                detail_uv: Vec::new(),
                detail: None,
                radials: vec![[1.0, 0.0, 0.0]; 3],
                triangles: vec![tri],
                bounds: ([0.0; 3], [0.0; 3]),
                skirt_start: 0,
                field_level: NO_FIELD,
                built_on: None,
                rough: false,
                coarse: false,
                coarse_ground: false,
                canopy_wait: Vec::new(),
                own_ground: None,
                previous_m: Vec::new(),
                sea: SeaSheet::default(),
                dry: false,
                far: false,
                thinned: true,
                floor: None,
            };
            add_skirts(&mut g, 5.0, 2.0);
            g
        };
        // Wound (0, 1, 2) the face turns to +X, the sky: every skirt vertex hangs the drop, 5 m DOWN — one under each
        // corner, which its two edges share — and each edge hangs its two triangles.
        let ground = skirted([0, 1, 2]);
        assert_eq!(ground.vertices.len(), 3 + 3);
        assert_eq!(ground.triangles.len(), 1 + 2 * 3);
        assert!(
            ground.vertices[3..]
                .iter()
                .all(|v| (v[0] + 5.0).abs() < 1e-3)
        );
        // Wound (0, 2, 1) it turns to the centre, a ceiling: every skirt vertex rises only the
        // ceiling's 2 m, UP into the rock.
        let ceiling = skirted([0, 2, 1]);
        assert!(
            ceiling.vertices[3..]
                .iter()
                .all(|v| (v[0] - 2.0).abs() < 1e-3)
        );
    }

    /// ★ A FOLDED SLIVER AT THE EDGE OF GROUND HANGS DOWN (ruling B253): the shore vertex the top moves onto the water's
    /// level can fold a sliver triangle facing the body's centre at the ground's edge; the surface round it faces the
    /// sky, so every skirt hangs down — none stands up into the air (the horizon's rows of blocks).
    #[test]
    fn a_folded_sliver_on_the_grounds_edge_hangs_down() {
        let vertices = vec![
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.51, 0.51],
        ];
        // The ground faces +X (the sky); the sliver (1, 2, 3) faces −X with a fiftieth of its area.
        let triangles = vec![[0, 1, 2], [1, 2, 3]];
        let normals = smooth_normals(&vertices, &triangles);
        let mut g = ChunkGeometry {
            key: surface_key(&home_planet(), 0, 300, 700),
            origin_m: [1_000_000.0, 0.0, 0.0],
            morph_m: vec![0.0; 4],
            morph_fallbacks: 0,
            morph_seam: 0,
            sink_m: 0.0,
            stand_in_sink_m: 0.0,
            vertices,
            normals,
            packed_normals: vec![[0, 0]; 4],
            morph_normals: vec![[0, 0]; 4],
            surface: vec![[0, 0, 0, 0]; 4],
            heights: vec![0.0; 4],
            quarters: vec![0; 4],
            detail_uv: Vec::new(),
            detail: None,
            radials: vec![[1.0, 0.0, 0.0]; 4],
            triangles,
            bounds: ([0.0; 3], [0.0; 3]),
            skirt_start: 0,
            field_level: NO_FIELD,
            built_on: None,
            rough: false,
            coarse: false,
            coarse_ground: false,
            canopy_wait: Vec::new(),
            own_ground: None,
            previous_m: Vec::new(),
            sea: SeaSheet::default(),
            dry: false,
            far: false,
            thinned: true,
            floor: None,
        };
        add_skirts(&mut g, 5.0, 2.0);
        assert!(g.vertices.len() > 4);
        assert!(g.vertices[4..].iter().all(|v| (v[0] + 5.0).abs() < 1e-3));
    }

    #[test]
    fn the_ground_between_its_cells_is_the_cells_blended() {
        // The plants stand on the ground the mesh draws: at a cell's centre its own height, between two centres the blend.
        let (moon, [_, _, whole]) = moon_caches();
        let d = vd_seed::bend::normalize(MOON_DIR);
        let face = vd_seed::bend::face_of(d);
        let (t, s) = vd_seed::bend::face_coords(face, d);
        let n0 = f64::from(moon.ladder().cells_per_edge(0));
        let at = |cu: f64, cv: f64| {
            vd_seed::bend::direction(face, cu / n0 * 2.0 - 1.0, cv / n0 * 2.0 - 1.0)
        };
        let (i, j) = (
            ((vd_seed::bend::unbend(t) + 1.0) / 2.0 * n0).floor(),
            ((vd_seed::bend::unbend(s) + 1.0) / 2.0 * n0).floor(),
        );
        let centre = at(i + 0.5, j + 0.5);
        let own = drawn_field_m(&moon, Some(&whole), centre, 0).expect("drawn");
        let blended = drawn_between_m(&moon, Some(&whole), centre).expect("drawn");
        assert!((blended - own).abs() < 1e-3, "{blended} against {own}");
        let next = drawn_field_m(&moon, Some(&whole), at(i + 1.5, j + 0.5), 0).expect("drawn");
        let mid = drawn_between_m(&moon, Some(&whole), at(i + 1.0, j + 0.5)).expect("drawn");
        assert!(
            (mid - (own + next) / 2.0).abs() < 1e-3,
            "{mid} against {own} and {next}"
        );
    }

    #[test]
    fn the_drawn_surface_reads_the_finest_field_the_cache_holds() {
        let (moon, [head, pyramid, whole]) = moon_caches();
        let dir = vd_seed::bend::normalize(MOON_DIR);
        let recipe = vd_terrain::height::height_m(&moon, dir, 0);
        let drawn = |field: &dyn ZField, d: [f64; 3]| {
            vd_terrain::height::height_field_m(&moon, field, d, 0).expect("a field answers")
        };
        let on_tiles = drawn(&**whole.tiles(), dir);
        let on_level = drawn(&**pyramid.level(1).expect("level 1 landed"), dir);
        let top = pyramid.head.levels;
        let on_top = drawn(
            &**pyramid.level(top).expect("the coarsest level landed"),
            dir,
        );
        // Every reading below discriminates: the tiles, the finest level, the coarsest level and the
        // recipe stand apart at this direction, so an order read wrongly cannot pass.
        assert_ne!(on_tiles, on_level);
        assert_ne!(on_level, on_top);
        assert_ne!(on_level, recipe);
        assert_ne!(on_tiles, recipe);
        // No artifact: the recipe, which such a realm draws. A head alone: no field answers, so
        // nothing is drawn there — and the eye's reading stands in with the recipe.
        assert_eq!(drawn_field_m(&moon, None, dir, 0), Some(recipe));
        assert_eq!(drawn_field_m(&moon, Some(&head), dir, 0), None);
        assert_eq!(drawn_surface_m(&moon, Some(&head), dir), recipe);
        // The pyramid alone: its FINEST level. The tiles: ahead of every level.
        assert_eq!(drawn_surface_m(&moon, Some(&pyramid), dir), on_level);
        assert_eq!(drawn_surface_m(&moon, Some(&whole), dir), on_tiles);
        // The opposite face, whose tiles never landed: the finest level there, not the recipe.
        let other = vd_seed::bend::normalize([-MOON_DIR[0], MOON_DIR[1], MOON_DIR[2]]);
        let other_level = drawn(&**whole.level(1).expect("level 1 landed"), other);
        assert_eq!(drawn_surface_m(&moon, Some(&whole), other), other_level);
        assert_ne!(other_level, vd_terrain::height::height_m(&moon, other, 0));
        // A body with no macro lattice draws the recipe, artifact or not.
        let rock = moon.without_macro_lattice();
        assert_eq!(
            drawn_field_m(&rock, Some(&whole), dir, 0),
            Some(vd_terrain::height::height_m(&rock, dir, 0))
        );
        // The eye's ground truth stands on the drawn ground.
        let eye = dir.map(|c| c * (on_tiles + 3.4));
        let read = eye_surface(&moon, Some(&whole), eye).expect("a direction");
        assert!((read.surface_m - on_tiles).abs() < 1e-6, "{read:?}");
        assert!((read.altitude_m - 3.4).abs() < 1e-6, "{read:?}");
    }

    #[test]
    fn the_ruler_rests_on_the_drawn_ground_and_plants_nothing_where_nothing_is_drawn() {
        use vd_core::glam::DVec3;
        let (moon, [head, pyramid, whole]) = moon_caches();
        let up = DVec3::from_array(vd_seed::bend::normalize(MOON_DIR));
        let on_tiles = drawn_surface_m(&moon, Some(&whole), up.to_array());
        let recipe = drawn_surface_m(&moon, None, up.to_array());
        // MEASURED here: the recipe's relief stands 3.26 km over the solved ground. So the eye stands
        // 300 m over the HIGHER of the two, the nose 60° down, and the march runs at rung 2, whose
        // 4 m cells reach 16 km: the ray meets each ground inside that reach.
        let rung = 2u8;
        let eye = (up * (on_tiles.max(recipe) + 300.0)).to_array();
        let level = up.cross(DVec3::Z).normalize();
        let tilt = 60.0_f64.to_radians();
        let nose = (level * tilt.cos() - up * tilt.sin())
            .normalize()
            .to_array();
        let reach = RULER_MAX_CELLS * f64::from(vd_seed::ladder::cell_m(rung));
        // The ball's foot: two radii under its centre, against a ground read at its own direction
        // and at the march's own rung.
        let foot = |r: Ruler, ground: &dyn Fn([f64; 3]) -> f64| {
            let c = DVec3::from_array(r.centre_m);
            c.length() - 2.0 * r.radius_m - ground(c.normalize().to_array())
        };
        let drawn_at = |cache: &ArtifactCache, d: [f64; 3]| {
            drawn_field_m(&moon, Some(cache), d, rung).expect("drawn there")
        };
        let on = ruler_on_surface(&moon, Some(&whole), eye, nose, rung, reach)
            .expect("the ray meets the tiles' ground");
        let on_foot = foot(on, &|d| drawn_at(&whole, d));
        assert!(
            on_foot.abs() < 1.0,
            "the ball's foot stands {on_foot} m off the tiles' ground"
        );
        let bare = ruler_on_surface(&moon, None, eye, nose, rung, reach)
            .expect("the ray meets the recipe's ground");
        let bare_foot = foot(bare, &|d| vd_terrain::height::height_m(&moon, d, rung));
        assert!(
            bare_foot.abs() < 1.0,
            "the ball's foot stands {bare_foot} m off the recipe"
        );
        assert_ne!(on, bare);
        // A head alone: the realm draws nothing yet, so no ball stands anywhere.
        assert_eq!(
            ruler_on_surface(&moon, Some(&head), eye, nose, rung, reach),
            None
        );
        // The pyramid without the tiles: the ball rests on the finest level, as the eye reads it.
        let lvl = ruler_on_surface(&moon, Some(&pyramid), eye, nose, rung, reach)
            .expect("the ray meets the level's ground");
        let lvl_foot = foot(lvl, &|d| drawn_at(&pyramid, d));
        assert!(
            lvl_foot.abs() < 1.0,
            "the ball's foot stands {lvl_foot} m off the level"
        );
        assert_ne!(lvl, on);
    }

    /// ★ THE DEFECT OF 2026-09-24 AT THE LADDER: the descent and the band probe read the eye's height
    /// over the DRAWN ground — the artifact's where the realm holds one — never over the recipe's own
    /// relief the artifact replaced.
    #[test]
    fn the_ladder_reads_the_eyes_height_over_the_drawn_ground() {
        use crate::ladder_view::{LadderView, floored_altitude_m, horizon_m};
        let (moon, [_, _, whole]) = moon_caches();
        let up = vd_seed::bend::normalize(MOON_DIR);
        let ground = drawn_surface_m(&moon, Some(&whole), up);
        let recipe = drawn_surface_m(&moon, None, up);
        let eye = up.map(|c| c * (ground + 3.4));
        let with = LadderView::default().wanted(&moon, eye, Some(&whole));
        let without = LadderView::default().wanted(&moon, eye, None);
        let want = floored_altitude_m(3.4);
        assert!((with.altitude_m - want).abs() < 1e-6, "{}", with.altitude_m);
        let over_recipe = floored_altitude_m(ground + 3.4 - recipe);
        assert!(
            (without.altitude_m - over_recipe).abs() < 1e-6,
            "{}",
            without.altitude_m
        );
        assert_ne!(with.altitude_m, without.altitude_m);
        let probe = LadderView::default().probe(&moon, Some(&whole), eye, with.keys[0]);
        assert!(
            (probe.horizon_m - horizon_m(ground, want)).abs() < 1e-6,
            "{probe:?}"
        );
    }

    /// ★ AND THE RUNG IT DRAWS: on the stand of the moon's first face where the solve raised the
    /// ground most over the recipe's relief, an eye standing on the solved ground asks rung 0, and the
    /// recipe's reading of the same eye asks a coarser ring.
    #[test]
    fn an_eye_on_the_solved_ground_asks_rung_zero() {
        use crate::ladder_view::{EYE_HEIGHT_M, LadderView, switch_m};
        let (moon, [_, _, whole]) = moon_caches();
        let (gap, stand) = (-8..=8)
            .flat_map(|a| (-8..=8).map(move |b| (a, b)))
            .map(|(a, b)| vd_seed::bend::normalize([1.0, f64::from(a) * 0.1, f64::from(b) * 0.1]))
            .map(|d| {
                (
                    drawn_surface_m(&moon, Some(&whole), d) - drawn_surface_m(&moon, None, d),
                    d,
                )
            })
            .max_by(|x, y| x.0.total_cmp(&y.0))
            .expect("a stand");
        assert!(
            gap > 2.0 * switch_m(0),
            "the largest raise on PosX is {gap} m"
        );
        let on = drawn_surface_m(&moon, Some(&whole), stand);
        let eye = stand.map(|c| c * (on + EYE_HEIGHT_M));
        assert_eq!(
            LadderView::default()
                .wanted(&moon, eye, Some(&whole))
                .rung_min,
            0
        );
        assert!(LadderView::default().wanted(&moon, eye, None).rung_min > 0);
    }

    /// ★ A REBUILD'S OLD SURFACE (2026-12-12): on a body whose fine level holds nothing the rough view is the same ground, so a
    /// piece built on it meets its own surface at every vertex — every crossing found, each within a micrometre of the vertex —
    /// and a rebuild rises from nowhere. The old ground gives way only to a finer one.
    #[test]
    fn a_rebuild_finds_its_old_surface_on_the_same_ground() {
        use crate::ladder_view::{EYE_HEIGHT_M, LadderView};
        let (moon, [_, _, whole]) = moon_caches();
        let up = vd_seed::bend::normalize(MOON_DIR);
        let on = drawn_surface_m(&moon, Some(&whole), up);
        let eye = up.map(|c| c * (on + EYE_HEIGHT_M + 400.0));
        let wanted = LadderView::default().wanted(&moon, eye, Some(&whole));
        let realm = RealmId::Planet(vd_terrain::home::HOME_MOON_SEED);
        let parents = ParentCache::default();
        let (key, g) = wanted
            .keys
            .iter()
            .filter(|k| k.rung == 2)
            .find_map(|k| {
                geometry_with(&moon, Some(&whole), realm, *k, &parents)
                    .filter(|g| g.vertices.len() > 100)
                    .map(|g| (*k, g))
            })
            .expect("a rung-2 piece with ground");
        let crossings = old_crossings(
            &moon,
            &whole,
            realm,
            key,
            parents.columns(),
            OldGround::Rough,
            &g,
        )
        .expect("the old ground's box");
        assert_eq!(crossings.len(), g.vertices.len());
        let surface = g.skirt_start as usize;
        let worst = crossings[..surface]
            .iter()
            .map(|c| c.expect("a crossing at every surface vertex").abs())
            .fold(0.0, f64::max);
        assert!(
            worst < 1e-3,
            "the farthest crossing stands {worst} m off its vertex"
        );
        assert!(crossings[surface..].iter().all(Option::is_none));
        // (A skirt takes its edge's offset.)
        let filled = filled_from_neighbours(&crossings, &g.triangles);
        let worst = filled
            .iter()
            .map(|c| c.expect("an offset at every vertex").abs())
            .fold(0.0, f64::max);
        assert!(worst < 1e-3, "the farthest offset is {worst} m");
        assert_eq!(
            filled_from_neighbours(&[None, Some(2.0), Some(4.0), None], &[[0, 1, 2]]),
            vec![Some(3.0), Some(2.0), Some(4.0), None]
        );
        assert!(OldGround::Rough.finer(None) & OldGround::Rough.finer(Some(OldGround::Coarse)));
        assert!(OldGround::Coarse.finer(None));
        assert!(!OldGround::Coarse.finer(Some(OldGround::Coarse)));
        assert!(!OldGround::Coarse.finer(Some(OldGround::Rough)));
        assert!(!OldGround::Rough.finer(Some(OldGround::Rough)));
        // The box takes the start on the old surface: a vertex lifted along its radial stays inside it.
        let mut lifted = g.clone();
        lifted.previous_m = vec![5_000.0; lifted.vertices.len()];
        let (lo, hi) = lifted.measure_bounds();
        assert!((0..lifted.vertices.len()).all(|i| {
            let p = lifted.previous_start(i);
            (0..3).all(|k| (lo[k]..=hi[k]).contains(&p[k]))
        }));
        assert_ne!((lo, hi), g.bounds);
    }

    #[test]
    fn the_ruler_stands_on_the_drawn_ground_ahead_and_is_absent_for_a_sky_ray() {
        let body = home_planet();
        let d = vd_seed::bend::normalize([1.0, 0.31, -0.22]);
        let dir = [d[0], d[1], d[2]];
        let up = vd_core::glam::DVec3::from_array(d);
        let surface = vd_terrain::height::height_m(&body, dir, 0);
        let eye = up * (surface + 3.4);
        // A level direction tilted 8° down, like the ground picture's nose.
        let level = up.cross(vd_core::glam::DVec3::Z).normalize();
        let tilt = 8.0_f64.to_radians();
        let nose = (level * tilt.cos() - up * tilt.sin()).normalize();
        // ★ THE REACH IS 1 200 m, RE-MEASURED 2026-09-16 on slice 8a stage 2 (the ridged band).
        // The eye stands 3.4 m over its own ground and the nose points 8° down, so the ray falls
        // 55.7 m over 400 m — which used to be enough. The ridge lifted the crest the eye stands on
        // and steepened the ground ahead of it, so the ray now meets the surface at 1 113.8 m, and a
        // 400 m march finds nothing. MEASURED: 400, 600 and 800 m answer NOTHING; 1 200 m and every
        // longer reach answer the same 1 113.8 m hit. The ruler is the picture's own size reference,
        // so a hill the eye looks over is exactly the case it must answer.
        let reach_m = 1_200.0;
        let ruler = ruler_on_surface(&body, None, eye.to_array(), nose.to_array(), 0, reach_m)
            .expect("the ray meets the ground");
        assert_eq!(
            ruler_on_surface(&body, None, eye.to_array(), nose.to_array(), 0, reach_m),
            Some(ruler)
        );
        // The ball hovers one radius clear of the rung-0 surface at its own hit direction: its
        // centre stands two radii over the recipe there.
        let c = vd_core::glam::DVec3::from_array(ruler.centre_m);
        let cd = c.normalize();
        let there = vd_terrain::height::height_m(&body, [cd.x, cd.y, cd.z], 0);
        let centre_len = c.length();
        assert!(
            (centre_len - there - 2.0 * ruler.radius_m).abs() < 0.01,
            "{ruler:?}: centre {centre_len} m, surface {there} m"
        );
        assert!(
            (ruler.distance_m - (c - eye).length()).abs() < 1e-9,
            "{ruler:?}"
        );
        assert!(ruler.distance_m > 3.0, "{ruler:?}");
        assert!(ruler.distance_m < reach_m, "{ruler:?}");
        // The size law: the larger of the angular size AT THE HIT and half a cell.
        let hit = c - cd * (2.0 * ruler.radius_m);
        let by_angle = (hit - eye).length() * RULER_TAN_HALF_ANGLE;
        assert!(
            (ruler.radius_m - by_angle.max(0.5)).abs() < 1e-3,
            "{ruler:?} vs {by_angle}"
        );
        // A ray to the sky meets nothing within reach — and a reach of the whole ladder is cut to
        // the march's own, so the answer comes in thousands of steps, not a half-million.
        assert_eq!(
            ruler_on_surface(&body, None, eye.to_array(), up.to_array(), 0, 400.0),
            None
        );
        assert_eq!(
            ruler_on_surface(&body, None, eye.to_array(), up.to_array(), 0, 466_000.0),
            None
        );
        // Straight down from aloft at a coarse rung: the hit is under the eye, one cell's step.
        let aloft = up * (surface + 60_000.0);
        let down = ruler_on_surface(
            &body,
            None,
            aloft.to_array(),
            (-up).to_array(),
            9,
            400_000.0,
        )
        .expect("the ground is below");
        assert!(down.radius_m > 256.0, "{down:?}");
        // The centre stands two radii over the rung-9 surface, which lies within the dropped
        // octaves' bound of the rung-0 surface the eye's height was set from.
        assert!(
            (down.distance_m + 2.0 * down.radius_m - 60_000.0).abs() < 2_000.0,
            "{down:?}"
        );
        let dc = vd_core::glam::DVec3::from_array(down.centre_m);
        let dd = dc.normalize();
        let there9 = vd_terrain::height::height_m(&body, [dd.x, dd.y, dd.z], 9);
        let down_len = dc.length();
        assert!(
            (down_len - there9 - 2.0 * down.radius_m).abs() < 1.0,
            "{down:?}: centre {down_len} m, rung-9 surface {there9} m"
        );
        // An eye under the drawn surface plants nothing.
        let buried = up * (surface - 5.0);
        assert_eq!(
            ruler_on_surface(&body, None, buried.to_array(), nose.to_array(), 0, 400.0),
            None
        );
        // The angular size is two degrees, pinned to the trigonometry it names.
        assert!((RULER_TAN_HALF_ANGLE - 2.0_f64.to_radians().tan()).abs() < 1e-15);
        // Refusals: a rung the ladder lacks, a degenerate eye, a zero direction.
        assert_eq!(
            ruler_on_surface(
                &body,
                None,
                eye.to_array(),
                nose.to_array(),
                body.ladder().rungs,
                400.0
            ),
            None
        );
        assert_eq!(
            ruler_on_surface(&body, None, [0.0, 0.0, 0.0], nose.to_array(), 0, 400.0),
            None
        );
        assert_eq!(
            ruler_on_surface(&body, None, eye.to_array(), [0.0, 0.0, 0.0], 0, 400.0),
            None
        );
    }
}

#[cfg(test)]
mod claim_tests {
    use super::*;
    use vd_core::pose::RealmId;
    use vd_seed::bend::Face;

    fn planet() -> RealmId {
        RealmId::Planet(7)
    }

    /// The guard of a claim that builds; `None` for a hit (both arms run in the test below).
    fn guard_of(claim: Claim<'_>) -> Option<ClaimGuard<'_>> {
        match claim {
            Claim::Build(guard) => Some(guard),
            _ => None,
        }
    }

    fn key_at(body: &BodyDefinition, x: i32) -> ChunkKey {
        ChunkKey {
            face: Face::PosX,
            rung: 1,
            x,
            y: 5,
            z: vd_terrain::digest::surface_chunk_z(body, Face::PosX, 1, x, 5),
        }
    }

    /// A waiter that hands a message back just before it claims, so the test knows it is at the
    /// door; then the claimant parks a moment (the lib never sleeps — its clippy rule — and this
    /// test parks only to give the waiter its way to the condition variable).
    fn waiter(
        cache: &Arc<ParentCache>,
        key: ChunkKey,
    ) -> (
        std::sync::mpsc::Receiver<()>,
        std::thread::JoinHandle<Option<usize>>,
    ) {
        let (tx, rx) = std::sync::mpsc::channel();
        let cache = Arc::clone(cache);
        let handle = std::thread::spawn(move || {
            tx.send(()).expect("the test listens");
            let claim = cache.claim(planet(), key);
            let count = if let Claim::Hit(m) = &claim {
                Some(m.triangle_count())
            } else {
                None
            };
            if let Claim::Build(guard) = claim {
                guard.finish(None);
            }
            count
        });
        (rx, handle)
    }

    /// SINGLE FLIGHT (ruling V15): a parent claimed by one reader is waited for by the next, and
    /// read as a hit when it lands; an abandoned claim hands the build to the waiter; a guard
    /// dropped without a finish abandons too (a panic's path); a forgotten realm refuses a late
    /// landing.
    #[test]
    fn a_claimed_parent_is_built_once_and_a_waiter_reads_the_landing() {
        let body = vd_terrain::home::home_planet();
        let cache = Arc::new(ParentCache::with_capacity(4));
        let key = key_at(&body, 3);
        // The first claim is a build.
        let guard = guard_of(cache.claim(planet(), key)).expect("a cold cache builds");
        assert!(format!("{guard:?}").contains("ClaimGuard"));
        assert_eq!(
            cache.stats(),
            ParentStats {
                hits: 0,
                builds: 1,
                waits: 0,
                deposits: 0
            }
        );
        // A second reader waits on the claim; it lands and the waiter reads a hit.
        let (at_the_door, waiting) = waiter(&cache, key);
        at_the_door.recv().expect("the waiter reports");
        std::thread::park_timeout(std::time::Duration::from_millis(30));
        let mesh = Arc::new(ParentMesh::build(&body, None, key).expect("in the ladder"));
        assert!(mesh.bytes() > mesh.triangle_count() * 12);
        guard.finish(Some(Arc::clone(&mesh)));
        assert_eq!(
            waiting.join().expect("the waiter returns"),
            Some(mesh.triangle_count())
        );
        assert_eq!(cache.len(), 1);
        let after = cache.stats();
        assert_eq!((after.hits, after.builds), (1, 1));
        assert!(after.waits <= 1);
        // A hit is a Debug too, and it carries no guard.
        let hit = cache.claim(planet(), key);
        assert!(format!("{hit:?}").contains("Hit"));
        assert!(guard_of(hit).is_none());
        // An abandoned claim: the waiter wakes with nothing kept and claims the build itself.
        let other = key_at(&body, 4);
        let guard = guard_of(cache.claim(planet(), other)).expect("a miss builds");
        let (at_the_door, waiting) = waiter(&cache, other);
        at_the_door.recv().expect("the waiter reports");
        std::thread::park_timeout(std::time::Duration::from_millis(30));
        guard.finish(None);
        assert_eq!(waiting.join().expect("the waiter returns"), None);
        assert_eq!(cache.len(), 1);
        // A guard dropped without a finish abandons the claim (the panic's path).
        let third = key_at(&body, 5);
        drop(guard_of(cache.claim(planet(), third)).expect("a miss builds"));
        assert!(guard_of(cache.claim(planet(), third)).is_some());
        assert_eq!(cache.len(), 1);
        // A forgotten realm refuses the landing of a claim from before the forget.
        let stale = guard_of(cache.claim(planet(), other)).expect("a miss builds");
        cache.forget(planet());
        assert!(cache.is_empty());
        stale.finish(Some(Arc::clone(&mesh)));
        assert!(cache.is_empty());
        // `get` after the forget builds and keeps under the new epoch.
        assert!(cache.get(planet(), &body, None, other).is_some());
        assert_eq!(cache.len(), 1);
        // ★ A claim that does not wait: busy while another reader builds the mesh, the mesh once it lands; a free key it
        // builds itself.
        let busy = key_at(&body, 6);
        let guard = guard_of(cache.claim(planet(), busy)).expect("a miss builds");
        assert!(cache.get_free(planet(), &body, None, busy).is_none());
        let built = Arc::new(ParentMesh::build(&body, None, busy).expect("in the ladder"));
        guard.finish(Some(Arc::clone(&built)));
        assert!(
            cache
                .get_free(planet(), &body, None, busy)
                .flatten()
                .is_some_and(|m| Arc::ptr_eq(&m, &built))
        );
        assert!(
            cache
                .get_free(planet(), &body, None, key_at(&body, 7))
                .is_some_and(|m| m.is_some())
        );
        assert_eq!(
            BuildCount::default(),
            BuildCount {
                chunks: 0,
                nanos: 0,
                peak_nanos: 0,
                peak_key: None
            }
        );
    }

    /// ★ THE PARENTING SLICES (the speed work, 2026-10-22): a finer piece's column names the column over it and the three
    /// its halves face, with the slices its own slices read — every parent key it reads lies in them — and two finer pieces
    /// of one parent column merge into one entry.
    #[test]
    fn the_parenting_slices_hold_every_parent_a_finer_piece_reads() {
        let body = vd_terrain::home::home_planet();
        let parent = key_at(&body, 3);
        let child = ChunkKey {
            rung: 0,
            x: parent.x * 2,
            y: parent.y * 2,
            z: parent.z * 2,
            ..parent
        };
        let higher = ChunkKey {
            z: child.z + 3,
            ..child
        };
        let slices = parent_slices(&crate::ladder_view::WantedSet::from_keys(
            vec![child, higher],
            1.0,
        ));
        assert_eq!(slices.len(), 4);
        for p in parent_keys(&body, child)
            .into_iter()
            .chain(parent_keys(&body, higher))
        {
            let column = (p.face, p.rung, p.x, p.y);
            let (_, lo, hi) = slices
                .iter()
                .copied()
                .find(|(c, _, _)| *c == column)
                .expect("the column is named");
            assert!(p.z >= lo, "{p:?}");
            assert!(p.z <= hi, "{p:?}");
        }
        assert!(slices.contains(&(
            (parent.face, 1, parent.x, parent.y),
            parent.z - 1,
            parent.z + 2
        )));
    }

    /// ★ A DRAWN PIECE LEAVES ITS PARENT MESH (the speed work, 2026-10-22): only a parenting slice nobody holds or builds
    /// is kept, a reader then finds it, and a forgotten realm names no slices; the mesh a drawn piece's build leaves is the
    /// mesh the reader would have built.
    #[test]
    fn a_drawn_piece_leaves_the_parent_mesh_its_finer_pieces_read() {
        let body = vd_terrain::home::home_planet();
        let cache = ParentCache::with_capacity(8);
        let key = key_at(&body, 3);
        let made = std::cell::Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            ParentMesh::build(&body, None, key).expect("in the ladder")
        };
        // No slices stated: nothing kept.
        cache.deposit(planet(), key, make);
        cache.set_parenting(
            planet(),
            Arc::new(vec![((key.face, key.rung, key.x, key.y), key.z, key.z)]),
        );
        // Another column, and the column's slice out of the range: nothing kept.
        cache.deposit(planet(), key_at(&body, 40), make);
        cache.deposit(
            planet(),
            ChunkKey {
                z: key.z + 1,
                ..key
            },
            make,
        );
        assert_eq!(made.get(), 0);
        // The slice: kept, and read as a hit.
        cache.deposit(planet(), key, make);
        assert_eq!(made.get(), 1);
        assert_eq!(cache.stats().deposits, 1);
        assert!(guard_of(cache.claim(planet(), key)).is_none());
        // Held: a second deposit makes nothing; nor does one while a reader builds it.
        cache.deposit(planet(), key, make);
        let other = ChunkKey {
            x: key.x + 1,
            ..key
        };
        cache.set_parenting(
            planet(),
            Arc::new(vec![(
                (other.face, other.rung, other.x, other.y),
                other.z,
                other.z,
            )]),
        );
        let guard = guard_of(cache.claim(planet(), other)).expect("a cold key builds");
        cache.deposit(planet(), other, make);
        guard.finish(None);
        assert_eq!(made.get(), 1);
        // A forgotten realm names no slices.
        cache.forget(planet());
        cache.deposit(planet(), other, make);
        assert_eq!(made.get(), 1);
        // The mesh a drawn piece's own build leaves is the one a reader builds (a cache wide enough for it and the eight
        // parents the build reads itself).
        let drawn = ParentCache::with_capacity(16);
        drawn.set_parenting(
            planet(),
            Arc::new(vec![((key.face, key.rung, key.x, key.y), key.z, key.z)]),
        );
        let _ = geometry_with(&body, None, planet(), key, &drawn).expect("in the ladder");
        assert_eq!(drawn.stats().deposits, 1);
        let hit_of = |claim: Claim<'_>| match claim {
            Claim::Hit(mesh) => Some(mesh),
            _ => None,
        };
        // (A cold key is no hit.)
        assert!(hit_of(drawn.claim(planet(), key_at(&body, 60))).is_none());
        let left =
            hit_of(drawn.claim(planet(), key)).expect("the drawn piece left its parent mesh");
        let built = ParentMesh::build_in(&body, None, planet(), key, drawn.columns())
            .expect("in the ladder");
        assert_eq!(format!("{left:?}"), format!("{built:?}"));
    }
}

#[cfg(test)]
mod parent_shrink_tests {
    use super::*;
    use vd_core::pose::RealmId;

    fn planet() -> RealmId {
        RealmId::Planet(7)
    }

    /// The parent mesh's packing (step 5): a parent of the home planet holds its triangles at 16
    /// bits and fewer bytes than the old form; a synthetic mesh past 65 535 vertices holds them at
    /// 32; a cell outside the box has no bucket; the bucket table indexes every triangle of a
    /// cell exactly as the map did.
    /// THE BYTE BUDGET (refutation of step 5's second half, finding 2): the cache bounds the
    /// bytes it holds, never fewer than the floor; a replaced key counts once; a forgotten realm
    /// returns its bytes.
    #[test]
    fn the_byte_budget_bounds_the_held_bytes_and_the_floor_keeps_a_working_set() {
        let body = vd_terrain::home::home_planet();
        let key = |x: i32| ChunkKey {
            face: vd_seed::bend::Face::PosX,
            rung: 1,
            x,
            y: 5,
            z: vd_terrain::digest::surface_chunk_z(&body, vd_seed::bend::Face::PosX, 1, x, 5),
        };
        let mesh = Arc::new(ParentMesh::build(&body, None, key(3)).expect("in the ladder"));
        let one = mesh.bytes();
        let cache = ParentCache::with_capacity(100);
        assert_eq!(cache.budget_bytes(), usize::MAX);
        assert_eq!(cache.held_bytes(), 0);
        // Two and a half meshes of budget: the third insert trims the oldest.
        cache.set_budget_bytes(one * 5 / 2, 1);
        assert_eq!(cache.capacity(), usize::MAX);
        cache.insert(planet(), key(3), Arc::clone(&mesh));
        cache.insert(planet(), key(4), Arc::clone(&mesh));
        assert_eq!((cache.len(), cache.held_bytes()), (2, 2 * one));
        cache.insert(planet(), key(5), Arc::clone(&mesh));
        assert_eq!((cache.len(), cache.held_bytes()), (2, 2 * one));
        assert!(cache.get(planet(), &body, None, key(3)).is_some());
        // A held key replaced counts once.
        cache.insert(planet(), key(5), Arc::clone(&mesh));
        assert_eq!((cache.len(), cache.held_bytes()), (2, 2 * one));
        // Under the budget the floor holds: a zero budget with a floor of two keeps two.
        cache.set_budget_bytes(0, 2);
        assert_eq!((cache.len(), cache.held_bytes()), (2, 2 * one));
        cache.set_budget_bytes(0, 0);
        assert_eq!((cache.len(), cache.held_bytes()), (1, one));
        // A forgotten realm returns its bytes.
        cache.forget(planet());
        assert_eq!((cache.len(), cache.held_bytes()), (0, 0));
        // The count bound still trims on its own when it is the smaller one.
        let counted = ParentCache::with_capacity(1);
        counted.insert(planet(), key(3), Arc::clone(&mesh));
        counted.insert(planet(), key(4), Arc::clone(&mesh));
        assert_eq!((counted.len(), counted.held_bytes()), (1, one));
    }

    #[test]
    fn a_parent_mesh_packs_its_triangles_and_indexes_its_buckets_flat() {
        let body = vd_terrain::home::home_planet();
        let key = ChunkKey {
            face: vd_seed::bend::Face::PosX,
            rung: 1,
            x: 3,
            y: 5,
            z: vd_terrain::digest::surface_chunk_z(&body, vd_seed::bend::Face::PosX, 1, 3, 5),
        };
        let mesh = ParentMesh::build(&body, None, key).expect("in the ladder");
        assert!(format!("{:?}", mesh.triangles).contains("Narrow"));
        // ★ THE BOUND IS THE PACKING'S, NOT THE TERRAIN'S (re-stated 2026-09-15; the INDEX split out
        // 2026-09-17, slice 8a stage 3). A 400 kB ceiling was a statement about this box's own
        // ground: on the extended ladder's body the box is cave-riddled and holds tens of thousands
        // of triangles, while its neighbours along the face hold 8 000 to 11 000.
        //
        // What the packing claims is THIRTY-TWO BYTES A TRIANGLE for the mesh itself — the
        // positions, the normals and the 16-bit triangle rows — BESIDE the bucket index, which is a
        // fixed 4 097-word table plus one word per bucket entry and belongs to the GRID, not to the
        // triangles. Stating the two together made the claim depend on the triangle COUNT: this box
        // held 7 992 triangles on stage 3's ground and 255 796 bytes, which is 32.007 a triangle
        // with the index folded in and 29.96 without it. The index is now subtracted by name, and
        // the claim is the packing's again.
        //
        // The readings are taken BEFORE the assert: an argument inside the message is only evaluated
        // when the assert fails, which is a region no green run can cover (HR5).
        let index_bytes = (mesh.bucket_start.capacity() + mesh.bucket_tris.capacity())
            * std::mem::size_of::<u32>();
        let mesh_bytes = mesh.bytes() - index_bytes;
        let mesh_tris = mesh.triangle_count();
        assert!(
            mesh_bytes < mesh_tris * 32,
            "{mesh_bytes} bytes for {mesh_tris} triangles, beside a {index_bytes}-byte index"
        );
        assert_eq!(
            mesh.bucket_start.len(),
            (PARENT_CELLS * PARENT_CELLS) as usize + 1
        );
        assert_eq!(
            *mesh.bucket_start.last().expect("the end"),
            mesh.bucket_tris.len() as u32
        );
        // Every triangle stands in at least one bucket, and every bucket entry names a triangle.
        assert!(
            mesh.bucket_tris
                .iter()
                .all(|i| (*i as usize) < mesh.triangle_count())
        );
        assert!(mesh.bucket_tris.len() >= mesh.triangle_count());
        assert_eq!(parent_bucket(-2, 0), None);
        assert_eq!(parent_bucket(0, 63), None);
        assert_eq!(parent_bucket(-1, -1), Some(0));
        assert_eq!(parent_bucket(62, 62), Some(64 * 64 - 1));
        // A hit on the surface through a cell the mesh spans (some cell of the grid answers with
        // the vertex's own radius), none through a cell outside the grid.
        let p = mesh.position(0);
        let dir = p.normalize();
        assert!(mesh.radial_hit_m(-2, -2, dir, p.length()).is_none());
        let mut hit = false;
        let mut a = -1;
        while a <= 62 {
            let mut b = -1;
            while b <= 62 {
                hit |= mesh
                    .radial_hit_m(a, b, dir, p.length())
                    .is_some_and(|m| (m - p.length()).abs() < 1.0e-3);
                b += 1;
            }
            a += 1;
        }
        assert!(hit, "no cell of the grid answers the ray through vertex 0");
        // The wide form: a synthetic mesh of one triangle whose vertex count passes 16 bits.
        let wide = ParentTriangles::pack(vec![[0, 1, 70_000]], 70_001);
        assert!(format!("{wide:?}").contains("Wide"));
        assert_eq!(wide.len(), 1);
        assert_eq!(wide.get(0), [0, 1, 70_000]);
        assert_eq!(wide.bytes(), 12);
        let narrow = ParentTriangles::pack(vec![[0, 1, 2]], 3);
        assert_eq!(narrow.get(0), [0, 1, 2]);
        assert_eq!(narrow.bytes(), 6);
        assert!(format!("{narrow:?}").contains("Narrow"));
    }
}

#[cfg(test)]
mod column_tests {
    use super::*;
    use vd_seed::bend::Face;

    fn planet() -> RealmId {
        RealmId::Planet(7)
    }

    fn key_at(body: &BodyDefinition, x: i32) -> ChunkKey {
        ChunkKey {
            face: Face::PosX,
            rung: 1,
            x,
            y: 5,
            z: vd_terrain::digest::surface_chunk_z(body, Face::PosX, 1, x, 5),
        }
    }

    /// The claim of a take that runs the pass; `None` for a kept pass (both arms run below).
    fn claim_of(take: ColumnTake<'_>) -> Option<ColumnClaim<'_>> {
        match take {
            ColumnTake::Run(claim) => Some(claim),
            ColumnTake::Kept(_) => None,
        }
    }

    /// ★ ONE PASS A COLUMN AND GROUND: the slices of a column read the one pass, and the box built on it is the box the
    /// whole recipe builds; another ground runs its own; a key outside the body keeps nothing; a realm's `forget` drops
    /// its passes; past the bound the oldest leaves.
    #[test]
    fn a_columns_slices_read_one_pass_on_one_ground() {
        let body = vd_terrain::home::home_planet();
        let cache = ParentCache::default();
        let columns = cache.columns();
        let key = key_at(&body, 3);
        let ground = ground_id(None);
        assert_eq!(ground, ([0, 0], 0, false, false));
        let a = columns
            .column(planet(), ground, &body, None, key)
            .expect("in the body");
        let above = ChunkKey {
            z: key.z + 1,
            ..key
        };
        let b = columns
            .column(planet(), ground, &body, None, above)
            .expect("the same column");
        assert!(Arc::ptr_eq(&a, &b));
        assert_eq!(columns.counts(), (1, 1));
        assert_eq!(
            vd_terrain::lattice::sample_box_in(&body, None, key, &a),
            vd_terrain::lattice::sample_box(&body, None, key)
        );
        // Another ground runs its own pass.
        let other = ([1, 2], 3, true, false);
        let c = columns
            .column(planet(), other, &body, None, key)
            .expect("in the body");
        assert!(!Arc::ptr_eq(&a, &c));
        assert_eq!(columns.counts(), (1, 2));
        // A key outside the body: no pass, nothing kept, and the next asker runs it again.
        let outside = ChunkKey { x: -5, ..key };
        assert!(
            columns
                .column(planet(), ground, &body, None, outside)
                .is_none()
        );
        assert!(
            columns
                .column(planet(), ground, &body, None, outside)
                .is_none()
        );
        assert_eq!(columns.counts(), (1, 4));
        // The realm forgotten: its passes run again.
        cache.forget(planet());
        let d = columns
            .column(planet(), ground, &body, None, key)
            .expect("in the body");
        assert!(!Arc::ptr_eq(&a, &d));
        // Past the bound the oldest leaves: the first id is run again, the newest is kept.
        let mut i = 0;
        while i < COLUMN_CACHE_ENTRIES {
            let id = (planet(), ground, 9, 1, 1_000 + i as i32, 5);
            claim_of(columns.take(id))
                .expect("a fresh id is run")
                .keep(Some(Arc::clone(&d)));
            i += 1;
        }
        let first = (planet(), ground, Face::PosX.index(), 1, 3, 5);
        claim_of(columns.take(first))
            .expect("the oldest left")
            .keep(None);
        let newest = (
            planet(),
            ground,
            9,
            1,
            1_000 + COLUMN_CACHE_ENTRIES as i32 - 1,
            5,
        );
        assert!(
            claim_of(columns.take(newest)).is_none(),
            "the newest is kept"
        );
    }

    /// ★ A PASS RUNNING IS WAITED FOR: the second asker of a column another worker runs reads its pass when it lands;
    /// a run abandoned (its claim dropped with no pass) hands the run to the waiter.
    #[test]
    fn a_running_pass_is_waited_for_and_an_abandoned_one_handed_on() {
        let body = vd_terrain::home::home_planet();
        let cache = Arc::new(ParentCache::default());
        let ground = ground_id(None);
        let key = key_at(&body, 4);
        let id = (planet(), ground, key.face.index(), key.rung, key.x, key.y);
        let claim = claim_of(cache.columns().take(id)).expect("a cold cache runs the pass");
        let waiter = |cache: &Arc<ParentCache>| {
            let (tx, rx) = std::sync::mpsc::channel();
            let cache = Arc::clone(cache);
            let handle = std::thread::spawn(move || {
                tx.send(()).expect("the test listens");
                cache.columns().column(planet(), ground, &body, None, key)
            });
            (rx, handle)
        };
        let (at_the_door, waiting) = waiter(&cache);
        at_the_door.recv().expect("the waiter reports");
        std::thread::park_timeout(std::time::Duration::from_millis(30));
        let pass = Arc::new(
            vd_terrain::chunk::column_field(&body, None, key.face, key.rung, key.x, key.y)
                .expect("in the body"),
        );
        claim.keep(Some(Arc::clone(&pass)));
        let read = waiting.join().expect("the waiter returns").expect("a pass");
        assert!(Arc::ptr_eq(&read, &pass));
        // An abandoned run: the waiter runs the pass itself.
        let next = ChunkKey { x: 5, ..key };
        let next_id = (
            planet(),
            ground,
            next.face.index(),
            next.rung,
            next.x,
            next.y,
        );
        let claim = claim_of(cache.columns().take(next_id)).expect("a cold column runs the pass");
        let (at_the_door, waiting) = {
            let (tx, rx) = std::sync::mpsc::channel();
            let cache = Arc::clone(&cache);
            let handle = std::thread::spawn(move || {
                tx.send(()).expect("the test listens");
                cache.columns().column(planet(), ground, &body, None, next)
            });
            (rx, handle)
        };
        at_the_door.recv().expect("the waiter reports");
        std::thread::park_timeout(std::time::Duration::from_millis(30));
        drop(claim);
        assert!(waiting.join().expect("the waiter returns").is_some());
    }

    /// ★ A JOB BUILDS ON THE NEWEST GROUND OF ITS OWN HEAD: none stated, an older one or another head's leave the job its
    /// own view; a later epoch of its head is read; a realm's `forget` drops what was stated.
    #[test]
    fn a_job_builds_on_the_newest_ground_of_its_own_head() {
        use crate::surface::tests::{six_blocks, tiny_cache};
        let realm = planet();
        let body = vd_terrain::home::home_planet();
        let key = key_at(&body, 3);
        let cache = ParentCache::default();
        let epoch = |v: Option<Arc<ArtifactCache>>| v.map(|a| a.epoch);
        let asked = Arc::new(tiny_cache(realm, 0, None));
        assert_eq!(cache.view_for(realm, &body, None, key), None);
        assert_eq!(
            epoch(cache.view_for(realm, &body, Some(&asked), key)),
            Some(asked.epoch)
        );
        let newer = Arc::new(tiny_cache(realm, 0, Some(six_blocks())));
        cache.set_newest(realm, Arc::clone(&newer));
        assert_eq!(
            epoch(cache.view_for(realm, &body, Some(&asked), key)),
            Some(newer.epoch)
        );
        // A job asked after the newest was stated keeps its own.
        let later = Arc::new(tiny_cache(realm, 0, None));
        assert_eq!(
            epoch(cache.view_for(realm, &body, Some(&later), key)),
            Some(later.epoch)
        );
        // Another head's cache is never read for the job.
        cache.set_newest(realm, Arc::new(tiny_cache(realm, 5, None)));
        assert_eq!(
            epoch(cache.view_for(realm, &body, Some(&asked), key)),
            Some(asked.epoch)
        );
        cache.set_newest(realm, Arc::clone(&newer));
        cache.forget(realm);
        assert_eq!(
            epoch(cache.view_for(realm, &body, Some(&asked), key)),
            Some(asked.epoch)
        );
    }

    /// A view's ground id names its cache's digest and epoch and whether it is the rough or the coarse view.
    #[test]
    fn a_views_ground_id_names_its_content() {
        let realm = planet();
        let cache = crate::surface::tests::tiny_cache(realm, 0, None);
        let (digest, epoch) = (cache.head.digest, cache.epoch);
        assert_eq!(ground_id(Some(&cache)), (digest, epoch, false, false));
        assert_eq!(
            ground_id(Some(&cache.rough_view())),
            (digest, epoch, true, false)
        );
        assert_eq!(
            ground_id(Some(&cache.coarse_view())),
            (digest, epoch, false, true)
        );
    }
}
