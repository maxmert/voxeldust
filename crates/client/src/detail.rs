//! ★ THE GROUND'S DETAIL MAP (ruling B124, 2026-10-22; the owner: *"All right, let's do shading with normal maps"*).
//!
//! The ground's shading WAS its vertices: the tier rule drew a rung where its cell stood one pixel (ruling T7 rule 3),
//! because every coarser rule softened the slopes' gullies and the sunlit crests (MEASURED 2026-10-22: a reference pixel
//! twice as wide moved 17 % of the pixels by more than 8 levels) — and 59 million vertices a look were the GPU's frame.
//! Now the geometry stands one rung coarser at every distance nearer than 890 km (a cell spans [`DETAIL_PIXELS`]
//! reference pixels, `ladder_view::pixel_rad`; from [`FULL_PIXEL_RUNG`] up one again, ruling B125), and each drawn piece
//! carries the shade of the rung that stood there before, as a small texture of two levels:
//! - **THE FINE LEVEL**: the next finer rung's columns over the piece's footprint (two to a cell of the piece, one texel
//!   a reference pixel at the piece's switch, as its vertices were), and
//! - **THE OWN LEVEL**: the piece's own columns.
//!
//! Each texel holds the ground's normal at its column and the narrower river's share there ([`texel`]); the rock is
//! the slope's own law, read per pixel from the normal (`vd_terrain::surface::rock_share`). The shader samples both
//! levels and blends them across the piece's fade-out band as it blends the shape (the shade hands over with the shape,
//! item 20): at the band's far edge the piece shades with its OWN level, which is exactly what the next coarser piece
//! shades with as its FINE level there — the same columns, the same texels, the same filter — so a handover moves no
//! shade.
//!
//! The normal is the surface's own: each column's surface point (its direction times its surface radius,
//! `vd_terrain::chunk::surface_point_m`), and the cross of the central differences to its four neighbours, facing out.
//! A column reads the same words whichever piece asks (`vd_terrain::chunk::column_patch`), so two pieces that share an
//! edge shade it alike, across a face's seam too.
//!
//! **Example.** A pilot 3 km over the belt's foothills looks at a slope 9 km away. The piece drawn there is rung 4's (16 m
//! cells, two pixels each); its fine level holds rung 3's columns, 8 m apart, so the gully every 30 m down the slope
//! shades as it did when rung 3's vertices drew it — with a quarter of the vertices.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex};

use vd_core::glam::DVec3;
use vd_core::pose::RealmId;
use vd_seed::bend::Face;
use vd_terrain::BodyDefinition;
use vd_terrain::chunk::{CHUNK_EDGE, ChunkKey, column_patch, surface_point_m};
use vd_terrain::lattice::{CORNER_FACE, Site};

use crate::artifact_book::{ArtifactCache, SharedField};

/// ★ HOW MANY REFERENCE PIXELS A CELL OF THE DRAWN GEOMETRY SPANS where it hands over (ruling B124): the detail map's
/// fine level carries the shade at the finer rung's cells, one texel a reference pixel, so the vertices stand one rung
/// coarser at every distance than the shade they carried before.
pub const DETAIL_PIXELS: f64 = 2.0;

/// ★ THE FIRST RUNG DRAWN AT THE REFERENCE PIXEL (ruling B125, 2026-10-23; the owner: *"Ideally the far view has same
/// details as closed ones, but of course with way lower resolution"* → *"Yes, go with full resolution please"*): from rung
/// 11 (2 km cells) up a cell hands over at ONE reference pixel again, so its ring reaches out from where rung 10 hands over
/// at [`DETAIL_PIXELS`] (445 km) to rung 11's own reference switch (1 780 km), and every distance past 890 km is drawn as
/// before the detail map. The geometry's edge is the WATER'S edge (a cell is wet or dry by its share, B116), and the map
/// cannot carry the finer rung's water (it would tint the land at every near shore), so a coarser far rung lost small water
/// from orbit (MEASURED: a 12 × 6 pixel bay gone, 0.47 % of the orbit's pixels past 8 levels; 0.09 % with this rule).
/// MEASURED (one batch, the window's path at the walker's stand / 200 km up / the orbit stand): today's pieces 3 960 / 1 664
/// / 359, with this rule 3 931 / 2 583 / 1 485, the GPU frame within its run noise at all three; the reference pixel from
/// 222 km cost 19 % more pieces and 14 s more login at the ground and from 56 km 64 % and 26 s, for pictures there within
/// two runs' noise — the ranges over the horizon hold half the ground's pieces and the map already carries their shade.
pub const FULL_PIXEL_RUNG: u8 = 11;

/// The fine level's texels per side: the finer rung's columns `−2..=125` over the piece (its own `−1..=62` at two to a
/// cell, `2·u + ½`, with the bilinear filter's reach).
pub const FINE_TEXELS: usize = 128;
/// The finer rung's local column of the fine level's first texel.
pub const FINE_FIRST: i32 = -2;
/// The own level's texels per side: the piece's own columns `−1..=62`, where its vertices stand.
pub const OWN_TEXELS: usize = 64;
/// The piece's local column of the own level's first texel.
pub const OWN_FIRST: i32 = -1;
const _: () = assert!(OWN_TEXELS == CHUNK_EDGE + 2);
const _: () = assert!(FINE_TEXELS == 2 * CHUNK_EDGE + 4);

/// ★ ONE TEXEL: the normal's three components as `n·½ + ½` in 1/255, then the narrower river's share in 1/255.
#[must_use]
pub fn texel(normal: DVec3, river: u8) -> [u8; 4] {
    let q = |c: f64| ((c * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
    [q(normal.x), q(normal.y), q(normal.z), river]
}

/// The unit normal a texel holds (the shader's own unpacking, step for step, before its filter).
#[must_use]
pub fn texel_normal(t: [u8; 4]) -> DVec3 {
    let c = |b: u8| f64::from(b) / 255.0 * 2.0 - 1.0;
    DVec3::new(c(t[0]), c(t[1]), c(t[2])).normalize_or_zero()
}

/// ★ WHAT GROUND A MAP'S FINE LEVEL STOOD ON: the piece's own view, the view with the 16 m level off, the rough view
/// (the 8 km ground), or none (the own level spread over the fine one: the finer rung's ground not here at all). Every
/// answer but the first builds the piece again once the finer ground lands (`ChunkLane::upgradable`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FineGround {
    Whole,
    Coarse,
    Rough,
    Own,
}

/// ★ A PIECE'S DETAIL MAP: the fine level's `FINE_TEXELS²` texels and the own level's `OWN_TEXELS²`, each in rows (the
/// face's second axis outer, its first fastest), the ground its fine level stood on, and ★ THE MATERIAL WORDS
/// (`crate::substance::material_map`, the node laws' shares on the piece's coarser grid).
#[derive(Clone, Debug, PartialEq)]
pub struct DetailMap {
    pub fine: Vec<[u8; 4]>,
    pub own: Vec<[u8; 4]>,
    pub fine_ground: FineGround,
    pub material: crate::substance::MaterialMap,
    /// ★ THE ROCK RECORD'S BANDS (S4a, `crate::outcrop`): each material texel's contacts and rocks; `None` where the world
    /// holds no record (the material words draw it as before).
    pub structure: Option<crate::outcrop::StructureMap>,
}

impl DetailMap {
    /// The bytes the map uploads.
    #[must_use]
    pub fn bytes(&self) -> usize {
        4 * (self.fine.len()
            + self.own.len()
            + self.material.a.len()
            + self.material.b.len()
            + self.material.c.len()
            + self.material.d.len()
            + self.material.e.len()
            + self.material.g.len())
    }
}

/// The surface points and sites of a `side × side` patch of a rung's columns from local column `(first, first)` of the
/// chunk column `(face, rung, x, y)`, one column wider on each side for the central differences; `None` where a column
/// is not held.
fn patch(
    body: &BodyDefinition,
    field: Option<&SharedField>,
    (face, rung, x, y): (Face, u8, i32, i32),
    first: i32,
    side: usize,
) -> Option<Vec<(DVec3, Site)>> {
    let read = field.map(|f| &**f as &dyn vd_terrain::artifact::ZField);
    let columns = column_patch(
        body,
        read,
        (face, rung),
        (x, y),
        (first - 1, first - 1),
        (side + 2, side + 2),
    )?;
    Some(
        columns
            .into_iter()
            .map(|(axes, h, site)| (DVec3::from_array(surface_point_m(axes, h)), site))
            .collect(),
    )
}

/// ★ ONE LEVEL'S TEXELS from its patch (`(side + 2)²` points, one column of margin): each texel's normal by the central
/// differences, facing out along its own point, and its river share (`rivers`, the texels in rows). A difference that
/// vanishes (the corner phantom's) reads the radial.
fn level_texels(points: &[(DVec3, Site)], side: usize, rivers: &[u8]) -> Vec<[u8; 4]> {
    let w = side + 2;
    let at = |a: usize, b: usize| points[b * w + a].0;
    let mut out = Vec::with_capacity(side * side);
    for b in 1..=side {
        for a in 1..=side {
            let p = points[b * w + a].0;
            let du = at(a + 1, b) - at(a - 1, b);
            let dv = at(a, b + 1) - at(a, b - 1);
            let radial = p.normalize_or_zero();
            let n = du.cross(dv).normalize_or_zero();
            let n = if n == DVec3::ZERO {
                radial
            } else {
                n * n.dot(radial).signum()
            };
            out.push(texel(n, rivers[(b - 1) * side + a - 1]));
        }
    }
    out
}

/// ★ THE RIVER SHARES OF A LEVEL'S TEXELS, in rows: the `side × side` columns of `rung` from local column `(first, first)`
/// of the chunk column `(face, rung, x, y)` — read as one block where the field holds their water whole on the piece's
/// face (`ZField::fine_water_block`, the speed work 2026-10-23), else column by column at each texel's own site
/// ([`river_at`]), which the block answers to the bit.
fn rivers(
    body: &BodyDefinition,
    field: Option<&SharedField>,
    (face, rung, x, y): (Face, u8, i32, i32),
    (first, side): (i32, usize),
    points: &[(DVec3, Site)],
) -> Vec<u8> {
    let edge = CHUNK_EDGE as i32;
    let (i0, j0) = (x * edge + first, y * edge + first);
    let n = body.ladder().cells_per_edge(rung) as i32;
    let inside = |c: i32| (c >= 0) & (c + side as i32 <= n);
    let block = field
        .filter(|_| inside(i0) & inside(j0))
        .and_then(|f| f.fine_water_block(face, rung, (i0, j0), (side, side)));
    if let Some(block) = block {
        return block.into_iter().map(crate::chunks::share_of).collect();
    }
    let w = side + 2;
    (1..=side)
        .flat_map(|b| (1..=side).map(move |a| (a, b)))
        .map(|(a, b)| river_at(field, rung, points[b * w + a].1))
        .collect()
}

/// The own level spread over the fine level's texels by the bilinear filter: a fine texel at the finer rung's column
/// `a'` stands at the piece's `u = (a' − ½)/2`.
fn spread_own(own: &[[u8; 4]]) -> Vec<[u8; 4]> {
    let read = |a: i32, b: i32| -> [f64; 4] {
        let a = (a - OWN_FIRST).clamp(0, OWN_TEXELS as i32 - 1) as usize;
        let b = (b - OWN_FIRST).clamp(0, OWN_TEXELS as i32 - 1) as usize;
        own[b * OWN_TEXELS + a].map(f64::from)
    };
    let mut out = Vec::with_capacity(FINE_TEXELS * FINE_TEXELS);
    for j in 0..FINE_TEXELS as i32 {
        for i in 0..FINE_TEXELS as i32 {
            let u = (f64::from(FINE_FIRST + i) - 0.5) / 2.0;
            let v = (f64::from(FINE_FIRST + j) - 0.5) / 2.0;
            let (a, b) = (u.floor() as i32, v.floor() as i32);
            let (fu, fv) = (u - u.floor(), v - v.floor());
            let mut t = [0.0f64; 4];
            for (k, w) in [
                ((0, 0), (1.0 - fu) * (1.0 - fv)),
                ((1, 0), fu * (1.0 - fv)),
                ((0, 1), (1.0 - fu) * fv),
                ((1, 1), fu * fv),
            ] {
                let s = read(a + k.0, b + k.1);
                for c in 0..4 {
                    t[c] += w * s[c];
                }
            }
            out.push(t.map(|c| c.round().clamp(0.0, 255.0) as u8));
        }
    }
    out
}

/// The narrower river's share at a column of `rung` over `field`: the fine water's wet share where no water holds the
/// cell whole (`chunks::share_of`), nought on a corner phantom or without a field.
fn river_at(field: Option<&SharedField>, rung: u8, site: Site) -> u8 {
    match (field, Face::from_index(site.face)) {
        (Some(f), Some(face)) if site.face != CORNER_FACE => {
            crate::chunks::share_of(f.fine_water(face, rung, rung, site.i, site.j))
        }
        _ => 0,
    }
}

/// The field a rung reads on a view: the artifact's (`ArtifactCache::field_at_rung`), or the recipe's own relief without
/// one (`Some(None)`); `None` where the view holds none at that rung.
fn rung_field(
    body: &BodyDefinition,
    view: Option<&ArtifactCache>,
    rung: u8,
) -> Option<Option<SharedField>> {
    match (view, body.macro_lattice()) {
        (Some(a), Some(lattice)) => a.field_at_rung(&lattice, rung).map(Some),
        _ => Some(None),
    }
}

/// ★ THE FINER RUNG'S PIECES UNDER A PIECE (ruling B124): the four whose columns its detail map's fine level reads —
/// none at rung nought, and none past the body's edge.
#[must_use]
pub fn finer_keys(body: &BodyDefinition, key: ChunkKey) -> Vec<ChunkKey> {
    if key.rung == 0 {
        return Vec::new();
    }
    [(0, 0), (1, 0), (0, 1), (1, 1)]
        .into_iter()
        .map(|(i, j)| ChunkKey {
            face: key.face,
            rung: key.rung - 1,
            x: 2 * key.x + i,
            y: 2 * key.y + j,
            z: 2 * key.z,
        })
        .filter(|k| vd_terrain::chunk::in_ladder(body, *k))
        .collect()
}

/// ★ THE GROUND A PIECE'S FINE LEVEL STARTS ON, by the very predicate its rebuild reads (`ChunkLane::upgradable`): the
/// rough view where a finer piece under it would stand on the rough ground, the view with the 16 m level off where one
/// would stand on the 128 m ground under the 16 m level, else the piece's own view.
#[must_use]
pub fn fine_ground_of(
    body: &BodyDefinition,
    artifact: Option<&ArtifactCache>,
    key: ChunkKey,
) -> FineGround {
    let (Some(a), Some(lattice)) = (artifact, body.macro_lattice()) else {
        return FineGround::Whole;
    };
    let finer = finer_keys(body, key);
    if finer.iter().any(|k| a.is_rough(&lattice, *k)) {
        FineGround::Rough
    } else if finer.iter().any(|k| a.is_coarse(&lattice, *k)) {
        FineGround::Coarse
    } else {
        FineGround::Whole
    }
}

/// ★ THE DETAIL MAP OF A PIECE'S FOOTPRINT `(face, rung, x, y)` on the view `artifact` (the piece's own build view):
/// the own level on the piece's own field, the fine level on the finer rung's from the ground `start`
/// ([`fine_ground_of`]) — on that view where it holds every column the level reads, else on the next coarser view (a
/// column past the finer pieces' own, on a tile not here), else the own level spread over it. ★ RUNG NOUGHT has no finer
/// rung: its fine level is its own level spread (the textured ground, the surface design §6.3 — every ground piece carries
/// a map, so its slot and the materials' lattice reach the ground at a walker's feet on the one path). The material words
/// are the node laws' on the rows the view holds (`crate::substance::material_map`, the realm's nodes kept in `book`).
/// `None` where the own level's columns are not held.
#[must_use]
pub fn detail_map(
    body: &BodyDefinition,
    artifact: Option<&ArtifactCache>,
    (realm, book): (RealmId, &crate::substance::NodeBook),
    (face, rung, x, y): (Face, u8, i32, i32),
    start: FineGround,
) -> Option<DetailMap> {
    detail_map_at(
        body,
        artifact,
        (realm, book),
        (face, rung, x, y),
        start,
        None,
    )
}

/// [`detail_map`] at the sky's season's step `season` (ruling B221: the material words' wet ground,
/// `crate::substance::material_map_at`).
#[must_use]
pub fn detail_map_at(
    body: &BodyDefinition,
    artifact: Option<&ArtifactCache>,
    (realm, book): (RealmId, &crate::substance::NodeBook),
    (face, rung, x, y): (Face, u8, i32, i32),
    start: FineGround,
    season: Option<i64>,
) -> Option<DetailMap> {
    let own_field = rung_field(body, artifact, rung)?;
    let own_points = patch(
        body,
        own_field.as_ref(),
        (face, rung, x, y),
        OWN_FIRST,
        OWN_TEXELS,
    )?;
    let own_rivers = rivers(
        body,
        own_field.as_ref(),
        (face, rung, x, y),
        (OWN_FIRST, OWN_TEXELS),
        &own_points,
    );
    let own = level_texels(&own_points, OWN_TEXELS, &own_rivers);
    let material =
        crate::substance::material_map_at(body, artifact, realm, book, (face, rung, x, y), season);
    // ★ THE ROCK RECORD'S BANDS (S4a) on the piece's own ground; `VD_RECORD_DRAW=0` draws the old way (a bench control, retired
    // with S6).
    let structure = match (artifact, own_field.as_ref()) {
        _ if std::env::var("VD_RECORD_DRAW").is_ok_and(|v| v == "0") => None,
        (Some(a), Some(f)) => {
            crate::outcrop::structure_map(body, a, (realm, &book.records), &**f, (face, rung, x, y))
        }
        _ => None,
    };
    let Some(finer) = rung.checked_sub(1) else {
        return Some(DetailMap {
            fine: spread_own(&own),
            own,
            fine_ground: FineGround::Own,
            material,
            structure,
        });
    };
    // ★ NEVER A GROUND COARSER THAN THE PIECE'S OWN (2026-12-17, the descent film's wave at the rung 8/9 switch): MEASURED
    // (`VD_DEBUG_DETAIL_GROUND=1`, the descent 140 → 70 km) a third of rung 9's maps built with their fine level on the rough
    // view — the 8 km rows, smoother than the piece's own 512 m ground — where the finer ground under them had not landed. A
    // fine level the finer ground does not hold is now the piece's own level spread; the piece is built again once that
    // ground lands, as before. (The descent's pictures did not change with it: the wave's carrier is elsewhere — the far
    // design §17.)
    let coarse = artifact.map(ArtifactCache::coarse_view);
    let views = [
        (artifact, FineGround::Whole),
        (coarse.as_ref(), FineGround::Coarse),
    ];
    // (`VD_DEBUG_FINE_OWN=1`, a diagnostic: every fine level the piece's own spread — what the shade owes the finer rung.)
    static FINE_OWN: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("VD_DEBUG_FINE_OWN").is_ok_and(|v| v.trim() == "1"));
    let from = if *FINE_OWN {
        views.len()
    } else {
        views.iter().position(|(_, g)| *g == start).unwrap_or(views.len())
    };
    let fine = views[from..].iter().find_map(|(view, ground)| {
        let field = rung_field(body, *view, finer)?;
        let points = patch(
            body,
            field.as_ref(),
            (face, finer, 2 * x, 2 * y),
            FINE_FIRST,
            FINE_TEXELS,
        )?;
        let fine_rivers = rivers(
            body,
            field.as_ref(),
            (face, finer, 2 * x, 2 * y),
            (FINE_FIRST, FINE_TEXELS),
            &points,
        );
        Some((level_texels(&points, FINE_TEXELS, &fine_rivers), *ground))
    });
    let (fine, fine_ground) = fine.unwrap_or_else(|| (spread_own(&own), FineGround::Own));
    count_fine_ground(rung, fine_ground);
    Some(DetailMap {
        fine,
        own,
        fine_ground,
        material,
        structure,
    })
}

/// ★ THE FINE LEVELS' GROUND BY RUNG (a diagnostic, `VD_DEBUG_DETAIL_GROUND=1`; 2026-12-17, the descent's wave at the rung 8/9
/// switch): every map built counted by its rung and the ground its fine level stood on, the counts logged every 256 maps.
static FINE_GROUND_COUNTS: [[std::sync::atomic::AtomicU64; 4]; 24] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 4] }; 24];

fn count_fine_ground(rung: u8, ground: FineGround) {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| std::env::var("VD_DEBUG_DETAIL_GROUND").is_ok_and(|v| v.trim() == "1"));
    static MAPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if !*ON {
        return;
    }
    use std::sync::atomic::Ordering::Relaxed;
    let g = match ground {
        FineGround::Whole => 0,
        FineGround::Coarse => 1,
        FineGround::Rough => 2,
        FineGround::Own => 3,
    };
    FINE_GROUND_COUNTS[usize::from(rung).min(23)][g].fetch_add(1, Relaxed);
    if MAPS.fetch_add(1, Relaxed) % 256 == 255 {
        let rows: Vec<String> = (6..14)
            .map(|r| {
                let c = &FINE_GROUND_COUNTS[r];
                format!(
                    "r{r} whole {} coarse {} rough {} own {}",
                    c[0].load(Relaxed),
                    c[1].load(Relaxed),
                    c[2].load(Relaxed),
                    c[3].load(Relaxed)
                )
            })
            .collect();
        eprintln!("THE DETAIL MAPS' FINE GROUND: {}", rows.join("; "));
    }
}

/// How many detail maps the workers keep: the pieces of one footprint stacked along the radial share one.
pub const DETAIL_CACHE_ENTRIES: usize = 64;

/// The key of a footprint's map: the realm, the view it stood on (`chunks::GroundId`), the ground its fine level started
/// on, the face, rung and column.
type DetailId = (
    RealmId,
    crate::chunks::GroundId,
    u8,
    u8,
    u8,
    i32,
    i32,
    Option<i64>,
);

/// The maps held, and their ids oldest first.
type DetailStore = (BTreeMap<DetailId, Arc<DetailMap>>, VecDeque<DetailId>);

/// ★ THE DETAIL MAPS THE WORKERS SHARE: a footprint's map is built once for the pieces stacked over it on one ground,
/// the oldest forgotten past [`DETAIL_CACHE_ENTRIES`]. Two workers that miss together both build it (the same bytes).
#[derive(Debug, Default)]
pub struct DetailCache {
    store: Mutex<DetailStore>,
    /// ★ AND THE NODES the material words read (`crate::substance::NodeBook`), per realm and artifact digest, with each
    /// realm's words.
    nodes: crate::substance::NodeBook,
}

impl DetailCache {
    /// The map of `key`'s footprint on `artifact` from the ground `start` at the sky's season's step `season` (ruling
    /// B221), from the cache or built now; `None` where [`detail_map_at`] gives none.
    pub fn map(
        &self,
        realm: RealmId,
        body: &BodyDefinition,
        artifact: Option<&ArtifactCache>,
        key: ChunkKey,
        (start, season): (FineGround, Option<i64>),
    ) -> Option<Arc<DetailMap>> {
        let id = (
            realm,
            crate::chunks::ground_id(artifact),
            start as u8,
            key.face.index(),
            key.rung,
            key.x,
            key.y,
            season,
        );
        let kept = self.lock().0.get(&id).cloned();
        if let Some(m) = kept {
            // ★ (Ruling B379: a map whose words waited for canopy planes now made is built again — the piece is built again for
            // them, and the kept map would hand it the same words.)
            let made = !m.material.canopy_wait.is_empty()
                && artifact.is_some_and(|a| {
                    crate::ecotone::planes_ready(realm, a, &m.material.canopy_wait)
                });
            if !made {
                return Some(m);
            }
        }
        let map = Arc::new(detail_map_at(
            body,
            artifact,
            (realm, &self.nodes),
            (key.face, key.rung, key.x, key.y),
            start,
            season,
        )?);
        let mut store = self.lock();
        if store.0.insert(id, Arc::clone(&map)).is_none() {
            store.1.push_back(id);
        }
        while store.1.len() > DETAIL_CACHE_ENTRIES {
            if let Some(old) = store.1.pop_front() {
                store.0.remove(&old);
            }
        }
        Some(map)
    }

    /// Forget a realm's maps, its nodes and its words.
    pub fn forget(&self, realm: RealmId) {
        let mut store = self.lock();
        store.0.retain(|id, _| id.0 != realm);
        store.1.retain(|id| id.0 != realm);
        self.nodes.forget(realm);
    }

    /// ★ THE NODES the material words read, and each realm's words (`crate::substance::NodeBook`).
    #[must_use]
    pub fn nodes(&self) -> &crate::substance::NodeBook {
        &self.nodes
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, DetailStore> {
        self.store
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn realm() -> RealmId {
        RealmId::Planet(3)
    }

    fn book() -> crate::substance::NodeBook {
        crate::substance::NodeBook::default()
    }

    #[test]
    fn a_texel_holds_its_normal_within_its_step_and_its_river_share() {
        for n in [
            DVec3::new(0.0, 0.0, 1.0),
            DVec3::new(0.3, -0.5, 0.8).normalize(),
            DVec3::new(-1.0, 0.2, 0.05).normalize(),
        ] {
            let t = texel(n, 77);
            assert_eq!(t[3], 77);
            // Each component within half a step of 2/255.
            assert!(texel_normal(t).angle_between(n) < 0.01, "{n:?} → {t:?}");
        }
    }

    /// The points of a tilted plane through the point `origin`, `side + 2` a row, as a patch reads them.
    fn plane(origin: DVec3, u: DVec3, v: DVec3, side: usize) -> Vec<(DVec3, Site)> {
        let site = Site {
            face: 0,
            i: 0,
            j: 0,
        };
        (0..side + 2)
            .flat_map(|b| (0..side + 2).map(move |a| (a, b)))
            .map(|(a, b)| (origin + u * a as f64 + v * b as f64, site))
            .collect()
    }

    #[test]
    fn a_planes_texels_hold_its_normal_facing_out_and_their_river_by_site() {
        let origin = DVec3::new(0.0, 0.0, 6.0e6);
        let u = DVec3::new(10.0, 0.0, 3.0);
        let v = DVec3::new(0.0, 10.0, -1.0);
        let want = u.cross(v).normalize();
        // The patch's axes wound either way: the normal faces out along the point's radial both times.
        for (u, v) in [(u, v), (v, u)] {
            let texels = level_texels(&plane(origin, u, v, 4), 4, &[9; 16]);
            assert_eq!(texels.len(), 16);
            for t in texels {
                assert!(texel_normal(t).angle_between(want) < 0.01);
                assert_eq!(t[3], 9);
            }
        }
        // A patch with no extent (every point one) reads the radial.
        let flat = level_texels(&plane(origin, DVec3::ZERO, DVec3::ZERO, 2), 2, &[0; 4]);
        assert!(texel_normal(flat[0]).angle_between(DVec3::Z) < 0.01);
    }

    #[test]
    fn the_own_level_spread_over_the_fine_one_keeps_an_even_level_even() {
        let own = vec![[10, 200, 128, 40]; OWN_TEXELS * OWN_TEXELS];
        let fine = spread_own(&own);
        assert_eq!(fine.len(), FINE_TEXELS * FINE_TEXELS);
        assert!(fine.iter().all(|t| *t == [10, 200, 128, 40]));
    }

    #[test]
    fn a_piece_reads_the_four_finer_pieces_under_it_and_rung_nought_none() {
        let body = vd_terrain::home::home_planet();
        let key = ChunkKey {
            face: Face::PosX,
            rung: 5,
            x: 3,
            y: 7,
            z: 2,
        };
        let finer = finer_keys(&body, key);
        assert_eq!(finer.len(), 4);
        for k in &finer {
            assert_eq!((k.face, k.rung, k.z), (Face::PosX, 4, 4));
            assert!((6..=7).contains(&k.x) && (14..=15).contains(&k.y));
        }
        assert!(finer_keys(&body, ChunkKey { rung: 0, ..key }).is_empty());
        // Without an artifact every piece's fine level stands on the recipe's own relief.
        assert_eq!(fine_ground_of(&body, None, key), FineGround::Whole);
    }

    #[test]
    fn two_neighbouring_pieces_shade_their_shared_columns_alike_and_rung_nought_has_no_map() {
        let body = vd_terrain::home::home_planet();
        let (rung, x, y) = (6u8, 40, 21);
        let map = |x: i32| {
            detail_map(
                &body,
                None,
                (realm(), &book()),
                (Face::PosY, rung, x, y),
                FineGround::Whole,
            )
            .expect("a map")
        };
        let (left, right) = (map(x), map(x + 1));
        assert_eq!(left.fine.len(), FINE_TEXELS * FINE_TEXELS);
        assert_eq!(left.own.len(), OWN_TEXELS * OWN_TEXELS);
        assert_eq!(left.fine_ground, FineGround::Whole);
        let edge = CHUNK_EDGE;
        // The own level: the left piece's columns 61 and 62 are the right piece's −1 and 0.
        for b in 0..OWN_TEXELS {
            for a in 0..2 {
                assert_eq!(
                    left.own[b * OWN_TEXELS + edge + a],
                    right.own[b * OWN_TEXELS + a],
                    "own level, row {b}, column {a}"
                );
            }
        }
        // The fine level: the left piece's finer columns 122..=125 are the right piece's −2..=1.
        for b in 0..FINE_TEXELS {
            for a in 0..4 {
                assert_eq!(
                    left.fine[b * FINE_TEXELS + 2 * edge + a],
                    right.fine[b * FINE_TEXELS + a],
                    "fine level, row {b}, column {a}"
                );
            }
        }
        // The ground has relief: not every normal is the same.
        assert!(left.fine.iter().any(|t| *t != left.fine[0]));
        // ★ Rung nought: its own level, spread over its fine level (no finer rung).
        let nought = detail_map(
            &body,
            None,
            (realm(), &book()),
            (Face::PosY, 0, x, y),
            FineGround::Whole,
        )
        .expect("a map at rung nought");
        assert_eq!(nought.fine_ground, FineGround::Own);
        assert_eq!(nought.fine, spread_own(&nought.own));
    }

    /// ★ THE FLOAT ROOT SHADES AS THE INTEGER DIRECTION (the speed work, 2026-10-23): a patch's points put on the sphere
    /// by the float root of their axis sums give the texels the column pass's integer directions give, but at a texel's
    /// rounding edge — at most one level, on a few texels in a thousand at worst (MEASURED on this piece: none of 3 600).
    #[test]
    fn the_float_root_shades_as_the_integer_direction() {
        let body = vd_terrain::home::home_planet();
        let (face, rung, x, y) = (Face::PosY, 5u8, 80, 42);
        let pass =
            vd_terrain::chunk::column_field(&body, None, face, rung, x, y).expect("a column");
        let edge = CHUNK_EDGE;
        let columns =
            column_patch(&body, None, (face, rung), (x, y), (0, 0), (edge, edge)).expect("a patch");
        let one = f64::from(1u32 << 20) * f64::from(1u32 << 20);
        let (float, integer): (Vec<_>, Vec<_>) = columns
            .iter()
            .zip(&pass.columns)
            .map(|(&(axes, h, site), &(dir, pass_h, _))| {
                assert_eq!(h, pass_h);
                let point = DVec3::from_array(surface_point_m(axes, h));
                let unit = DVec3::from_array(dir.map(|d| d.raw() as f64 / one));
                ((point, site), (unit * point.length(), site))
            })
            .unzip();
        let side = edge - 2;
        let (a, b) = (
            level_texels(&float, side, &vec![0; side * side]),
            level_texels(&integer, side, &vec![0; side * side]),
        );
        let moved = a.iter().zip(&b).filter(|(p, q)| p != q).count();
        let widest = a
            .iter()
            .zip(&b)
            .flat_map(|(p, q)| p.iter().zip(q).map(|(m, n)| m.abs_diff(*n)))
            .max()
            .unwrap_or(0);
        assert!(widest <= 1, "a texel moved {widest} levels");
        assert!(
            moved * 200 <= a.len(),
            "{moved} of {} texels moved",
            a.len()
        );
    }

    #[test]
    fn the_pieces_stacked_over_a_footprint_share_one_map_and_a_forgotten_realm_builds_again() {
        let body = vd_terrain::home::home_planet();
        let cache = DetailCache::default();
        let realm = RealmId::Planet(7);
        let key = ChunkKey {
            face: Face::NegZ,
            rung: 8,
            x: 5,
            y: 9,
            z: 0,
        };
        let first = cache
            .map(realm, &body, None, key, (FineGround::Whole, None))
            .expect("a map");
        let stacked = cache
            .map(
                realm,
                &body,
                None,
                ChunkKey { z: 1, ..key },
                (FineGround::Whole, None),
            )
            .expect("a map");
        assert!(Arc::ptr_eq(&first, &stacked));
        let material = crate::substance::MATERIAL_TEXELS * crate::substance::MATERIAL_TEXELS;
        assert_eq!(
            first.bytes(),
            4 * (FINE_TEXELS * FINE_TEXELS + OWN_TEXELS * OWN_TEXELS + 5 * material)
        );
        // No artifact: today's paint on every material texel.
        assert_eq!(first.material, crate::substance::MaterialMap::today());
        cache.forget(realm);
        let again = cache
            .map(realm, &body, None, key, (FineGround::Whole, None))
            .expect("a map");
        assert!(!Arc::ptr_eq(&first, &again));
        assert_eq!(*first, *again);
    }
}
