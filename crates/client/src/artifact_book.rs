//! ★ THE ARTIFACT BOOK — the client's side of the artifact ship (the landform arc, slice 8c stage
//! C4c; the owner's ruling of 2026-09-19: the solve runs once on the server, its artifact is saved
//! in the shard's db and shipped to every client).
//!
//! A realm's shard ships its artifact in three shapes, relayed by the gateway as
//! `ServerControlMsg::ArtifactPart`: the HEAD (what the artifact is), the PYRAMID's levels in parts
//! (the globe from orbit), and TILES of node rows (the valley under the boots). The book assembles
//! them per realm and hands the chunk builder a FIELD to read: a pyramid level for a coarse rung,
//! the tiles for a fine one. A chunk whose field is not whole yet WAITS while the coarser rung
//! stands (ruling F9); a part for a realm whose head has not arrived is refused and counted; a part
//! of the wrong shape is refused and counted; nothing here is guessed.
//!
//! The book is SHARED with the renderer by pointer (`Arc<ArtifactBook>` on the render snapshot) and
//! replaced by copy-on-write as parts land: a cache's levels and tiles sit behind their own `Arc`s,
//! so the copy is pointer bumps, never rows. The parts still assembling live beside the book, on
//! the receiver alone.
//!
//! **Example.** A pilot logs in aboard a hull in orbit of the home planet. The planet's head
//! arrives, then its six pyramid levels over a second, and the client states `ArtifactHeld`; the
//! renderer's coarse chunks read level 6 first (the coarsest, shipped first) and the finer levels as
//! they land. She lands: the tiles under her boots arrive four a tick, and each fine chunk builds
//! the moment every tile its stencil reads is here.

use std::collections::BTreeMap;
use std::sync::Arc;

use vd_core::pose::RealmId;
use vd_terrain::artifact::{
    CoastCounts, PyramidField, Row, Tile, TileCache, ZField, tile_width, tiles_of_chunk,
};
use vd_terrain::chunk::ChunkKey;
use vd_terrain::fine::l1::TileKey;
use vd_terrain::fine::level::FineLevel;
use vd_terrain::fine::read::{FineBook, FineField, L1_TOP_RUNG, applies};
use vd_terrain::macro_lattice::MacroLattice;
use vd_wire::channels::BulkMsg;

/// What a realm's head stated about its artifact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArtifactHead {
    pub world_tag: u64,
    pub version: u32,
    pub edge: u32,
    pub digest: [u64; 2],
    pub tiles_per_edge: u32,
    pub levels: u32,
    /// The sea's level, whole metres over the ladder radius, or `i16::MIN` for a dry body (C5).
    pub sea_m: i16,
    /// ★ HOW MANY COAST PARTS FOLLOW (2026-09-22, ruling W10): the parts of the realm's coast
    /// mask. The cache is whole only when every one is here.
    pub coast_parts: u32,
    /// ★ THE DRAWN GROUND'S RANGE (ruling B55): the lowest and highest height the realm's macro
    /// field can draw, whole metres over the ladder radius — what the body's band is sized from.
    pub low_m: i32,
    pub high_m: i32,
    /// ★ HOW MANY SEA-WIND PARTS FOLLOW (ruling B109): the parts of the realm's year surface wind; zero where it ships
    /// none. The cache is whole only when every one is here.
    pub wind_parts: u32,
    /// ★ WHETHER EACH TILE'S ROCK RECORD FOLLOWS IT (ruling B263): a tile that arrives without its record inline waits in
    /// the receiver for its [`BulkMsg::ArtifactRecordPart`]s and is held only with them.
    pub records: bool,
}

impl ArtifactHead {
    /// The sea as the head states it: `None` for a dry body.
    #[must_use]
    pub fn sea(&self) -> Option<i32> {
        (self.sea_m != vd_terrain::artifact::DRY_M).then_some(i32::from(self.sea_m))
    }

    /// ★ WHETHER BOTH HEADS STATE ONE GROUND (F8-15d, ruling PH83): everything but the counts of the parts that can land late.
    /// The realm's computer says the same ground again when its climate's record or its far shares land.
    fn is_of_one_ground(&self, other: &ArtifactHead) -> bool {
        let ground = |head: &ArtifactHead| ArtifactHead {
            coast_parts: 0,
            wind_parts: 0,
            ..*head
        };
        ground(self) == ground(other)
    }
}

/// A field a chunk build reads, shared with the builders.
pub type SharedField = Arc<dyn ZField + Send + Sync>;

/// What the book answers a chunk that asks for its field.
#[derive(Clone)]
pub enum FieldPick {
    /// The field, whole for this chunk: build.
    Ready(SharedField),
    /// ★ THE ROUGH GROUND (ruling B86 item 7, the safety net): the fine level serves this chunk but a fine tile it reads
    /// has not landed. Build now on the field under the fine ground (the macro rows and their octaves), on the cache's
    /// rough view ([`ArtifactCache::rough_view`]), and again when the tiles land: the rough ground stands only where no
    /// fine ground has arrived, never over it.
    Rough(SharedField),
    /// ★ THE 128 m GROUND UNDER THE 16 m LEVEL (ruling B95): the 16 m level serves this chunk but a 16 m tile it reads
    /// has not landed, while every 128 m tile it reads has. Build now on today's 128 m ground (the cache's coarse view,
    /// [`ArtifactCache::coarse_view`]) and again when the 16 m tiles land — never the 8 km ground, and never a reason for
    /// the login's loading screen to wait.
    Coarse(SharedField),
    /// The level is still assembling, or a tile the stencil reads has not arrived: the coarser
    /// rung stands.
    Waiting,
}

impl std::fmt::Debug for FieldPick {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FieldPick::Ready(field) => write!(f, "Ready(level {})", field.level()),
            FieldPick::Rough(field) => write!(f, "Rough(level {})", field.level()),
            FieldPick::Coarse(field) => write!(f, "Coarse(level {})", field.level()),
            FieldPick::Waiting => write!(f, "Waiting"),
        }
    }
}

/// How many epochs one cache may state before the next cache's begin ([`first_epoch`]): far more changes than a cache
/// sees in a life.
const EPOCHS_A_CACHE: u64 = 1 << 32;

/// ★ EVERY CACHE STATES EPOCHS OF ITS OWN (the speed work, 2026-10-21): a new cache's first epoch lies past every epoch a
/// cache before it in this process could state, so a realm forgotten and served again never states an epoch its first
/// life stated, and one epoch of one digest names one content — what the builders' shared column passes are keyed by
/// (`crate::chunks::GroundId`).
fn first_epoch() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(EPOCHS_A_CACHE, std::sync::atomic::Ordering::Relaxed)
}

/// An artifact's digest and the number of late records landed under it ([`ArtifactCache::stamp`]).
pub type ArtifactStamp = ([u64; 2], u32);

/// One realm's artifact as the client holds it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArtifactCache {
    pub head: ArtifactHead,
    /// Level `k` at index `k − 1`; `None` while its parts assemble.
    pyramid: Vec<Option<Arc<PyramidField>>>,
    /// ★ THE LEVELS AS THEY CAME, by the same index, from the first far record on (F8-15d, ruling PH83): a newer far record is
    /// folded into these, never into the last one's fold. They cost what the levels cost: two bytes a block, four where the
    /// realm states its water words.
    told: Vec<Option<Arc<PyramidField>>>,
    tiles: Arc<TileCache>,
    /// ★ THE COAST MASK (2026-09-22, ruling W10): one bit per FINE macro node, set where the node
    /// stands at or under the sea; `None` while its parts assemble. Every pyramid level shares it
    /// by pointer, so a far rung reads the water's side from the fine row's own word and the
    /// shoreline stands in one place at every rung.
    coast: Option<Arc<[u8]>>,
    /// ★ THE COAST COUNTS (2026-09-22, ruling W15): the wet-node counts folded from the mask the
    /// moment the mask is whole, shared by pointer with every level. They are DERIVED, so no byte
    /// of them crosses the wire: the client folds what the server folds, from one mask.
    counts: Option<Arc<CoastCounts>>,
    /// ★ THE SEA'S WIND (ruling B109): the year's surface wind of each climate cell, `None` while its parts assemble or
    /// where the head announces none.
    wind: Option<Arc<vd_terrain::sea_wind::SeaWind>>,
    /// Whether the head announced a wind whose whole record this client cannot read: then none is owed.
    wind_unread: bool,
    /// ★ THE FINE TILES (the fine ground's way in, B2): the finished 128 m tiles the realm's shard shipped, `None` until
    /// the first lands (it states the tile's side). Shared by pointer; each tile's heights by pointer inside it.
    fine: Option<Arc<FineBook>>,
    /// ★ THE 16 m TILES (ruling B95): the finished 16 m tiles the realm's shard shipped, `None` until the first lands.
    finer: Option<Arc<FineBook>>,
    /// ★ A ROUGH VIEW (B86 item 7): the fine level is off — every rung reads the field under the fine ground. A chunk
    /// whose fine tiles have not landed is built on this view and built again on the whole cache when they land.
    rough: bool,
    /// ★ A COARSE VIEW (ruling B95): the 16 m level is off — every rung reads the 128 m ground at most. A chunk whose 16 m
    /// tiles have not landed is built on this view and built again on the whole cache when they land.
    coarse: bool,
    /// ★ THE FAR LAKES APPLIED (ruling B116 part 2): for each pyramid level `k` at index `k − 1`, the blocks the far lake
    /// list folded into it (their heights and water words now the list's majority class); `None` until the list lands.
    far: Option<Arc<Vec<std::collections::BTreeSet<u32>>>>,
    /// The far lake list's rows themselves, by node (each node under or beside a lake on the 128 m ground): a piece read
    /// on the 8 km rows takes its lakes from them.
    far_rows: Option<Arc<Vec<vd_terrain::fine::far::FarNode>>>,
    /// ★ THE SOLVED 128 m TILES (ruling B398): the far ground's record names them — the far rungs stand on the fold of the
    /// solved ground, a rung-13 column on its node's own, and the 128 m book never waits for a tile outside them. `None` for the
    /// far lakes' list or before a record lands.
    far_solved: Option<Arc<vd_terrain::fine::far::SolvedTiles>>,
    /// ★ THE FAR CANOPY (ruling B398 step 4): the canopy law's fold over the solved ground, the far ground's record's tail — a far
    /// texel's plants past the row square; `None` before the record lands or where it carries none.
    far_canopy: Option<Arc<vd_terrain::plants::far_canopy::FarCanopy>>,
    /// ★ THE FAR SHARES (ruling B247 item 3; B178 Q5's data): the fold of every node's ground by level, the coast stream's
    /// record after the mask — `None` until the coast lands, or where the shard folded none (a far texel then reads its
    /// nodes, today's paint where none is held).
    far_shares: Option<Arc<vd_terrain::far_shares::FarShares>>,
    /// ★ THE PLANTS' PIECES (rulings B386–B391): each 16 m tile's pieces of its plants record the realm's shard computed — its
    /// plane's levels as they come, its standing plants — `None` until the first lands. Shared by pointer.
    plants: Option<Arc<PlantsBook>>,
    /// Bumped on every accepted change, so a reader tells a changed cache from the one it read.
    pub epoch: u64,
    /// ★ HOW MANY LATE RECORDS LANDED under this head (2026-12-22, [`ArtifactReceiver::accept_wind`]): the realm's climate
    /// record or its far shares, computed after this client took the artifact. What was read on another number — a piece of
    /// ground, the plants' laws, a tile's trees — was read without them and is read again.
    pub late: u32,
}

impl ArtifactCache {
    /// (Tests: the cache with `book` as its 16 m tiles.)
    #[cfg(test)]
    #[must_use]
    pub(crate) fn with_finer(mut self, book: FineBook) -> ArtifactCache {
        self.finer = Some(Arc::new(book));
        self.epoch += 1;
        self
    }

    /// ★ The far shares (ruling B247 item 3), to share by pointer; `None` before the coast lands or where none ships.
    #[must_use]
    pub fn far_shares(&self) -> Option<&Arc<vd_terrain::far_shares::FarShares>> {
        self.far_shares.as_ref()
    }

    /// ★ Whether the far lake list is folded into the far levels (ruling B116 part 2).
    #[must_use]
    pub fn far_applied(&self) -> bool {
        self.far.is_some()
    }

    /// ★ The far lake list's row of an 8 km node (ruling B116 part 2): its 128 m wet share, water level and wet floor;
    /// `None` for a node no lake touches, or before the list lands.
    #[must_use]
    pub fn far_node(&self, node: u32) -> Option<vd_terrain::fine::far::FarNode> {
        let rows = self.far_rows.as_ref()?;
        rows.binary_search_by_key(&node, |r| r.node)
            .ok()
            .map(|i| rows[i])
    }

    /// ★ Whether the far ground's record is here (ruling B398): every solved node's row, the solved tiles.
    #[must_use]
    pub fn far_ground(&self) -> bool {
        self.far_solved.is_some()
    }

    /// ★ The far canopy (ruling B398 step 4), to share by pointer; `None` before the far ground lands or where it carries none.
    #[must_use]
    pub fn far_canopy(&self) -> Option<&Arc<vd_terrain::plants::far_canopy::FarCanopy>> {
        self.far_canopy.as_ref()
    }

    /// ★ The far lake list's row count once folded (ruling B116 part 2), for the dev state.
    #[must_use]
    pub fn far_rows_count(&self) -> Option<usize> {
        self.far_rows.as_ref().map(|rows| rows.len())
    }

    /// ★ Whether pyramid level `k`'s block `block` stands by the far lake list (ruling B116 part 2): its water is the
    /// list's, whatever side the fine node under a place states.
    #[must_use]
    pub fn far_block(&self, k: u32, block: u32) -> bool {
        self.far.as_ref().is_some_and(|f| {
            k.checked_sub(1)
                .and_then(|i| f.get(i as usize))
                .is_some_and(|s| s.contains(&block))
        })
    }

    /// The fine tiles held, if any has landed.
    #[must_use]
    pub fn fine(&self) -> Option<&Arc<FineBook>> {
        self.fine.as_ref()
    }

    /// The 16 m tiles held, if any has landed.
    #[must_use]
    pub fn finer(&self) -> Option<&Arc<FineBook>> {
        self.finer.as_ref()
    }

    /// ★ The plants' pieces held (B386–B391), `None` before the first lands.
    #[must_use]
    pub fn plants(&self) -> Option<&Arc<PlantsBook>> {
        self.plants.as_ref()
    }

    /// ★ THE FINE GROUND OVER A PICKED FIELD (B2; ruling B95): on a body where the fine levels apply, a chunk at rungs
    /// 0–12 reads its height from the 128 m tiles once every tile its stencils read is here, and until then is ROUGH
    /// (ruling B86 item 7: built on the field under the fine ground, and again when the tiles land); at the rungs the 16 m
    /// level serves (0–6) it reads the 16 m tiles once every one its stencils read is here, and until then is COARSE
    /// (built on the 128 m ground, and again when they land). Any other pick, and every pick of a rough view, stands.
    fn with_fine(&self, pick: FieldPick, key: ChunkKey, lattice: &MacroLattice) -> FieldPick {
        if self.rough || !applies(self.head.sea_m) || key.rung > L1_TOP_RUNG {
            return pick;
        }
        let FieldPick::Ready(inner) = pick else {
            return pick;
        };
        let holds = |book: &FineBook| {
            book.holds_all(
                &book.tiles_of_chunk(key.face, key.rung, key.x, key.y),
                key.rung,
            )
        };
        let Some(book) = self.fine.as_ref().filter(|b| holds(b)) else {
            return FieldPick::Rough(inner);
        };
        let field = |finer: Option<Arc<FineBook>>| {
            self.stamped(
                lattice,
                Arc::new(FineField {
                    inner: Arc::clone(&inner),
                    book: Arc::clone(book),
                    finer,
                }) as SharedField,
            )
        };
        if self.coarse || key.rung > FineLevel::L2.top_rung() {
            return FieldPick::Ready(field(None));
        }
        match self.finer.as_ref().filter(|f| holds(f)) {
            Some(finer) => FieldPick::Ready(field(Some(Arc::clone(finer)))),
            None => FieldPick::Coarse(field(None)),
        }
    }

    /// ★ THE ROUGH VIEW of this cache (B86 item 7): the same head, levels and tiles with the fine level off — what a
    /// chunk whose fine tiles have not landed is built on, so its own field, its parents' and the fields its morph reads
    /// are all the one ground under the fine ground.
    #[must_use]
    pub fn rough_view(&self) -> ArtifactCache {
        ArtifactCache {
            fine: None,
            finer: None,
            rough: true,
            ..self.clone()
        }
    }

    /// ★ THE COARSE VIEW of this cache (ruling B95): the same cache with the 16 m level off — what a chunk whose 16 m
    /// tiles have not landed is built on, so its own field, its parents' and its morph's are the one 128 m ground.
    #[must_use]
    pub fn coarse_view(&self) -> ArtifactCache {
        ArtifactCache {
            finer: None,
            coarse: true,
            ..self.clone()
        }
    }

    /// Whether this cache is a coarse view.
    #[must_use]
    pub fn is_coarse_view(&self) -> bool {
        self.coarse
    }

    /// ★ THE 16 m GROUND IS NOT HERE YET (ruling B95): whether the 16 m level serves the column `(face, rung, x, y)` of a
    /// whole cache on a body where the fine levels apply, and one of the 16 m tiles its stencils read has not landed — a
    /// span read for it now stands on the 128 m ground, provisional, and is read again until they land.
    #[must_use]
    pub fn finer_waits(&self, face: vd_seed::bend::Face, rung: u8, x: i32, y: i32) -> bool {
        let serves = !self.rough
            & !self.coarse
            & applies(self.head.sea_m)
            & (rung <= FineLevel::L2.top_rung());
        let held = self
            .finer
            .as_ref()
            .is_some_and(|b| b.holds_all(&b.tiles_of_chunk(face, rung, x, y), rung));
        serves & !held
    }

    /// Whether a chunk built now on this cache would stand on the 128 m ground under the 16 m level: a coarse view, or
    /// the 16 m level serving the chunk with one of its 16 m tiles not landed.
    #[must_use]
    pub fn is_coarse(&self, lattice: &MacroLattice, key: ChunkKey) -> bool {
        self.coarse || matches!(self.field_for(lattice, key), FieldPick::Coarse(_))
    }

    /// Whether this cache is a rough view.
    #[must_use]
    pub fn is_rough_view(&self) -> bool {
        self.rough
    }

    /// Whether a chunk built now on this cache would stand on the rough ground: a rough view, or the fine level serving
    /// the chunk with one of its fine tiles not landed. `lattice` is the body's own macro lattice.
    #[must_use]
    pub fn is_rough(&self, lattice: &MacroLattice, key: ChunkKey) -> bool {
        self.rough || matches!(self.field_for(lattice, key), FieldPick::Rough(_))
    }
    /// The tiles this cache holds, by id (2026-09-22, the dev state's listing).
    pub fn tile_ids(&self) -> impl Iterator<Item = (u8, u32, u32)> + '_ {
        self.tiles.tile_ids()
    }

    fn new(head: ArtifactHead) -> ArtifactCache {
        ArtifactCache {
            head,
            pyramid: vec![None; head.levels as usize],
            told: vec![None; head.levels as usize],
            // The head's own sea, so a held row names a pocket's floor as the mask does.
            tiles: Arc::new(TileCache::new(head.edge).with_sea(head.sea_m)),
            coast: None,
            counts: None,
            wind: None,
            wind_unread: false,
            fine: None,
            finer: None,
            rough: false,
            coarse: false,
            far: None,
            far_rows: None,
            far_solved: None,
            far_canopy: None,
            far_shares: None,
            plants: None,
            epoch: first_epoch(),
            late: 0,
        }
    }

    /// ★ WHAT A PIECE OF GROUND WAS BUILT ON: the artifact's digest and how many late records had landed ([`Self::late`]).
    #[must_use]
    pub fn stamp(&self) -> ArtifactStamp {
        (self.head.digest, self.late)
    }

    /// Whether every pyramid level AND the coast mask are here: the far view is whole, and the
    /// client says so. A level without the mask draws a shoreline the next rung does not share,
    /// which is the crawl the owner saw from 1 400 km, so the mask counts.
    #[must_use]
    pub fn whole(&self) -> bool {
        self.pyramid.iter().all(Option::is_some) && self.coast_held() && self.wind_held()
    }

    /// ★ Whether the sea's wind is here (ruling B109); a head that announces no part has none to wait for, and one whose
    /// record this client cannot read has none that will come ([`ArtifactReceiver::accept_wind`]).
    #[must_use]
    pub fn wind_held(&self) -> bool {
        self.wind.is_some() | (self.head.wind_parts == 0) | self.wind_unread
    }

    /// The sea's wind, to share by pointer; `None` while its parts assemble or where none ships.
    #[must_use]
    pub fn wind(&self) -> Option<&Arc<vd_terrain::sea_wind::SeaWind>> {
        self.wind.as_ref()
    }

    /// Whether the coast mask is here. A head that announces NO part has no mask to wait for and
    /// says yes at once — which no solved body does (every lattice has nodes), so this arm is the
    /// stated answer for a head that states nothing, never a hole the cache hides.
    #[must_use]
    pub fn coast_held(&self) -> bool {
        self.coast.is_some() || self.head.coast_parts == 0
    }

    /// The coast mask, to share by pointer; `None` while its parts assemble.
    #[must_use]
    pub fn coast(&self) -> Option<&Arc<[u8]>> {
        self.coast.as_ref()
    }

    /// ★ The coast counts folded from the mask and the fine lattice's edge they fold (the clouds' land share, ruling
    /// B157), to share by pointer; `None` while the mask assembles.
    #[must_use]
    pub fn counts(&self) -> Option<(&Arc<CoastCounts>, u32)> {
        self.counts.as_ref().map(|c| (c, self.head.edge))
    }

    /// How many levels are here.
    #[must_use]
    pub fn levels_held(&self) -> usize {
        self.pyramid.iter().filter(|l| l.is_some()).count()
    }

    /// The tiles held.
    #[must_use]
    pub fn tiles(&self) -> &Arc<TileCache> {
        &self.tiles
    }

    /// Pyramid level `k` (from 1), if whole.
    #[must_use]
    pub fn level(&self, k: u32) -> Option<&Arc<PyramidField>> {
        self.pyramid.get(k.checked_sub(1)? as usize)?.as_ref()
    }

    /// ★ THE FIELD A CHUNK READS: the pyramid level its rung stands at (whole, or waiting), or the
    /// tiles when the rung reads the rows themselves — ready only when every tile the chunk's
    /// stencil reads is here. `lattice` is the body's own macro lattice (level zero).
    ///
    /// ★ A PYRAMID LEVEL WAITS FOR THE COAST MASK THE HEAD ANNOUNCES (2026-09-25, review finding 2
    /// of plan step 2; ruling W16: a rung boundary is invisible; ruling B7 item 1). While the shore
    /// law read the side, a level with no mask let the ground's own sign decide it: every dry
    /// pocket under the sea's level — the largest 1.57 million km² — was drawn as ocean until the
    /// mask landed, and then turned into a dry basin 11.9 km deep. [`ArtifactCache::whole`] states
    /// that the far view is not whole without the mask; the build obeys it, and the coarser rung
    /// stands (ruling F9). ★ Since ruling B22 (2026-09-28) no column reads the side and the shard
    /// announces no coast part, so a level is ready the moment its heights are whole.
    ///
    /// **Example.** A pilot logs in over the home planet. The head announces no mask, so the far
    /// chunks build as soon as the pyramid lands, and the salt pan in the dry interior is drawn as
    /// the dry ground it is.
    #[must_use]
    pub fn field_for(&self, lattice: &MacroLattice, key: ChunkKey) -> FieldPick {
        let level = PyramidField::level_for(lattice, self.head.levels, key.rung);
        let pick = if level == 0 {
            let needed = tiles_of_chunk(lattice, key);
            if self.tiles.holds_all(&needed) {
                FieldPick::Ready(self.tiles.clone() as SharedField)
            } else {
                FieldPick::Waiting
            }
        } else {
            match self.masked_level(level) {
                Some(field) => FieldPick::Ready(field.clone() as SharedField),
                None => FieldPick::Waiting,
            }
        };
        self.with_fine(pick, key, lattice)
    }

    /// ★ B213's TRY: the fine field with the owner's stamps blended in, where the renderer loaded them (`VD_STAMPS`) — the
    /// one wrap every reader takes (the chunks' own field and every rung's), so the drawn ground and its readers agree.
    fn stamped(&self, lattice: &MacroLattice, fine: SharedField) -> SharedField {
        match crate::stamps::installed() {
            Some(stamps) => Arc::new(crate::stamps::StampedField {
                inner: fine,
                lattice: *lattice,
                coarse: self
                    .masked_level(1)
                    .map(|f| f.clone() as SharedField)
                    .zip(lattice.coarser(1)),
                stamps,
                salt: self.head.digest[0],
            }) as SharedField,
            None => fine,
        }
    }

    /// Pyramid level `k` where it is whole AND the coast mask is held: the level a chunk and every
    /// reader of a rung's field may read (review finding 2 of plan step 2).
    fn masked_level(&self, k: u32) -> Option<&Arc<PyramidField>> {
        self.level(k).filter(|_| self.coast_held())
    }

    /// ★ THE TILES A CHUNK STILL WAITS FOR (the coast flight's hole instrument, 2026-09-20): the
    /// tiles of its stencil the cache does not hold, at a rung that reads the rows; none at a rung
    /// that reads a level. What a refused request is NAMED with on the stamp.
    #[must_use]
    pub fn missing_tiles(&self, lattice: &MacroLattice, key: ChunkKey) -> Vec<(u8, u32, u32)> {
        if PyramidField::level_for(lattice, self.head.levels, key.rung) != 0 {
            return Vec::new();
        }
        tiles_of_chunk(lattice, key)
            .into_iter()
            .filter(|&(f, tx, ty)| !self.tiles.holds(f, tx, ty))
            .collect()
    }

    /// The field a RUNG reads along any direction (the geomorph's parent fallback): the level,
    /// whole with its coast mask or not here (the rule [`ArtifactCache::field_for`] builds with); or
    /// the tiles, which answer nothing for a node they lack.
    #[must_use]
    pub fn field_at_rung(&self, lattice: &MacroLattice, rung: u8) -> Option<SharedField> {
        let field = self.rough_at_rung(lattice, rung)?;
        // ★ THE FINE GROUND (B2) under a rung it serves, where it applies: the fine field once a tile has landed (a tile not
        // held answers nothing for its cells, as the tiles do for a node they lack), and NOTHING before — the rung's ground
        // is not here yet, so every reader stands on a coarser level as a provisional answer and reads again. MEASURED
        // before (the first window stand, 2026-10-12): a column's span read on the coarse field before the first fine tile
        // was kept as final; where the fine ground stood 1.1 km lower, 3 843 of 3 989 chunks were empty and 1 480 columns
        // were holes.
        let serves = !self.rough & applies(self.head.sea_m) & (rung <= L1_TOP_RUNG);
        // The 16 m book under the rungs it serves, where it has landed and the view is not coarse (ruling B95).
        let finer = self
            .finer
            .as_ref()
            .filter(|_| !self.coarse & (rung <= FineLevel::L2.top_rung()))
            .map(Arc::clone);
        match (serves, self.fine.as_ref()) {
            (false, _) => Some(field),
            (true, Some(book)) => Some(self.stamped(
                lattice,
                Arc::new(FineField {
                    inner: field,
                    book: Arc::clone(book),
                    finer,
                }) as SharedField,
            )),
            (true, None) => None,
        }
    }

    /// ★ THE ROUGH GROUND A RUNG READS (B86 item 7): the field under the fine ground — the level, whole with its coast
    /// mask, or the tiles — whatever fine tiles have landed. What a rough chunk is built on, and the span its column is
    /// read on until the fine tiles land.
    #[must_use]
    pub fn rough_at_rung(&self, lattice: &MacroLattice, rung: u8) -> Option<SharedField> {
        let level = PyramidField::level_for(lattice, self.head.levels, rung);
        if level == 0 {
            // ★ (ruling B398) Under the far ground the rows' heights are the solved nodes' own.
            match (self.far_solved.as_ref(), self.far_rows.as_ref()) {
                (Some(_), Some(rows)) => Some(Arc::new(FarRows {
                    inner: Arc::clone(&self.tiles),
                    rows: Arc::clone(rows),
                }) as SharedField),
                _ => Some(self.tiles.clone() as SharedField),
            }
        } else {
            self.masked_level(level).map(|f| f.clone() as SharedField)
        }
    }
}

/// The caches per realm, shared with the renderer by pointer.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ArtifactBook {
    realms: BTreeMap<RealmId, ArtifactCache>,
}

impl ArtifactBook {
    /// A realm's cache, if its head arrived.
    #[must_use]
    pub fn get(&self, realm: RealmId) -> Option<&ArtifactCache> {
        self.realms.get(&realm)
    }

    /// How many realms have a head.
    #[must_use]
    pub fn len(&self) -> usize {
        self.realms.len()
    }

    /// Whether no realm has a head.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.realms.is_empty()
    }

    /// The realms held.
    pub fn realms(&self) -> impl Iterator<Item = (RealmId, &ArtifactCache)> {
        self.realms.iter().map(|(r, c)| (*r, c))
    }
}

/// What one part did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArtifactIngest {
    /// A head for a realm that had none, or a head with a NEW digest (the cache starts over).
    Head,
    /// A head equal to the one held, of an artifact that is not whole yet: nothing changes.
    SameHead,
    /// ★ A HEAD EQUAL TO THE ONE HELD, OF AN ARTIFACT THAT IS WHOLE (F8-15a, ruling PH83; the step 1 plan's §3.118
    /// item 3 (n)): the gateway serves the realm again, because the realm left the picture and came back. So the client
    /// states `ArtifactHeld { realm, digest }` again, and the parts that it holds go no second time.
    HeldHead { realm: RealmId, digest: [u64; 2] },
    /// A pyramid part kept; the level is not whole yet.
    Part,
    /// A pyramid part that made its level whole; other levels are still owed.
    LevelWhole,
    /// A pyramid part that made the LAST level whole: the far view is whole, and the client
    /// states `ArtifactHeld { realm, digest }`.
    PyramidWhole { realm: RealmId, digest: [u64; 2] },
    /// A tile kept.
    Tile,
    /// A coast part kept; the mask is not whole yet.
    CoastPart,
    /// A coast part that made the mask whole: every level held is rebuilt with it. The pyramid is
    /// still owed, so the client states nothing yet.
    CoastWhole,
    /// ★ A sea-wind part kept; the wind is not whole yet (ruling B109).
    WindPart,
    /// A sea-wind part that made the wind whole; the rest of the artifact is still owed, so the client states nothing yet.
    WindWhole,
    /// ★ A far lakes part kept; the list is not whole yet (ruling B116 part 2).
    LakesPart,
    /// The far lake list whole and folded into the far levels: the far pieces are built again with it.
    LakesWhole,
    /// ★ A coast part that made the WHOLE ARTIFACT whole — the pyramid was already here (2026-09-22,
    /// ruling W10). The client states `ArtifactHeld { realm, digest }`, exactly as it does when the
    /// last pyramid part lands after the mask. The statement waits for BOTH, because the gateway
    /// stops serving parts the moment it is made.
    ArtifactWhole { realm: RealmId, digest: [u64; 2] },
    /// A tile parked until its realm's head arrives.
    Parked,
    /// A part or a tile for a realm whose head has not arrived: refused.
    NoHead,
    /// A part or a tile of the wrong shape (a level past the head's, a part past its count, rows
    /// that are not the tile's, a level whose words are not the lattice's): refused.
    Shape,
    /// A part or a tile already held: nothing changes.
    Duplicate,
    /// A bulk message that is not an artifact's: not this receiver's, counted.
    NotArtifact,
    /// ★ A fine tile's part kept; the tile is not whole yet (B2).
    FinePart,
    /// ★ A plants piece's part kept (B386–B391); the piece is not whole yet.
    PlantsPart,
    /// A plants piece whole and held in its realm's cache.
    PlantsPiece,
    /// A fine tile made whole and held: the chunks over it may build.
    FineTile,
    /// A whole fine tile parked until its realm's head arrives.
    FineParked,
    /// ★ A rock record's part kept; the tile is not held yet (ruling B263).
    RecordPart,
    /// A tile's rows kept until its rock record is whole (ruling B263).
    TileWaits,
}

/// The receiver's counters — every refusal by name.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ArtifactCounters {
    pub heads: u64,
    pub parts: u64,
    pub levels_whole: u64,
    pub pyramids_whole: u64,
    pub tiles: u64,
    /// Coast parts kept, and the masks made whole.
    pub coast_parts: u64,
    pub coasts_whole: u64,
    /// Sea-wind parts kept, and the winds made whole (ruling B109).
    pub wind_parts: u64,
    pub winds_whole: u64,
    /// ★ Far shares' records read with a coast, and records this build refused (ruling B247 item 3).
    pub far_shares: u64,
    pub far_refused: u64,
    /// Tiles parked before their head, and the parked tiles dropped past the bound.
    pub parked: u64,
    pub parked_dropped: u64,
    pub no_head: u64,
    pub shape: u64,
    pub duplicates: u64,
    pub not_artifact: u64,
    /// ★ Fine parts kept, fine tiles held, and fine tiles parked before their head (B2).
    pub fine_parts: u64,
    /// ★ The plants' parts and the plants' pieces whole (B386–B391).
    pub plants_parts: u64,
    pub plants_pieces: u64,
    pub fine_tiles: u64,
    pub fine_parked: u64,
    /// ★ Rock record parts kept, tiles' rows waiting for their record, and records refused past the bound (ruling B263).
    pub record_parts: u64,
    pub tiles_waiting: u64,
    pub records_dropped: u64,
}

/// The coast mask's parts, assembling: each part's bits, `None` for one not here.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct CoastParts {
    parts: Vec<Option<Vec<u8>>>,
}

/// What a part laid in its realm's slot did ([`lay_part`]).
enum Laid {
    /// It is kept; others are owed.
    Part,
    /// It is here already.
    Duplicate,
    /// Every part is here: the group's bytes, in order.
    Whole(Vec<u8>),
}

/// ★ ONE PART LAID IN ITS REALM'S SLOT, `(part, parts)` its index and its count (a count of one or more, the index under
/// it). A first transfer's parts wait for one another in any order; a LATE group's start over at its first part, because
/// what the gateway holds may change again while they come ([`ArtifactReceiver::accept_wind`]).
fn lay_part(
    slots: &mut BTreeMap<RealmId, CoastParts>,
    realm: RealmId,
    late: bool,
    (part, parts): (u32, u32),
    bytes: Vec<u8>,
) -> Laid {
    let slot = slots.entry(realm).or_default();
    if (slot.parts.len() != parts as usize) | (late & (part == 0)) {
        slot.parts = vec![None; parts as usize];
    }
    if slot.parts[part as usize].is_some() {
        return Laid::Duplicate;
    }
    slot.parts[part as usize] = Some(bytes);
    if !slot.parts.iter().all(Option::is_some) {
        return Laid::Part;
    }
    let whole = slot.parts.iter().flatten().flatten().copied().collect();
    slots.remove(&realm);
    Laid::Whole(whole)
}

/// One level's parts, assembling.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct LevelParts {
    /// Each part's heights and its water words (empty for a part that carries none).
    parts: Vec<Option<(Vec<i16>, Vec<i16>)>>,
}

/// ★ THE RECEIVER: the shared book, the parts still assembling, the counters.
#[derive(Clone, Debug, Default)]
pub struct ArtifactReceiver {
    book: Arc<ArtifactBook>,
    assembling: BTreeMap<(RealmId, u32), LevelParts>,
    /// The coast masks assembling, per realm (2026-09-22, ruling W10).
    coasts: BTreeMap<RealmId, CoastParts>,
    /// The sea winds assembling, per realm (ruling B109), in the coast's own part form.
    winds: BTreeMap<RealmId, CoastParts>,
    /// The far lake lists assembling, per realm (ruling B116 part 2), in the coast's own part form.
    lakes: BTreeMap<RealmId, CoastParts>,
    /// ★ TILES THAT ARRIVED BEFORE THEIR HEAD (the far-view ship): the tiles come from the
    /// realm's shard on their own lane and the head from the gateway's cache on another, so a
    /// tile may land first. It is PARKED, bounded per realm, and applied when the head lands —
    /// never dropped (each tile is shipped once) and never applied unchecked.
    parked: BTreeMap<RealmId, Vec<ParkedTile>>,
    /// ★ THE FINE TILES ASSEMBLING (B2): each tile's parts by realm and key, `None` for a part not here.
    fine_parts: BTreeMap<FinePartsKey, Vec<Option<Vec<u8>>>>,
    /// Whole fine tiles that arrived before their head: decoded, parked, bounded as the tiles are.
    fine_parked: BTreeMap<RealmId, Vec<ParkedFine>>,
    /// ★ THE FINE TILES HELD, NOT YET STATED (ruling B81 Q3): each tile's finest level once it is held, for the client
    /// to state to its gateway (`ClientControlMsg::FineHeld`), taken by [`ArtifactReceiver::take_fine_held`].
    fine_held: Vec<(RealmId, (u8, u32, u32, u8))>,
    /// ★ THE ROCK RECORDS ASSEMBLING (ruling B263): each tile's record parts by realm and tile, `None` for a part not here
    /// — kept whole until the tile's rows are here, and before the realm's head.
    records: BTreeMap<RecordKey, Vec<Option<Vec<u8>>>>,
    /// The tiles' rows waiting for their record (a realm whose head states `records`).
    waiting: BTreeMap<RecordKey, Vec<Row>>,
    /// ★ THE PLANTS' PIECES ASSEMBLING (B386–B391): each piece's parts, `None` for a part not here.
    plants_parts: BTreeMap<PlantsPartsKey, Vec<Option<Vec<u8>>>>,
    pub counters: ArtifactCounters,
}

/// ★ THE 8 km ROWS UNDER THE FAR GROUND (ruling B398: every rung the same view, only coarser — a coarser level's ground the
/// fold of the finer's, B227): a solved node's height is its own 128 m ground's by the coarse copies' class rule (its wet floor
/// where at least half of it is under water, else its dry ground), so rung 13 stands where rung 12's cells fold to; every other
/// word, and every node the record does not carry (the deep sea), is the row's.
struct FarRows {
    inner: Arc<TileCache>,
    rows: Arc<Vec<vd_terrain::fine::far::FarNode>>,
}

/// A solved node's class height, `None` where the row stands (the node not carried, or a word not held).
#[must_use]
pub fn far_class_z(rows: &[vd_terrain::fine::far::FarNode], node: u32) -> Option<i16> {
    let r = rows[rows.binary_search_by_key(&node, |r| r.node).ok()?];
    let dry = vd_terrain::artifact::DRY_M;
    if 2 * u32::from(r.share) >= 255 && r.floor_m != dry {
        Some(r.floor_m)
    } else if r.dry_m != dry {
        Some(r.dry_m)
    } else {
        (r.floor_m != dry).then_some(r.floor_m)
    }
}

impl ZField for FarRows {
    fn z_m(&self, node: u32) -> Option<i16> {
        far_class_z(&self.rows, node).or_else(|| self.inner.z_m(node))
    }
    fn water_facies(&self, node: u32) -> Option<(i16, u8)> {
        self.inner.water_facies(node)
    }
    fn province(&self, node: u32) -> Option<u8> {
        self.inner.province(node)
    }
    fn water_side(&self, node: u32) -> Option<vd_terrain::artifact::Side> {
        self.inner.water_side(node)
    }
}

/// ★ A 16 m TILE'S PLANTS AS SENT (B386–B391): its plane's levels as they came (each level's squares, row by row; `None` for
/// a level not here) and its standing trees and shrubs, `None` until their piece comes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TilePlants {
    pub standing: Option<Arc<StandingLists>>,
    /// ★ The plane folded whole once its level 0 is here (its means by the one rule), shared by every reader — never folded
    /// again per job (B392, MEASURED: each tree job and canopy build folding its own copies swapped the machine).
    pub whole: Option<Arc<vd_terrain::plants::field::Plane>>,
    /// ★ THE PLANE FROM ITS FINEST LEVEL HELD while level 0 is not here (the plants' design §9a step 6): a far tile's coarser
    /// levels, the very folds of the shard's finest, read by the far rungs ([`vd_terrain::plants::field::Plane::from_level`]);
    /// let go when the whole plane lands.
    pub coarse: Option<Arc<vd_terrain::plants::field::Plane>>,
    /// ★ The tile's rock field as the shard made it (B389; `vd_terrain::plants::rocks`): the clasts are read from it.
    pub rocks: Option<Arc<vd_terrain::plants::rocks::RockField>>,
    /// The plane's side in 16 m cells and the trees' level's cells to a 16 m cell (the piece's head).
    pub side: u32,
    pub ratio: u32,
}

/// A tile's standing trees and shrubs (B390: their facts computed again by the generator's one code).
pub type StandingLists = (StandingList, StandingList);

/// ★ A STANDING LIST HELD PACKED (2026-12-13, the client's memory: 42 plants tiles held 1.6 GB, a `Standing` twelve bytes): each
/// entry one word — its row, its column, its kind and its canopy flag in fields as wide as the LIST's own largest values need,
/// so every body's tiles pack whatever their cells a side (one machinery for every body, B178 Q14): a 32-bit word when the fields
/// fit (the home planet's 16 m tile: 2 048 trees' and 4 096 shrubs' cells a side, 12 + 12 + 7 + 1 bits), else a 64-bit word. The
/// order kept, so every reader sees the same plants.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StandingList {
    /// The bits of the column, the row and the kind (the canopy flag one bit, the lowest).
    widths: (u32, u32, u32),
    narrow: Vec<u32>,
    wide: Vec<u64>,
}

/// The bits that hold every value up to `max` (at least one).
fn bits_for(max: u32) -> u32 {
    (u32::BITS - max.leading_zeros()).max(1)
}

impl StandingList {
    /// The list held, its fields as wide as its largest values need.
    #[must_use]
    pub fn new(list: Vec<vd_terrain::plants::record::Standing>) -> StandingList {
        let widths = (
            bits_for(list.iter().map(|s| s.x).max().unwrap_or(0)),
            bits_for(list.iter().map(|s| s.y).max().unwrap_or(0)),
            bits_for(list.iter().map(|s| u32::from(s.k)).max().unwrap_or(0)),
        );
        let word = |s: &vd_terrain::plants::record::Standing| -> u64 {
            let (bx, _, bk) = widths;
            (u64::from(s.y) << (1 + bk + bx))
                | (u64::from(s.x) << (1 + bk))
                | (u64::from(s.k) << 1)
                | u64::from(s.canopy)
        };
        if 1 + widths.0 + widths.1 + widths.2 <= 32 {
            StandingList {
                widths,
                narrow: list.iter().map(|s| word(s) as u32).collect(),
                wide: Vec::new(),
            }
        } else {
            StandingList {
                widths,
                narrow: Vec::new(),
                wide: list.iter().map(word).collect(),
            }
        }
    }

    /// Its entries, in order.
    pub fn iter(&self) -> impl Iterator<Item = vd_terrain::plants::record::Standing> + '_ {
        let (bx, by, bk) = self.widths;
        let mask = |b: u32| (1u64 << b) - 1;
        self.narrow
            .iter()
            .map(|&w| u64::from(w))
            .chain(self.wide.iter().copied())
            .map(move |w| vd_terrain::plants::record::Standing {
                y: ((w >> (1 + bk + bx)) & mask(by)) as u32,
                x: ((w >> (1 + bk)) & mask(bx)) as u32,
                k: ((w >> 1) & mask(bk)) as u8,
                canopy: w & 1 == 1,
            })
    }

    /// Its entries' count and the bytes it holds.
    #[must_use]
    pub fn held(&self) -> (usize, usize) {
        (
            self.narrow.len() + self.wide.len(),
            4 * self.narrow.len() + 8 * self.wide.len(),
        )
    }
}

/// A realm's plants' pieces, by 16 m tile.
pub type PlantsBook = BTreeMap<TileKey, TilePlants>;

/// A plants piece's parts are kept by its realm, its tile and its kind.
type PlantsPartsKey = (RealmId, u8, u32, u32, u8);

/// A tile's rock record is kept by its realm and its `(face, tx, ty)`.
type RecordKey = (RealmId, u8, u32, u32);

/// How many parts one tile's record may hold: 32 MiB at the shard's 512 KiB cut, far past the deepest basin's 3.2 MB.
pub const MAX_RECORD_PARTS: u32 = 64;

/// A fine tile's parts are kept by its realm, its level and its key.
type FinePartsKey = (RealmId, FineLevel, TileKey);

/// A parked tile: its face, its column and row in tiles, and its rows' bytes.
type ParkedTile = (u8, u32, u32, Vec<u8>);

/// A parked fine tile: its fine level, its key, its side's shift, its first level, its decoded levels from it and its river
/// list (B341 step 2, R1; empty where its record carries none).
type ParkedFine = (
    FineLevel,
    TileKey,
    u32,
    u32,
    FinePlanes,
    Vec<vd_terrain::fine::river_list::ListLink>,
);

/// ★ A FINE RECORD'S PLANES: its levels with their water, each level's run-on fold (ruling B377) and each level's far words (ruling
/// B399; empty for a record of another form).
type FinePlanes = (
    vd_terrain::fine::tile::WaterLevels,
    vd_terrain::fine::tile::RunonFold,
    Vec<Option<Vec<vd_terrain::plants::far_words::Word>>>,
);

/// ★ A FAR WORDS' RECORD'S PLANES (ruling B399): its levels with their water and each level's words decoded over the level's land;
/// `None` where the record is not one or a block does not decode.
fn decode_words_record(record: &[u8], level: FineLevel) -> Option<(u32, u32, FinePlanes)> {
    use vd_terrain::plants::far_words::{decode_level, mask};
    let (ts, lo, levels, blocks) = vd_terrain::fine::tile::decode_water_range_words(record, level)?;
    let mut words = Vec::with_capacity(blocks.len());
    for (k, block) in (lo..).zip(&blocks) {
        words.push(match block {
            Some(b) => {
                let at = (k - lo) as usize;
                let (h, w) = (levels.heights.get(at)?, levels.wet.get(at)?);
                Some(decode_level(b, &mask(h, w), 1usize << ts.checked_sub(k)?)?)
            }
            None => None,
        });
    }
    let fold = vec![None; levels.heights.len()];
    Some((ts, lo, (levels, fold, words)))
}

/// Whether every part of a record assembling is here.
fn slot_whole(slot: Option<&Vec<Option<Vec<u8>>>>) -> bool {
    slot.is_some_and(|s| s.iter().all(Option::is_some))
}

/// How many tiles a realm may park before its head arrives: the pace ships four a tick, so this
/// is over a minute of tiles; past it the oldest is dropped and counted.
pub const PARKED_TILES_MAX: usize = 256;

impl ArtifactReceiver {
    /// The book, to share: a pointer bump.
    #[must_use]
    pub fn book(&self) -> Arc<ArtifactBook> {
        Arc::clone(&self.book)
    }

    /// Forget a realm's artifact and its assembling parts (the realm left the drawn set).
    pub fn forget(&mut self, realm: RealmId) {
        if self.book.realms.contains_key(&realm) {
            Arc::make_mut(&mut self.book).realms.remove(&realm);
        }
        self.parked.remove(&realm);
        self.fine_parked.remove(&realm);
        self.drop_half_done(realm);
    }

    /// ★ WHAT IS HALF DONE OF A REALM'S GROUND GOES WITH IT (F8-15d): the parts that wait for others, the rows that wait for
    /// their rock record, and what was not said yet of a tile (F8-15a): it is not true any more.
    ///
    /// **Example.** A moon's ground was solved again. A tile of the older one landed just before the new head, and the client
    /// did not say so yet. Said behind the new head, that word would name a tile of the new ground, and it would never come.
    fn drop_half_done(&mut self, realm: RealmId) {
        self.assembling.retain(|(r, _), _| *r != realm);
        self.coasts.remove(&realm);
        self.winds.remove(&realm);
        self.lakes.remove(&realm);
        self.fine_parts.retain(|(r, ..), _| *r != realm);
        self.records.retain(|(r, ..), _| *r != realm);
        self.waiting.retain(|(r, ..), _| *r != realm);
        self.plants_parts.retain(|(r, ..), _| *r != realm);
        self.fine_held.retain(|(r, _)| *r != realm);
    }

    /// ★ ONE PART IN. The book is written copy-on-write, so the renderer's pointer stays whole.
    pub fn accept(&mut self, msg: BulkMsg) -> ArtifactIngest {
        let result = match msg {
            BulkMsg::ArtifactHead {
                realm,
                world_tag,
                version,
                edge,
                digest,
                tiles_per_edge,
                levels,
                sea_m,
                coast_parts,
                low_m,
                high_m,
                wind_parts,
                records,
            } => self.accept_head(
                realm,
                ArtifactHead {
                    world_tag,
                    version,
                    edge,
                    digest,
                    tiles_per_edge,
                    levels,
                    sea_m,
                    coast_parts,
                    low_m,
                    high_m,
                    wind_parts,
                    records,
                },
            ),
            BulkMsg::ArtifactPyramid {
                realm,
                level,
                part,
                parts,
                z_m,
                water_m,
            } => self.accept_part(realm, level, part, parts, z_m, water_m),
            BulkMsg::ArtifactTile {
                realm,
                face,
                tx,
                ty,
                rows,
            } => self.accept_tile(realm, face, tx, ty, &rows),
            BulkMsg::ArtifactRecordPart {
                realm,
                face,
                tx,
                ty,
                part,
                parts,
                bytes,
            } => self.accept_record_part((realm, face, tx, ty), (part, parts), bytes),
            BulkMsg::ArtifactCoast {
                realm,
                part,
                parts,
                bits,
            } => self.accept_coast(realm, part, parts, bits),
            BulkMsg::ArtifactWind {
                realm,
                part,
                parts,
                bytes,
            } => self.accept_wind(realm, part, parts, bytes),
            BulkMsg::ArtifactLakes {
                realm,
                part,
                parts,
                bytes,
            } => self.accept_lakes(realm, part, parts, bytes),
            BulkMsg::FineTilePart {
                realm,
                level,
                face,
                tx,
                ty,
                part,
                parts,
                bytes,
            } => self.accept_fine(realm, level, (face, tx, ty), (part, parts), bytes),
            BulkMsg::PlantsPart {
                realm,
                face,
                tx,
                ty,
                piece,
                part,
                parts,
                bytes,
            } => self.accept_plants((realm, face, tx, ty, piece), (part, parts), bytes),
            _ => ArtifactIngest::NotArtifact,
        };
        self.count(result);
        result
    }

    fn count(&mut self, result: ArtifactIngest) {
        let c = &mut self.counters;
        match result {
            ArtifactIngest::Head => c.heads += 1,
            ArtifactIngest::SameHead
            | ArtifactIngest::HeldHead { .. }
            | ArtifactIngest::Duplicate => c.duplicates += 1,
            ArtifactIngest::Part => c.parts += 1,
            ArtifactIngest::LevelWhole => {
                c.parts += 1;
                c.levels_whole += 1;
            }
            ArtifactIngest::PyramidWhole { .. } => {
                c.parts += 1;
                c.levels_whole += 1;
                c.pyramids_whole += 1;
            }
            ArtifactIngest::Tile => c.tiles += 1,
            ArtifactIngest::CoastPart => c.coast_parts += 1,
            ArtifactIngest::CoastWhole | ArtifactIngest::ArtifactWhole { .. } => {
                c.coast_parts += 1;
                c.coasts_whole += 1;
            }
            ArtifactIngest::WindPart => c.wind_parts += 1,
            ArtifactIngest::LakesPart | ArtifactIngest::LakesWhole => c.parts += 1,
            ArtifactIngest::WindWhole => {
                c.wind_parts += 1;
                c.winds_whole += 1;
            }
            ArtifactIngest::Parked => c.parked += 1,
            ArtifactIngest::NoHead => c.no_head += 1,
            ArtifactIngest::Shape => c.shape += 1,
            ArtifactIngest::NotArtifact => c.not_artifact += 1,
            ArtifactIngest::FinePart => c.fine_parts += 1,
            ArtifactIngest::PlantsPart => c.plants_parts += 1,
            ArtifactIngest::PlantsPiece => {
                c.plants_parts += 1;
                c.plants_pieces += 1;
            }
            ArtifactIngest::FineTile => {
                c.fine_parts += 1;
                c.fine_tiles += 1;
            }
            ArtifactIngest::FineParked => {
                c.fine_parts += 1;
                c.fine_parked += 1;
            }
            ArtifactIngest::RecordPart => c.record_parts += 1,
            ArtifactIngest::TileWaits => c.tiles_waiting += 1,
        }
    }

    fn accept_head(&mut self, realm: RealmId, head: ArtifactHead) -> ArtifactIngest {
        let is_held = |cache: &&ArtifactCache| cache.head.is_of_one_ground(&head);
        if let Some(cache) = self.book.realms.get(&realm).filter(is_held) {
            // ★ WHAT IS HELD IS SAID AGAIN (F8-15a): whoever serves a head again forgot what this client said of the
            // realm, its 128 m tiles too.
            let fine = cache.fine().map(Arc::as_ref);
            let tiles = fine.into_iter().flat_map(|book| {
                let held = move |key| Some((realm, stated_tile(key, book.held_from(key)?)));
                book.keys().filter_map(held)
            });
            self.fine_held.extend(tiles);
            // ★ THE GROUND STAYS UNDER ITS NEWER HEAD (F8-15d): what is held is kept, and what the head announces and is not
            // here yet comes in its counts. **Example.** A pilot logged in before the home planet's climate was computed, and
            // the record came behind the ground. The pilot's cable is cut for a second, and the head of the new session
            // announces the record. Before, the client dropped the whole planet and built it again.
            if cache.head != head {
                self.coasts.remove(&realm);
                self.winds.remove(&realm);
                let book = Arc::make_mut(&mut self.book);
                let held = book.realms.entry(realm);
                held.and_modify(|cache| cache.head = head);
            }
            let held = self.book.realms.get(&realm);
            return if held.is_some_and(ArtifactCache::whole) {
                ArtifactIngest::HeldHead {
                    realm,
                    digest: head.digest,
                }
            } else {
                ArtifactIngest::SameHead
            };
        }
        if head.edge == 0 || head.levels as usize > MAX_LEVELS {
            return ArtifactIngest::Shape;
        }
        // A NEW world for a realm that held one: everything that is half done was the old world's. Before any head it
        // stays — a tile and its parts may land before the head (the tiles' own lane).
        if self.book.realms.contains_key(&realm) {
            self.drop_half_done(realm);
        }
        Arc::make_mut(&mut self.book)
            .realms
            .insert(realm, ArtifactCache::new(head));
        // The tiles that waited for this head land now, through the same checks.
        for (face, tx, ty, rows) in self.parked.remove(&realm).unwrap_or_default() {
            let landed = self.accept_tile(realm, face, tx, ty, &rows);
            self.count(landed);
        }
        for (level, key, ts, lo, levels, rivers) in
            self.fine_parked.remove(&realm).unwrap_or_default()
        {
            if self.hold_fine(realm, level, key, ts, lo, levels, rivers) {
                self.counters.fine_tiles += 1;
            } else {
                self.counters.shape += 1;
            }
        }
        ArtifactIngest::Head
    }

    fn accept_part(
        &mut self,
        realm: RealmId,
        level: u32,
        part: u32,
        parts: u32,
        z_m: Vec<i16>,
        water_m: Vec<i16>,
    ) -> ArtifactIngest {
        let Some(cache) = self.book.realms.get(&realm) else {
            return ArtifactIngest::NoHead;
        };
        let head = cache.head;
        if level == 0 || level > head.levels || parts == 0 || part >= parts {
            return ArtifactIngest::Shape;
        }
        // ★ The water words ride beside the heights, one each, or none at all for the whole part.
        if !water_m.is_empty() && water_m.len() != z_m.len() {
            return ArtifactIngest::Shape;
        }
        if cache.level(level).is_some() {
            return ArtifactIngest::Duplicate;
        }
        let slot = self.assembling.entry((realm, level)).or_default();
        if slot.parts.is_empty() {
            slot.parts = vec![None; parts as usize];
        }
        if slot.parts.len() != parts as usize {
            return ArtifactIngest::Shape;
        }
        if slot.parts[part as usize].is_some() {
            return ArtifactIngest::Duplicate;
        }
        slot.parts[part as usize] = Some((z_m, water_m));
        if !slot.parts.iter().all(Option::is_some) {
            return ArtifactIngest::Part;
        }
        // The level is whole: its words must be the coarser lattice's, and its water words all
        // there or all absent.
        let words: Vec<i16> = slot
            .parts
            .iter()
            .flatten()
            .flat_map(|(z, _)| z.iter().copied())
            .collect();
        let water: Vec<i16> = slot
            .parts
            .iter()
            .flatten()
            .flat_map(|(_, w)| w.iter().copied())
            .collect();
        self.assembling.remove(&(realm, level));
        let coarse_edge = head.edge >> level;
        if (coarse_edge << level) != head.edge || words.len() != 6 * (coarse_edge as usize).pow(2) {
            return ArtifactIngest::Shape;
        }
        if !water.is_empty() && water.len() != words.len() {
            return ArtifactIngest::Shape;
        }
        let book = Arc::make_mut(&mut self.book);
        let cache = book
            .realms
            .get_mut(&realm)
            .expect("the head was read above");
        // ★ A LEVEL ASSEMBLED AFTER THE MASK TAKES IT AT ASSEMBLY (2026-09-22, ruling W10); a
        // level assembled BEFORE it is rebuilt when the mask lands ([`ArtifactReceiver::accept_coast`]).
        let coast = cache.coast.clone();
        let counts = cache.counts.clone();
        cache.pyramid[level as usize - 1] = Some(Arc::new(PyramidField {
            level,
            z_m: words,
            water_m: water,
            coast,
            counts,
        }));
        cache.epoch += 1;
        if cache.whole() {
            ArtifactIngest::PyramidWhole {
                realm,
                digest: head.digest,
            }
        } else {
            ArtifactIngest::LevelWhole
        }
    }

    /// ★ ONE COAST PART IN (2026-09-22, ruling W10). The parts assemble into ONE mask of one bit
    /// per fine node; when it lands, every pyramid level already assembled is REBUILT with it (a
    /// level is behind an `Arc`, so the rebuild is one small clone of the level's own words and a
    /// pointer to the shared mask) and the cache's epoch bumps, so the builders see a changed
    /// cache. A part for a realm with no head is refused; a part of a count the head did not
    /// announce, or a whole mask that is not the lattice's size, is refused by shape.
    ///
    /// ★ A LATE STREAM (2026-12-22): the realm's far shares may be folded after this client took the artifact, and the
    /// gateway then sends the whole stream again — once the coast is held, or under a head that announced none, its parts
    /// come in any count; whole, it replaces what is held, and one that says the same is a duplicate.
    ///
    /// ★ A COAST THAT BRINGS NO FAR SHARES TAKES NONE AWAY (F8-15d): a planet's computer that computes its climate again states
    /// the shoreline alone meanwhile, some eight minutes. The same shoreline is the same ground, so the far country's shares
    /// that are held stay until newer ones come. Before, the far country lost its colours for those minutes.
    ///
    /// **Example.** A pilot in orbit holds the home planet's six levels and its mask arrives last.
    /// Every level takes the mask at once, the epoch bumps, and the chunks rebuilt after it draw
    /// the same shoreline the tiles under her boots will draw.
    fn accept_coast(
        &mut self,
        realm: RealmId,
        part: u32,
        parts: u32,
        bits: Vec<u8>,
    ) -> ArtifactIngest {
        let Some(cache) = self.book.realms.get(&realm) else {
            return ArtifactIngest::NoHead;
        };
        let head = cache.head;
        let late = cache.coast.is_some() | (head.coast_parts == 0);
        if (part >= parts) | (!late & (parts != head.coast_parts)) {
            return ArtifactIngest::Shape;
        }
        let mask = match lay_part(&mut self.coasts, realm, late, (part, parts), bits) {
            Laid::Part => return ArtifactIngest::CoastPart,
            Laid::Duplicate => return ArtifactIngest::Duplicate,
            Laid::Whole(mask) => mask,
        };
        // ★ THE WHOLE MASK is a SIDE WORD per node of the body's own lattice, rounded up to bytes —
        // the generator's own `coast_bytes`, never a count this crate spells for itself. MEASURED
        // before it (2026-09-23, ruling W16 fault B): this line read `nodes.div_ceil(8)`, the mask
        // widened to two bits a node, and the client REFUSED every realm's mask — four refusals,
        // no coast held, and every far chunk drew the recipe's own relief instead of the solve's.
        let nodes = 6 * (head.edge as usize).pow(2);
        // ★ THE FAR SHARES AFTER THE MASK (ruling B247 item 3): the stream is the mask, then the far record on parts of its
        // own; a record this build does not read (another version, another digest) is left aside — the far texels then
        // read their nodes, as before it shipped — and never refuses the mask.
        let mask_len = vd_terrain::artifact::coast_bytes(nodes);
        if mask.len() < mask_len {
            return ArtifactIngest::Shape;
        }
        let far = (mask.len() > mask_len)
            .then(|| vd_terrain::far_shares::FarShares::from_bytes(&mask[mask_len..]))
            .flatten()
            .filter(|f| (f.digest == head.digest) & (f.edge == head.edge))
            .map(Arc::new);
        let far_refused = far.is_none() & (mask.len() > mask_len);
        let mut mask = mask;
        mask.truncate(mask_len);
        self.counters.far_refused += u64::from(far_refused);
        let same_mask = cache.coast.as_deref() == Some(&mask[..]);
        let comes = u64::from(far.is_some());
        let far = far.or_else(|| cache.far_shares.clone().filter(|_| same_mask));
        if same_mask & (cache.far_shares == far) {
            return ArtifactIngest::Duplicate;
        }
        self.counters.far_shares += comes;
        let book = Arc::make_mut(&mut self.book);
        let cache = book
            .realms
            .get_mut(&realm)
            .expect("the head was read above");
        cache.far_shares = far;
        cache.late += u32::from(late);
        if !same_mask {
            // ★ THE COUNTS ARE FOLDED HERE, ONCE (2026-09-22, ruling W15): the client folds the wet
            // fractions from the very mask the server folded its own from, so a cell at rung 18 reads
            // one side on both hosts and no count crosses the wire.
            let mask: Arc<[u8]> = mask.into();
            let counts = Arc::new(CoastCounts::of(&mask, head.edge));
            cache.coast = Some(Arc::clone(&mask));
            cache.counts = Some(Arc::clone(&counts));
            for level in cache.pyramid.iter_mut().chain(&mut cache.told).flatten() {
                let mut rebuilt = PyramidField::clone(level);
                rebuilt.coast = Some(Arc::clone(&mask));
                rebuilt.counts = Some(Arc::clone(&counts));
                *level = Arc::new(rebuilt);
            }
        }
        cache.epoch += 1;
        if cache.whole() {
            ArtifactIngest::ArtifactWhole {
                realm,
                digest: head.digest,
            }
        } else {
            ArtifactIngest::CoastWhole
        }
    }

    /// ★ ONE SEA-WIND PART IN (ruling B109): the parts assemble in the coast's own way into the generator's record
    /// (`vd_terrain::sea_wind::SeaWind::from_bytes`); a part for a realm with no head, of a count the head did not
    /// announce, or a whole record the generator does not read is refused. When the wind lands the cache's epoch bumps,
    /// so the sea's pieces built before it are built again with it.
    ///
    /// ★ A LATE RECORD (2026-12-22) replaces what is held, by the coast's own rule ([`ArtifactReceiver::accept_coast`]): a
    /// planet first drawn while its climate is still computed gets its clouds, its wind and its seasons the moment the
    /// record lands, with no new login.
    ///
    /// ★ A WHOLE RECORD THAT THIS CLIENT CANNOT READ COUNTS AS NONE (F8-15d): it is counted as refused, and the ground is whole
    /// without it. It is so where the client was built before the record's form changed. Before, such a client never said
    /// that it holds the ground, so it got no far lakes and no later word of the planet for as long as it played.
    ///
    /// **Example.** The home planet's three parts land after its coast mask; the glint off the coast stand reads 1.9 m/s.
    fn accept_wind(
        &mut self,
        realm: RealmId,
        part: u32,
        parts: u32,
        bytes: Vec<u8>,
    ) -> ArtifactIngest {
        let Some(cache) = self.book.realms.get(&realm) else {
            return ArtifactIngest::NoHead;
        };
        let head = cache.head;
        let late = cache.wind_held();
        if (part >= parts) | (!late & (parts != head.wind_parts)) {
            return ArtifactIngest::Shape;
        }
        let record = match lay_part(&mut self.winds, realm, late, (part, parts), bytes) {
            Laid::Part => return ArtifactIngest::WindPart,
            Laid::Duplicate => return ArtifactIngest::Duplicate,
            Laid::Whole(record) => record,
        };
        let wind = vd_terrain::sea_wind::SeaWind::from_bytes(&record).map(Arc::new);
        let is_unread = wind.is_none();
        if late & is_unread {
            return ArtifactIngest::Shape;
        }
        if wind.is_some() & (cache.wind == wind) {
            return ArtifactIngest::Duplicate;
        }
        self.counters.shape += u64::from(is_unread);
        let book = Arc::make_mut(&mut self.book);
        let cache = book
            .realms
            .get_mut(&realm)
            .expect("the head was read above");
        cache.wind = wind;
        cache.wind_unread = is_unread;
        cache.late += u32::from(late);
        cache.epoch += 1;
        if cache.whole() {
            ArtifactIngest::ArtifactWhole {
                realm,
                digest: head.digest,
            }
        } else {
            ArtifactIngest::WindWhole
        }
    }

    /// ★ ONE FAR LAKES PART IN (ruling B116 part 2): the parts assemble in the coast's own way into the generator's list
    /// (`vd_terrain::fine::far::decode_far_nodes`); when it is whole, each held pyramid level takes the list's fold
    /// (`vd_terrain::fine::far::fold_level`) — the folded blocks' heights and water words replaced by their majority class
    /// — and the cache's epoch bumps, so the far pieces built before it are built again with it. A part for a realm with no
    /// head or a whole record the generator does not read is refused.
    ///
    /// ★ A NEWER RECORD TAKES THE PLACE OF THE LAST ONE (F8-15d, ruling PH83): it starts at its first part, also in the middle of
    /// another one, and it is folded into the levels as they came. The same record again changes nothing.
    ///
    /// **Example.** The home planet's ten parts land a while after the artifact: the basin lake's 16 km blocks now stand at
    /// its floor where most of their ground is under water, at the lake's 128 m level −2 721 m. Some minutes later the planet's
    /// computer finds the lake's lower spill, and ten parts come again: the same blocks stand at the lower level.
    fn accept_lakes(
        &mut self,
        realm: RealmId,
        part: u32,
        parts: u32,
        bytes: Vec<u8>,
    ) -> ArtifactIngest {
        let Some(cache) = self.book.realms.get(&realm) else {
            return ArtifactIngest::NoHead;
        };
        if part >= parts {
            return ArtifactIngest::Shape;
        }
        if part == 0 {
            self.lakes.remove(&realm);
        } else if cache.far.is_some() & !self.lakes.contains_key(&realm) {
            // (The rest of a record whose first part never came.)
            return ArtifactIngest::Duplicate;
        }
        let record = match lay_part(&mut self.lakes, realm, false, (part, parts), bytes) {
            Laid::Part => return ArtifactIngest::LakesPart,
            Laid::Duplicate => return ArtifactIngest::Duplicate,
            Laid::Whole(record) => record,
        };
        // ★ Either record (ruling B398): the far lakes' list, or the far ground — every solved node and the solved tiles.
        let edge = cache.head.edge;
        let Some((rows, solved, canopy)) = vd_terrain::fine::far::decode_far_all(&record, edge)
        else {
            return ArtifactIngest::Shape;
        };
        let (solved, canopy) = (solved.map(Arc::new), canopy.map(Arc::new));
        let is_held = cache.far_rows.as_deref() == Some(&rows);
        if is_held & (cache.far_solved == solved) & (cache.far_canopy == canopy) {
            return ArtifactIngest::Duplicate;
        }
        let book = Arc::make_mut(&mut self.book);
        let cache = book
            .realms
            .get_mut(&realm)
            .expect("the head was read above");
        let ground = solved.is_some();
        let sea_m = cache.head.sea_m;
        let mut blocks = Vec::with_capacity(cache.pyramid.len());
        for (index, (slot, told)) in cache.pyramid.iter_mut().zip(&mut cache.told).enumerate() {
            let k = index as u32 + 1;
            *told = told.take().or_else(|| slot.clone());
            let Some(level) = told.as_ref() else {
                blocks.push(std::collections::BTreeSet::new());
                continue;
            };
            let folded = vd_terrain::fine::far::fold_level_of(
                &rows,
                ground,
                edge,
                k,
                |b| level.z_m.get(b as usize).copied(),
                // The level's own water word, else (a level with none: its columns read the body's sea) the sea under it.
                |b| {
                    level.water_m.get(b as usize).copied().or_else(|| {
                        level
                            .z_m
                            .get(b as usize)
                            .filter(|&&z| z < sea_m)
                            .map(|_| sea_m)
                    })
                },
            );
            let mut field = (**level).clone();
            if field.water_m.is_empty() {
                field.water_m = vec![vd_terrain::artifact::DRY_M; field.z_m.len()];
            }
            for (&b, fb) in &folded {
                if let (Some(z), Some(w)) = (
                    field.z_m.get_mut(b as usize),
                    field.water_m.get_mut(b as usize),
                ) {
                    *z = fb.z_m;
                    *w = fb.level_m;
                }
            }
            blocks.push(folded.into_keys().collect());
            *slot = Some(Arc::new(field));
        }
        cache.far = Some(Arc::new(blocks));
        cache.far_rows = Some(Arc::new(rows));
        // ★ The solved tiles to the 128 m book, now and for a book made later (ruling B398).
        cache.far_solved = solved;
        cache.far_canopy = canopy;
        if let Some(book) = cache.fine.as_mut() {
            Arc::make_mut(book).set_solved(cache.far_solved.clone());
        }
        cache.epoch += 1;
        ArtifactIngest::LakesWhole
    }

    /// ★ A PLANTS PIECE'S PART (B386–B391): joined by its realm, tile and kind; a piece whole is decoded (a plane level, or the
    /// standing plants) and held in the realm's cache. A part for a realm with no head, out of its count, or a piece that does
    /// not read is refused.
    fn accept_plants(
        &mut self,
        key: PlantsPartsKey,
        (part, parts): (u32, u32),
        bytes: Vec<u8>,
    ) -> ArtifactIngest {
        let (realm, face, tx, ty, _) = key;
        if !self.book.realms.contains_key(&realm) {
            return ArtifactIngest::NoHead;
        }
        if parts == 0 || part >= parts || parts > MAX_PLANTS_PARTS {
            return ArtifactIngest::Shape;
        }
        let slot = self.plants_parts.entry(key).or_default();
        if slot.len() != parts as usize || part == 0 {
            *slot = vec![None; parts as usize];
        }
        slot[part as usize] = Some(bytes);
        if !slot.iter().all(Option::is_some) {
            return ArtifactIngest::PlantsPart;
        }
        let whole: Vec<u8> = self
            .plants_parts
            .remove(&key)
            .unwrap_or_default()
            .into_iter()
            .flatten()
            .flatten()
            .collect();
        let Some(face) = vd_seed::bend::Face::from_index(face) else {
            return ArtifactIngest::Shape;
        };
        let Some((kind, side, ratio)) = vd_terrain::plants::record::piece_of(&whole) else {
            return ArtifactIngest::Shape;
        };
        let decoded = match kind {
            vd_terrain::plants::record::Piece::Plane(k) => {
                vd_terrain::plants::record::plane_level(&whole)
                    .map(|(_, q)| (Some((k, q)), None, None))
            }
            vd_terrain::plants::record::Piece::Plants => {
                vd_terrain::plants::record::plants(&whole).map(|lists| (None, Some(lists), None))
            }
            vd_terrain::plants::record::Piece::Rocks => {
                vd_terrain::plants::record::rocks(&whole).map(|field| (None, None, Some(field)))
            }
        };
        let Some((plane, standing, rocks)) = decoded else {
            return ArtifactIngest::Shape;
        };
        let tile = TileKey {
            face,
            tx: tx as i32,
            ty: ty as i32,
        };
        let Some(cache) = Arc::make_mut(&mut self.book).realms.get_mut(&realm) else {
            return ArtifactIngest::NoHead;
        };
        let book = Arc::make_mut(cache.plants.get_or_insert_with(Default::default));
        let held = book.entry(tile).or_default();
        held.side = side;
        held.ratio = ratio;
        if let Some((k, squares)) = plane {
            let k = usize::from(k);
            let plane = || {
                Some(Arc::new(vd_terrain::plants::field::Plane::from_level(
                    side as usize,
                    k,
                    squares,
                )))
            };
            if k == 0 {
                held.whole = plane();
                held.coarse = None;
            } else if held.whole.is_none() && held.coarse.as_ref().is_none_or(|c| k < c.finest()) {
                // (A finer level than the one held: its folds are the coarser ones, so it replaces them.)
                held.coarse = plane();
            }
        }
        if let Some((trees, shrubs)) = standing {
            held.standing = Some(Arc::new((
                StandingList::new(trees),
                StandingList::new(shrubs),
            )));
        }
        if let Some(field) = rocks {
            held.rocks = Some(Arc::new(field));
        }
        cache.epoch += 1;
        ArtifactIngest::PlantsPiece
    }

    fn accept_tile(
        &mut self,
        realm: RealmId,
        face: u8,
        tx: u32,
        ty: u32,
        rows: &[u8],
    ) -> ArtifactIngest {
        let Some(cache) = self.book.realms.get(&realm) else {
            let parked = self.parked.entry(realm).or_default();
            if parked.len() >= PARKED_TILES_MAX {
                parked.remove(0);
                self.counters.parked_dropped += 1;
            }
            parked.push((face, tx, ty, rows.to_vec()));
            return ArtifactIngest::Parked;
        };
        let head = cache.head;
        if face >= 6 || tx >= head.tiles_per_edge || ty >= head.tiles_per_edge {
            return ArtifactIngest::Shape;
        }
        // ★ The tile's rows and, after them, its rock record's block where its world holds one (S2).
        let want = (tile_width(head.edge, tx) * tile_width(head.edge, ty)) as usize;
        let Some((rows, structure)) = Tile::split_bytes(rows, want) else {
            return ArtifactIngest::Shape;
        };
        if structure
            .first()
            .is_some_and(|&form| form != vd_terrain::structure::STRUCTURE_FORM)
        {
            return ArtifactIngest::Shape;
        }
        if cache.tiles.holds(face, tx, ty) {
            return ArtifactIngest::Duplicate;
        }
        // ★ A WORLD WITH THE ROCK RECORD (ruling B263): rows without their record inline wait for its parts.
        let key = (realm, face, tx, ty);
        let structure = match (head.records && structure.is_empty(), self.whole_record(key)) {
            (false, _) => structure,
            (true, Some(record)) => record,
            (true, None) => {
                self.waiting.insert(key, rows);
                return ArtifactIngest::TileWaits;
            }
        };
        self.hold_tile(key, rows, structure)
    }

    /// ★ A TILE HELD with its rows and its record (empty for a world without one): the cache's epoch moves.
    fn hold_tile(&mut self, key: RecordKey, rows: Vec<Row>, structure: Vec<u8>) -> ArtifactIngest {
        let (realm, face, tx, ty) = key;
        self.records.remove(&key);
        self.waiting.remove(&key);
        let book = Arc::make_mut(&mut self.book);
        let Some(cache) = book.realms.get_mut(&realm) else {
            return ArtifactIngest::NoHead;
        };
        Arc::make_mut(&mut cache.tiles).apply(Tile {
            face,
            tx,
            ty,
            rows,
            structure,
        });
        cache.epoch += 1;
        ArtifactIngest::Tile
    }

    /// A tile's record joined once every part is here and it is the record's own form; `None` otherwise.
    fn whole_record(&self, key: RecordKey) -> Option<Vec<u8>> {
        let parts = self.records.get(&key)?;
        let record: Vec<u8> = parts
            .iter()
            .map(Option::as_deref)
            .collect::<Option<Vec<&[u8]>>>()?
            .concat();
        (record.first() == Some(&vd_terrain::structure::STRUCTURE_FORM)).then_some(record)
    }

    /// ★ ONE ROCK RECORD PART IN (ruling B263): kept by its tile until every part is here; the record whole and the tile's
    /// rows waiting, the tile is held. A part past its count, a count past [`MAX_RECORD_PARTS`] or another cut of the same
    /// tile is refused by shape; a part of a tile already held is a duplicate; a new tile's record past the bound of
    /// [`PARKED_TILES_MAX`] assembling for its realm is dropped and counted.
    fn accept_record_part(
        &mut self,
        key: RecordKey,
        (part, parts): (u32, u32),
        bytes: Vec<u8>,
    ) -> ArtifactIngest {
        let (realm, face, tx, ty) = key;
        if (parts == 0) | (part >= parts) | (parts > MAX_RECORD_PARTS) | (face >= 6) {
            return ArtifactIngest::Shape;
        }
        if self
            .book
            .realms
            .get(&realm)
            .is_some_and(|c| c.tiles.holds(face, tx, ty))
        {
            return ArtifactIngest::Duplicate;
        }
        if !self.records.contains_key(&key)
            && self.records.keys().filter(|(r, ..)| *r == realm).count() >= PARKED_TILES_MAX
        {
            self.counters.records_dropped += 1;
            return ArtifactIngest::Parked;
        }
        let slot = self
            .records
            .entry(key)
            .or_insert_with(|| vec![None; parts as usize]);
        if slot.len() != parts as usize {
            return ArtifactIngest::Shape;
        }
        if slot[part as usize].is_some() {
            return ArtifactIngest::Duplicate;
        }
        slot[part as usize] = Some(bytes);
        match (self.whole_record(key), self.waiting.contains_key(&key)) {
            (Some(record), true) => {
                let rows = self.waiting.remove(&key).unwrap_or_default();
                self.hold_tile(key, rows, record)
            }
            (None, _) if slot_whole(self.records.get(&key)) => {
                // Every part here and not the record's form: a block that is not one.
                self.records.remove(&key);
                ArtifactIngest::Shape
            }
            _ => ArtifactIngest::RecordPart,
        }
    }

    /// ★ ONE FINE PART IN (B2; ruling B95): kept until the record's parts are all here, then the record decoded and its
    /// levels held in its fine level's book (ruling B86 item 3: a far tile's coarse levels first, its finer ones joining
    /// them later) — or parked until its realm's head. A fine level no book holds, a part past its count or a record that
    /// does not decode is refused by shape.
    fn accept_fine(
        &mut self,
        realm: RealmId,
        level: u8,
        (face, tx, ty): (u8, u32, u32),
        (part, parts): (u32, u32),
        bytes: Vec<u8>,
    ) -> ArtifactIngest {
        let (Some(face), Some(level)) = (
            vd_seed::bend::Face::from_index(face),
            FineLevel::from_id(level),
        ) else {
            return ArtifactIngest::Shape;
        };
        if (part >= parts)
            | (parts > MAX_FINE_PARTS)
            | (tx > i32::MAX as u32)
            | (ty > i32::MAX as u32)
        {
            return ArtifactIngest::Shape;
        }
        let key = TileKey {
            face,
            tx: tx as i32,
            ty: ty as i32,
        };
        let slots = self
            .fine_parts
            .entry((realm, level, key))
            .or_insert_with(|| vec![None; parts as usize]);
        if slots.len() != parts as usize {
            // A tile shipped again under another cut starts over.
            *slots = vec![None; parts as usize];
        }
        if slots[part as usize].is_some() {
            return ArtifactIngest::Duplicate;
        }
        slots[part as usize] = Some(bytes);
        if slots.iter().any(Option::is_none) {
            return ArtifactIngest::FinePart;
        }
        let record: Vec<u8> = self
            .fine_parts
            .remove(&(realm, level, key))
            .unwrap_or_default()
            .into_iter()
            .flatten()
            .flatten()
            .collect();
        // ★ A RECORD THE BOOK ALREADY HOLDS IS NOT DECODED (the speed work, 2026-10-22: a tile the player's disk cache
        // read first and the wire brings again, a tile sent again after a shed send): its first level at or under the
        // tile's finest held level adds nothing, and its decode cost ~10 ms a MiB of the network thread.
        let book = self.book.realms.get(&realm).and_then(|c| match level {
            FineLevel::L1 => c.fine(),
            FineLevel::L2 => c.finer(),
        });
        let held = book.and_then(|b| b.held_from(key));
        // ★ (Ruling B377: a record bringing the run-on fold of a level the book holds without it is no duplicate — the fold joins
        // the level held; ruling B399: so is one bringing far words the book's level lacks.)
        let words_form = record.first() == Some(&vd_terrain::fine::tile::WORDS_RANGE_FORM);
        if let [
            vd_terrain::fine::tile::WATER_RANGE_FORM
            | vd_terrain::fine::tile::RIVER_RANGE_FORM
            | vd_terrain::fine::tile::RUNON_RANGE_FORM
            | vd_terrain::fine::tile::WORDS_RANGE_FORM,
            lo,
            count,
            ..,
        ] = record[..]
            && held.is_some_and(|h| h <= u32::from(lo))
            && !(vd_terrain::fine::tile::carries_runon_fold(&record)
                && book.is_some_and(|b| {
                    !b.holds_runon(
                        key,
                        u32::from(lo).max(vd_terrain::fine::tile::RUNON_FOLD_LO),
                    )
                }))
            && !(words_form
                && u32::from(lo) + u32::from(count) > vd_terrain::plants::far_words::WORDS_LO
                && book.is_some_and(|b| {
                    !b.holds_words(
                        key,
                        u32::from(lo).max(vd_terrain::plants::far_words::WORDS_LO),
                    )
                }))
        {
            return ArtifactIngest::Duplicate;
        }
        let decoded = if words_form {
            decode_words_record(&record, level)
        } else {
            vd_terrain::fine::tile::decode_water_range_runon(&record, level)
                .map(|(ts, lo, levels, fold)| (ts, lo, (levels, fold, Vec::new())))
        };
        let Some((ts, lo, planes)) = decoded else {
            return ArtifactIngest::Shape;
        };
        // ★ R1 (B341 step 2): the tile's river list, carried by a range from level 0.
        let Some(rivers) = vd_terrain::fine::tile::decode_river_list(&record) else {
            return ArtifactIngest::Shape;
        };
        if !self.book.realms.contains_key(&realm) {
            let parked = self.fine_parked.entry(realm).or_default();
            if parked.len() >= PARKED_TILES_MAX {
                parked.remove(0);
                self.counters.parked_dropped += 1;
            }
            parked.push((level, key, ts, lo, planes, rivers));
            return ArtifactIngest::FineParked;
        }
        if self.hold_fine(realm, level, key, ts, lo, planes, rivers) {
            ArtifactIngest::FineTile
        } else {
            ArtifactIngest::Shape
        }
    }

    /// One fine tile's levels from `lo` into its realm's book of its fine level, the book made with the head's own numbers
    /// on the first tile; `false` where the tile's side is not the book's, its levels are not the side's, or they do not
    /// join the levels held. A 128 m tile is stated as held (`ClientControlMsg::FineHeld` names 128 m tiles; the 16 m
    /// tiles' statement is owed a wire step, SL6). The tile's river list (B341 step 2, R1) is held beside its finest level,
    /// ★ and each level's run-on fold beside the level (ruling B377).
    #[allow(
        clippy::too_many_arguments,
        reason = "one tile's realm, level, key, side, first level, levels with their fold, and river list"
    )]
    fn hold_fine(
        &mut self,
        realm: RealmId,
        level: FineLevel,
        key: TileKey,
        ts: u32,
        lo: u32,
        (levels, fold, words): FinePlanes,
        rivers: Vec<vd_terrain::fine::river_list::ListLink>,
    ) -> bool {
        let Some(cache) = Arc::make_mut(&mut self.book).realms.get_mut(&realm) else {
            return false;
        };
        // ★ R2: a book resolves a held river list's points by the body's own rule (the realm names the body's seed).
        let solved = cache.far_solved.clone().filter(|_| level == FineLevel::L1);
        let fresh = || {
            FineBook::with_side(level, cache.head.edge, ts, cache.head.sea_m).map(|mut b| {
                if let RealmId::Planet(seed) = realm {
                    b.set_points_seed(seed);
                }
                // ★ (ruling B398: the 128 m book knows the tiles that never come.)
                b.set_solved(solved.clone());
                b
            })
        };
        let slot = match level {
            FineLevel::L1 => &mut cache.fine,
            FineLevel::L2 => &mut cache.finer,
        };
        // ★ THE BOOK CHANGED IN PLACE (the speed work, 2026-10-22): copied only while the renderer or a builder still
        // shares it (`Arc::make_mut`), never once per tile — a copy per tile grew with every tile a long flight holds. A
        // refused insert changes nothing (`FineBook::insert_water_from`); a first book is kept only once it holds a tile.
        let held = match slot {
            Some(book) if book.side_shift() == ts => {
                let book = Arc::make_mut(book);
                // ★ (Ruling B399: a far words' record's words beside its levels, in place of the run-on fold.)
                let inserted = if words.is_empty() {
                    book.insert_water_runon_from(key, lo, levels, fold)
                } else {
                    book.insert_water_words_from(key, lo, levels, words)
                };
                if !inserted {
                    return false;
                }
                if !rivers.is_empty() {
                    book.insert_rivers(key, rivers);
                }
                book.held_from(key)
            }
            Some(_) => return false,
            None => {
                let Some(mut book) = fresh() else {
                    return false;
                };
                // ★ (Ruling B399: a far words' record's words beside its levels, in place of the run-on fold.)
                let inserted = if words.is_empty() {
                    book.insert_water_runon_from(key, lo, levels, fold)
                } else {
                    book.insert_water_words_from(key, lo, levels, words)
                };
                if !inserted {
                    return false;
                }
                if !rivers.is_empty() {
                    book.insert_rivers(key, rivers);
                }
                let held = book.held_from(key);
                *slot = Some(Arc::new(book));
                held
            }
        };
        let held = held.unwrap_or(lo);
        cache.epoch += 1;
        if level == FineLevel::L1 {
            self.fine_held.push((realm, stated_tile(key, held)));
        }
        true
    }

    /// ★ THE FINE TILES HELD SINCE THE LAST CALL (ruling B81 Q3), and those of a realm that is served again (F8-15a),
    /// by realm, for the client to state.
    pub fn take_fine_held(&mut self) -> Vec<(RealmId, (u8, u32, u32, u8))> {
        std::mem::take(&mut self.fine_held)
    }
}

/// One 128 m tile as `ClientControlMsg::FineHeld` names it: its place, and the finest level held.
fn stated_tile(key: TileKey, finest: u32) -> (u8, u32, u32, u8) {
    let (tx, ty) = (key.tx as u32, key.ty as u32);
    (key.face.index(), tx, ty, finest as u8)
}

/// How many parts one fine tile may be cut into: the coder's worst case (four bytes a sample) over a 512 × 512 tile and
/// its means is under 1.5 MB, 46 parts of 32 KiB; a count far past it is no tile.
pub const MAX_FINE_PARTS: u32 = 64;

/// ★ A plants piece's parts at most (B386–B391): a forested tile's plants ~4.4 MB, 32 KiB a part — room for twice it.
pub const MAX_PLANTS_PARTS: u32 = 320;

/// ★ WHERE THE PICTURE'S EYES STAND ON A BODY (ruling B86 item 7, the player's disk cache: "on arrival the client reads
/// its disk first"): the renderer states, each frame, every body it builds ground for — the artifact it builds on, the
/// body, the head's band and sea, and its drawn and lead eye in the body's frame — and the disk cache beside the client's
/// transport names the fine tiles those eyes read by the one call the gateway and the realm's shard make
/// (`vd_terrain::artifact::fine_needs_of_head`), so it reads from the disk exactly what the eye needs, before the wire
/// brings it. Plain data, no pose derived (the eyes are the picture's own delivered ones).
pub struct FineEye {
    /// The body's realm.
    pub realm: RealmId,
    /// The artifact the eyes' ground is built on.
    pub digest: [u64; 2],
    /// The body as the lane builds it.
    pub body: Arc<vd_terrain::BodyDefinition>,
    /// The head's lowest and highest drawn ground and its sea (`ArtifactHead::{low_m, high_m, sea_m}`).
    pub band: (i32, i32, i16),
    /// The drawn eye, then the lead eye, then (ruling B380) the eye ahead where one runs, in metres in the body's frame.
    pub eyes: Vec<[f64; 3]>,
}

/// The renderer's statement of its eyes ([`FineEye`]), shared with the client's transport: the renderer writes, the
/// transport reads.
pub type FineEyes = Arc<std::sync::Mutex<Vec<FineEye>>>;

/// A bound on the levels a head may state: an edge halves per level, and no lattice's edge halves
/// more times than this ([`vd_terrain::macro_lattice::MACRO_EDGE_CEILING`] is 2 048 = 2¹¹).
pub const MAX_LEVELS: usize = 11;

#[cfg(test)]
pub(crate) mod tests {

    /// ★ A STANDING LIST PACKED READS BACK EVERY ENTRY IN ORDER, its fields as wide as the list needs: a home-planet tile's in
    /// 32-bit words, a larger body's cells in 64-bit words, an empty list empty.
    #[test]
    fn a_standing_list_packed_reads_back_every_entry() {
        use vd_terrain::plants::record::Standing;
        let list = vec![
            Standing {
                y: 4_095,
                x: 0,
                k: 127,
                canopy: true,
            },
            Standing {
                y: 0,
                x: 4_095,
                k: 0,
                canopy: false,
            },
            Standing {
                y: 1_234,
                x: 2_047,
                k: 9,
                canopy: true,
            },
        ];
        let held = StandingList::new(list.clone());
        assert_eq!(held.iter().collect::<Vec<_>>(), list);
        assert_eq!(held.held(), (3, 12));
        // A body whose tile holds 100 000 cells a side: the fields need 17 bits each, so 64-bit words.
        let big = vec![
            Standing {
                y: 99_999,
                x: 3,
                k: 5,
                canopy: false,
            },
            Standing {
                y: 7,
                x: 99_999,
                k: 1,
                canopy: true,
            },
        ];
        let held = StandingList::new(big.clone());
        assert_eq!(held.iter().collect::<Vec<_>>(), big);
        assert_eq!(held.held(), (2, 16));
        let held = StandingList::new(Vec::new());
        assert_eq!(held.iter().count(), 0);
        assert_eq!(held.held(), (0, 0));
    }
    use super::*;
    use crate::chunks::tests::even_wind;

    /// The drawn ground's range of a home-moon artifact, as its head states it (ruling B55).
    fn drawn_of(artifact: &vd_terrain::artifact::Artifact) -> (i32, i32) {
        artifact.drawn_range_m(
            &vd_terrain::home::home_moon()
                .macro_lattice()
                .expect("a lattice"),
        )
    }
    use vd_seed::bend::Face;
    use vd_terrain::artifact::{Artifact, TILE_EDGE};
    use vd_terrain::home::{HOME_SYSTEM_AGE_YR, home_moon, home_moon_solve_words};
    use vd_terrain::solve::Schedule;

    fn moon() -> (vd_terrain::BodyDefinition, MacroLattice, Artifact) {
        let moon = home_moon();
        let words = home_moon_solve_words();
        let lattice = MacroLattice::of(&moon).expect("a lattice");
        let (state, facies, _) =
            crate::test_solves::solved(&moon, &words, Schedule::standard(HOME_SYSTEM_AGE_YR));
        let climate =
            vd_terrain::climate::climate(&moon, &lattice, &words, &state.z, Some(state.sea_view()));
        let artifact = Artifact::of(&state, &facies, &climate, words.water_km3 > 0);
        (moon, lattice, artifact)
    }

    fn realm() -> RealmId {
        RealmId::Planet(41)
    }

    /// A stated head over the moon's 68-node lattice, levels none, the sea at `sea_m` (no solve needed).
    pub(crate) fn stated_head(realm: RealmId, sea_m: i16) -> BulkMsg {
        stated_head_with_wind(realm, sea_m, 0)
    }

    /// The same head, with `wind_parts` parts of the sea's wind after it.
    fn stated_head_with_wind(realm: RealmId, sea_m: i16, wind_parts: u32) -> BulkMsg {
        stated_head_of([5, 6], realm, sea_m, wind_parts)
    }

    /// The same head of the ground `digest`.
    pub(crate) fn stated_head_of(
        digest: [u64; 2],
        realm: RealmId,
        sea_m: i16,
        wind_parts: u32,
    ) -> BulkMsg {
        BulkMsg::ArtifactHead {
            realm,
            world_tag: 1,
            version: vd_terrain::artifact::ARTIFACT_VERSION,
            edge: 68,
            digest,
            tiles_per_edge: 2,
            levels: 0,
            sea_m,
            coast_parts: 0,
            low_m: -100,
            high_m: 100,
            wind_parts,
            records: false,
        }
    }

    /// A 128 m tile's record `2^ts` cells wide, every level one height.
    pub(crate) fn fine_record(ts: u32) -> Vec<u8> {
        fine_record_of(ts, vd_terrain::fine::read::MEAN_LEVELS)
    }

    /// A fine tile's record `2^ts` cells wide with `means` mean levels, level `k` the height `100 + k` (a 16 m tile's
    /// `200 + k`, so a read tells the two levels apart).
    fn fine_record_of(ts: u32, means: u32) -> Vec<u8> {
        let base = if means == vd_terrain::fine::read::MEAN_LEVELS {
            100
        } else {
            200
        };
        let heights: Vec<Vec<i32>> = (0..=means)
            .map(|k| vec![base + k as i32; (1usize << (ts - k)) * (1usize << (ts - k))])
            .collect();
        // The water's planes: every cell dry (slice W2's record form).
        let levels = vd_terrain::fine::tile::WaterLevels {
            level: heights
                .iter()
                .map(|l| vec![vd_terrain::fine::stitch::MISSING; l.len()])
                .collect(),
            wet: heights.iter().map(|l| vec![0; l.len()]).collect(),
            heights,
        };
        let whole = vd_terrain::fine::tile::encode_water_levels(&levels, ts).expect("codes");
        vd_terrain::fine::tile::water_range_record(&whole, 0, means + 1).expect("a range")
    }

    /// ★ A FIRST BOOK IS KEPT ONLY ONCE IT HOLDS A TILE, AND A HELD BOOK CHANGES IN PLACE (the speed work, 2026-10-22): a
    /// 16 m record too small for any book of its level, and a first 128 m record that stops short of the coarsest level,
    /// are refused and leave no book; a whole tile then makes the book, and the next tile goes into that same book while
    /// nothing else shares it, and into a copy while a reader holds the old one.
    #[test]
    fn a_first_fine_book_is_kept_only_once_it_holds_a_tile_and_a_held_one_changes_in_place() {
        let realm = RealmId::Planet(41);
        let mut rx = ArtifactReceiver::default();
        assert_eq!(rx.accept(stated_head(realm, 0)), ArtifactIngest::Head);
        let msg = |level: u8, tx: u32, bytes: Vec<u8>| BulkMsg::FineTilePart {
            realm,
            level,
            face: 2,
            tx,
            ty: 0,
            part: 0,
            parts: 1,
            bytes,
        };
        let tiny = fine_record_of(2, FineLevel::L2.mean_levels());
        assert_eq!(rx.accept(msg(2, 0, tiny)), ArtifactIngest::Shape);
        let means = vd_terrain::fine::read::MEAN_LEVELS;
        let heights: Vec<Vec<i32>> = (0..=means)
            .map(|k| vec![100; (32usize >> k) * (32usize >> k)])
            .collect();
        let water = vd_terrain::fine::tile::WaterLevels {
            level: heights
                .iter()
                .map(|l| vec![vd_terrain::fine::stitch::MISSING; l.len()])
                .collect(),
            wet: heights.iter().map(|l| vec![0; l.len()]).collect(),
            heights,
        };
        let whole = vd_terrain::fine::tile::encode_water_levels(&water, 5).expect("codes");
        let short = vd_terrain::fine::tile::water_range_record(&whole, 0, 2).expect("a range");
        assert_eq!(rx.accept(msg(1, 0, short)), ArtifactIngest::Shape);
        let none = rx.book().get(realm).cloned().expect("a cache");
        assert!(none.fine().is_none());
        assert!(none.finer().is_none());
        drop(none);
        assert_eq!(
            rx.accept(msg(1, 0, fine_record(5))),
            ArtifactIngest::FineTile
        );
        let first = rx
            .book()
            .get(realm)
            .and_then(|c| c.fine().map(Arc::as_ptr))
            .expect("a book");
        assert_eq!(
            rx.accept(msg(1, 1, fine_record(5))),
            ArtifactIngest::FineTile
        );
        let held = rx.book().get(realm).cloned().expect("a cache");
        assert_eq!(
            held.fine().map(Arc::as_ptr),
            Some(first),
            "changed in place"
        );
        assert_eq!(
            rx.accept(msg(1, 2, fine_record(5))),
            ArtifactIngest::FineTile
        );
        let after = rx.book().get(realm).cloned().expect("a cache");
        assert_ne!(
            after.fine().map(Arc::as_ptr),
            Some(first),
            "a reader holds the old book"
        );
        assert_eq!(held.fine().map(|b| b.len()), Some(2));
        assert_eq!(after.fine().map(|b| b.len()), Some(3));
    }

    /// ★ A HEAD THAT COMES AGAIN BRINGS NO GROUND A SECOND TIME (F8-15a, ruling PH83; the step 1 plan's §3.118 item 3
    /// (n)): a client holds a planet's artifact, two 128 m tiles and one 16 m tile. The planet left the picture and
    /// came back, so the gateway serves its head again.
    ///
    /// 1. The whole artifact is named, and both 128 m tiles are said again, each with its finest level. The 16 m tile
    ///    has no word on the wire.
    /// 2. A head of the same ground that announces the sea's wind keeps the ground and says the tiles alone: the whole
    ///    artifact is named only when the wind is here too (G-HEAD-AGAIN, F8-15d).
    /// 3. A realm that is forgotten takes what was not said of it along.
    #[test]
    fn a_head_that_comes_again_says_what_is_held() {
        let (realm, digest) = (RealmId::Planet(41), [5, 6]);
        let mut rx = ArtifactReceiver::default();
        assert_eq!(rx.accept(stated_head(realm, 0)), ArtifactIngest::Head);
        let tile = |level: u8, tx: u32, bytes: Vec<u8>| BulkMsg::FineTilePart {
            realm,
            level,
            face: 2,
            tx,
            ty: 0,
            part: 0,
            parts: 1,
            bytes,
        };
        for tx in [0, 1] {
            let landed = rx.accept(tile(1, tx, fine_record(5)));
            assert_eq!(landed, ArtifactIngest::FineTile);
        }
        let finer = fine_record_of(5, FineLevel::L2.mean_levels());
        assert_eq!(rx.accept(tile(2, 0, finer)), ArtifactIngest::FineTile);
        let said = vec![(realm, (2, 0, 0, 0)), (realm, (2, 1, 0, 0))];
        assert_eq!(rx.take_fine_held(), said);
        // 1. The head again, of an artifact that is whole.
        let again = rx.accept(stated_head(realm, 0));
        assert_eq!(again, ArtifactIngest::HeldHead { realm, digest });
        assert_eq!(rx.take_fine_held(), said);
        assert_eq!(rx.counters.duplicates, 1);
        // 2. A head of the same ground that waits for its wind, and the same head once more.
        let waits = stated_head_with_wind(realm, 0, 1);
        for _ in 0..2 {
            assert_eq!(rx.accept(waits.clone()), ArtifactIngest::SameHead);
            assert_eq!(rx.take_fine_held(), said);
        }
        // 3. The realm goes before a tile that landed was said.
        let landed = rx.accept(tile(1, 7, fine_record(5)));
        assert_eq!(landed, ArtifactIngest::FineTile);
        rx.forget(realm);
        assert_eq!(rx.take_fine_held(), []);
        assert_eq!(rx.accept(waits), ArtifactIngest::Head);
    }

    /// ★ A TILE'S RIVER LIST IS HELD BESIDE ITS LEVELS (B341 step 2, R1): a range from level 0 of the river form lands its list in
    /// the book with the tile; the older form's tile holds none.
    #[test]
    fn a_tiles_river_list_is_held_beside_its_levels() {
        use vd_terrain::fine::river_list::{ListLink, ListPoint};
        let realm = RealmId::Planet(42);
        let mut rx = ArtifactReceiver::default();
        assert_eq!(rx.accept(stated_head(realm, 0)), ArtifactIngest::Head);
        let msg = |tx: u32, bytes: Vec<u8>| BulkMsg::FineTilePart {
            realm,
            level: 1,
            face: 2,
            tx,
            ty: 0,
            part: 0,
            parts: 1,
            bytes,
        };
        let means = vd_terrain::fine::read::MEAN_LEVELS;
        let heights: Vec<Vec<i32>> = (0..=means)
            .map(|k| vec![100; (32usize >> k) * (32usize >> k)])
            .collect();
        let water = vd_terrain::fine::tile::WaterLevels {
            level: heights
                .iter()
                .map(|l| vec![vd_terrain::fine::stitch::MISSING; l.len()])
                .collect(),
            wet: heights.iter().map(|l| vec![0; l.len()]).collect(),
            heights,
        };
        let p = |i: i32| ListPoint {
            face: 2,
            i,
            j: 3,
            k: 0,
        };
        let links = vec![ListLink {
            from: p(4),
            to: p(5),
            width: 50,
            depth: 20,
            thalweg_cm: 2_000,
            stage: 10,
            speed: 120,
            d50: 300,
            state: 0,
        }];
        let whole =
            vd_terrain::fine::tile::encode_water_levels_rivers(&water, 5, &links).expect("codes");
        let range =
            vd_terrain::fine::tile::water_range_record(&whole, 0, means + 1).expect("a range");
        assert_eq!(rx.accept(msg(0, range)), ArtifactIngest::FineTile);
        assert_eq!(rx.accept(msg(1, fine_record(5))), ArtifactIngest::FineTile);
        let cache = rx.book().get(realm).cloned().expect("a cache");
        let book = cache.fine().expect("a book");
        let key = |tx: i32| TileKey {
            face: vd_seed::bend::Face::from_index(2).expect("a face"),
            tx,
            ty: 0,
        };
        assert_eq!(book.rivers(key(0)), Some(links.as_slice()));
        assert_eq!(book.rivers(key(1)), None);
    }

    /// ★ A TILE'S RUN-ON FOLD IS HELD BY LEVEL (ruling B377): the far copies of the run-on form land their folds in the book; a
    /// finer level without one keeps them, and the same far copies again are a duplicate; a tile held from an older record takes
    /// the folds from the run-on form's far copies (no duplicate); a record parked before its head lands with its folds.
    #[test]
    fn a_tiles_run_on_fold_is_held_by_level() {
        let realm = RealmId::Planet(43);
        let mut rx = ArtifactReceiver::default();
        assert_eq!(rx.accept(stated_head(realm, 0)), ArtifactIngest::Head);
        let msg = |realm: RealmId, tx: u32, bytes: Vec<u8>| BulkMsg::FineTilePart {
            realm,
            level: 1,
            face: 2,
            tx,
            ty: 0,
            part: 0,
            parts: 1,
            bytes,
        };
        let means = vd_terrain::fine::read::MEAN_LEVELS;
        let heights: Vec<Vec<i32>> = (0..=means)
            .map(|k| vec![100; (32usize >> k) * (32usize >> k)])
            .collect();
        let water = vd_terrain::fine::tile::WaterLevels {
            level: heights
                .iter()
                .map(|l| vec![vd_terrain::fine::stitch::MISSING; l.len()])
                .collect(),
            wet: heights.iter().map(|l| vec![0; l.len()]).collect(),
            heights,
        };
        let area: Vec<f64> = (0..32 * 32).map(|c| f64::from(c + 1)).collect();
        let fold = vd_terrain::fine::runon::fold_levels(&area, 32, 2, means as u8).expect("a fold");
        let whole = vd_terrain::fine::tile::encode_water_levels_runon(&water, 5, &[], &fold)
            .expect("codes");
        let range = |lo: u32, hi: u32| {
            vd_terrain::fine::tile::water_range_record(&whole, lo, hi).expect("a range")
        };
        let face = vd_seed::bend::Face::from_index(2).expect("a face");
        let key = |tx: i32| TileKey { face, tx, ty: 0 };
        let fold_at = |rx: &ArtifactReceiver, realm: RealmId, x: i64| {
            rx.book()
                .get(realm)
                .and_then(|c| c.fine().and_then(|b| b.runon_at(face, 2, x, 0)))
        };
        assert_eq!(
            rx.accept(msg(realm, 0, range(2, means + 1))),
            ArtifactIngest::FineTile
        );
        assert_eq!(fold_at(&rx, realm, 0), Some(fold[0][0]));
        assert_eq!(
            rx.accept(msg(realm, 0, range(1, 2))),
            ArtifactIngest::FineTile
        );
        assert_eq!(fold_at(&rx, realm, 0), Some(fold[0][0]));
        assert_eq!(
            rx.accept(msg(realm, 0, range(2, 3))),
            ArtifactIngest::Duplicate
        );
        // A tile held from an older record: the run-on form's far copies bring its folds.
        let older = vd_terrain::fine::tile::encode_water_levels(&water, 5).expect("codes");
        let older =
            vd_terrain::fine::tile::water_range_record(&older, 2, means + 1).expect("a range");
        assert_eq!(rx.accept(msg(realm, 1, older)), ArtifactIngest::FineTile);
        assert_eq!(fold_at(&rx, realm, 8), None);
        assert_eq!(
            rx.accept(msg(realm, 1, range(2, 3))),
            ArtifactIngest::FineTile
        );
        assert_eq!(fold_at(&rx, realm, 8), Some(fold[0][0]));
        // Parked before its head, landed with its folds.
        let later = RealmId::Planet(44);
        assert_eq!(
            rx.accept(msg(later, 0, range(2, means + 1))),
            ArtifactIngest::FineParked
        );
        assert_eq!(rx.accept(stated_head(later, 0)), ArtifactIngest::Head);
        assert_eq!(fold_at(&rx, later, 0), Some(fold[0][0]));
        assert_eq!(
            rx.book()
                .get(realm)
                .and_then(|c| c.fine().map(|b| b.holds_runon(key(0), 5))),
            Some(true)
        );
    }

    /// ★ A TILE'S FAR WORDS ARE HELD BY LEVEL (ruling B399): a levels' record of the far words' form lands each far level's words in
    /// the book (decoded over the level's land), the same record again is a duplicate; a tile held from a run-on record takes the
    /// words from the far words' form (no duplicate); a record whose block does not decode is refused.
    #[test]
    fn a_tiles_far_words_are_held_by_level() {
        use vd_terrain::plants::far_words::{PLANES, Word, encode_level, mask};
        let realm = RealmId::Planet(45);
        let mut rx = ArtifactReceiver::default();
        assert_eq!(rx.accept(stated_head(realm, 0)), ArtifactIngest::Head);
        let msg = |tx: u32, bytes: Vec<u8>| BulkMsg::FineTilePart {
            realm,
            level: 1,
            face: 2,
            tx,
            ty: 0,
            part: 0,
            parts: 1,
            bytes,
        };
        let means = vd_terrain::fine::read::MEAN_LEVELS;
        let heights: Vec<Vec<i32>> = (0..=means)
            .map(|k| vec![100; (32usize >> k) * (32usize >> k)])
            .collect();
        let water = vd_terrain::fine::tile::WaterLevels {
            level: heights
                .iter()
                .map(|l| vec![vd_terrain::fine::stitch::MISSING; l.len()])
                .collect(),
            wet: heights
                .iter()
                .map(|l| (0..l.len()).map(|c| if c % 3 == 0 { 255 } else { 0 }).collect())
                .collect(),
            heights,
        };
        let area: Vec<f64> = (0..32 * 32).map(|c| f64::from(c + 1)).collect();
        let fold = vd_terrain::fine::runon::fold_levels(&area, 32, 2, means as u8).expect("a fold");
        let whole = vd_terrain::fine::tile::encode_water_levels_runon(&water, 5, &[], &fold).expect("codes");
        let word = |k: u32, c: usize| -> Word { [(k as usize * 40 + c) as u8; PLANES] };
        let block = |k: u32| {
            let (h, w) = (&water.heights[k as usize], &water.wet[k as usize]);
            let land = mask(h, w);
            let words: Vec<Word> =
                (0..h.len()).map(|c| if land[c] { word(k, c) } else { [0; PLANES] }).collect();
            encode_level(&words, &land, 32usize >> k)
        };
        let range = vd_terrain::fine::tile::water_range_record(&whole, 2, means + 1).expect("a range");
        let words = vd_terrain::fine::tile::with_far_words(&range, &block).expect("the words' form");
        let face = vd_seed::bend::Face::from_index(2).expect("a face");
        let word_at = |rx: &ArtifactReceiver, x: i64, k: u32| {
            rx.book()
                .get(realm)
                .and_then(|c| c.fine().and_then(|b| b.word_at(face, k, x, 0)))
        };
        assert_eq!(rx.accept(msg(0, words.clone())), ArtifactIngest::FineTile);
        assert_eq!(word_at(&rx, 1, 2), Some(word(2, 1)));
        assert_eq!(word_at(&rx, 0, 2), Some([0; PLANES]));
        assert_eq!(word_at(&rx, 2, 3), Some(word(3, 2)));
        assert_eq!(rx.accept(msg(0, words.clone())), ArtifactIngest::Duplicate);
        // A tile held from the run-on form takes the words from the far words' form.
        assert_eq!(rx.accept(msg(1, range.clone())), ArtifactIngest::FineTile);
        assert_eq!(word_at(&rx, 9, 2), None);
        let other = vd_terrain::fine::tile::with_far_words(&range, &block).expect("the words' form");
        assert_eq!(rx.accept(msg(1, other)), ArtifactIngest::FineTile);
        assert_eq!(word_at(&rx, 9, 2), Some(word(2, 1)));
        // A block that does not decode: refused.
        let broken = vd_terrain::fine::tile::with_far_words(&range, &|_| Some(vec![1, 2, 3])).expect("the form");
        assert_eq!(rx.accept(msg(2, broken)), ArtifactIngest::Shape);
    }

    /// The field a pick hands a build on the fine ground, or none while it waits or stands on the rough ground.
    fn ready(pick: FieldPick) -> Option<SharedField> {
        match pick {
            FieldPick::Ready(field) => Some(field),
            FieldPick::Rough(_) | FieldPick::Coarse(_) | FieldPick::Waiting => None,
        }
    }

    /// The field a pick hands a build on the 128 m ground under the 16 m level.
    fn coarse(pick: FieldPick) -> Option<SharedField> {
        match pick {
            FieldPick::Coarse(field) => Some(field),
            FieldPick::Ready(_) | FieldPick::Rough(_) | FieldPick::Waiting => None,
        }
    }

    /// The field a pick hands a build on the rough ground.
    fn rough(pick: FieldPick) -> Option<SharedField> {
        match pick {
            FieldPick::Rough(field) => Some(field),
            FieldPick::Ready(_) | FieldPick::Coarse(_) | FieldPick::Waiting => None,
        }
    }

    /// ★ A FINE TILE IS ASSEMBLED, HELD AND READ (B2): its parts kept until whole, parked before its head and landed with
    /// it; a level, a count or a record that is not one refused by shape, a side the book does not hold too; a chunk at
    /// rungs 0–12 of a wet realm reads it through the fine field once every tile of its stencils is here and waits
    /// before; a dry realm, a rung over 12 and a waiting pick stand as they were; a realm forgotten forgets its parts.
    #[test]
    fn a_fine_tile_is_assembled_held_and_read_and_a_chunk_waits_for_it() {
        let wet = RealmId::Planet(77);
        let record = fine_record(5);
        let half = record.len() / 2;
        let part = |part: u32, parts: u32, bytes: &[u8]| BulkMsg::FineTilePart {
            realm: wet,
            level: 1,
            face: 2,
            tx: 1,
            ty: 1,
            part,
            parts,
            bytes: bytes.to_vec(),
        };
        let mut rx = ArtifactReceiver::default();
        assert_eq!(
            rx.accept(part(0, 2, &record[..half])),
            ArtifactIngest::FinePart
        );
        assert_eq!(
            rx.accept(part(0, 2, &record[..half])),
            ArtifactIngest::Duplicate
        );
        assert_eq!(
            rx.accept(part(1, 2, &record[half..])),
            ArtifactIngest::FineParked
        );
        // By shape: a level no level holds, a face past six, a part past its count, a count past the bound, a record
        // that is no record.
        let shaped =
            |level: u8, face: u8, part: u32, parts: u32, bytes: Vec<u8>| BulkMsg::FineTilePart {
                realm: wet,
                level,
                face,
                tx: 0,
                ty: 0,
                part,
                parts,
                bytes,
            };
        for msg in [
            shaped(3, 2, 0, 1, record.clone()),
            shaped(1, 6, 0, 1, record.clone()),
            shaped(1, 2, 1, 1, record.clone()),
            shaped(1, 2, 0, MAX_FINE_PARTS + 1, record.clone()),
            shaped(1, 2, 0, 1, vec![9, 9, 9]),
        ] {
            assert_eq!(rx.accept(msg), ArtifactIngest::Shape);
        }
        // A tile shipped again under another cut starts over.
        assert_eq!(
            rx.accept(shaped(1, 2, 0, 3, record[..10].to_vec())),
            ArtifactIngest::FinePart
        );
        assert_eq!(
            rx.accept(shaped(1, 2, 0, 1, record.clone())),
            ArtifactIngest::FineParked
        );
        // The head lands the two parked tiles.
        assert_eq!(rx.accept(stated_head(wet, 0)), ArtifactIngest::Head);
        assert_eq!((rx.counters.fine_tiles, rx.counters.fine_parked), (2, 2));
        let face = Face::from_index(2).expect("a face");
        let cache = rx.book().get(wet).cloned().expect("a cache");
        assert!(
            cache
                .fine()
                .is_some_and(|b| b.holds(TileKey { face, tx: 1, ty: 1 }))
        );
        // A tile of another side is refused; a whole tile after the head is held.
        let wider = fine_record(6);
        let other = |tx: u32, bytes: &[u8]| BulkMsg::FineTilePart {
            realm: wet,
            level: 1,
            face: 2,
            tx,
            ty: 1,
            part: 0,
            parts: 1,
            bytes: bytes.to_vec(),
        };
        assert_eq!(rx.accept(other(2, &wider)), ArtifactIngest::Shape);
        assert_eq!(rx.accept(other(3, &record)), ArtifactIngest::FineTile);
        // ★ FAR COPIES FIRST (B86 item 3): a tile's coarse levels alone are held; finer levels join them below; levels that
        // stop short of the coarsest a fresh tile needs are refused.
        // The levels in slice W2's water form (every cell dry), the only form the client reads.
        let levels = |lo: u32, hi: u32| {
            let heights: Vec<Vec<i32>> = (0..=vd_terrain::fine::read::MEAN_LEVELS)
                .map(|k| vec![100 + k as i32; (32usize >> k) * (32usize >> k)])
                .collect();
            let water = vd_terrain::fine::tile::WaterLevels {
                level: heights
                    .iter()
                    .map(|l| vec![vd_terrain::fine::stitch::MISSING; l.len()])
                    .collect(),
                wet: heights.iter().map(|l| vec![0; l.len()]).collect(),
                heights,
            };
            let whole = vd_terrain::fine::tile::encode_water_levels(&water, 5).expect("codes");
            vd_terrain::fine::tile::water_range_record(&whole, lo, hi).expect("a range")
        };
        let far = |tx: u32, ty: u32, bytes: &[u8]| BulkMsg::FineTilePart {
            realm: wet,
            level: 1,
            face: 2,
            tx,
            ty,
            part: 0,
            parts: 1,
            bytes: bytes.to_vec(),
        };
        let held_from = |rx: &ArtifactReceiver, tx: i32| {
            rx.book().get(wet).and_then(|c| {
                c.fine()
                    .and_then(|b| b.held_from(TileKey { face, tx, ty: 2 }))
            })
        };
        assert_eq!(
            rx.accept(far(4, 2, &levels(3, 6))),
            ArtifactIngest::FineTile
        );
        assert_eq!(held_from(&rx, 4), Some(3));
        assert_eq!(
            rx.accept(far(4, 2, &levels(1, 3))),
            ArtifactIngest::FineTile
        );
        assert_eq!(held_from(&rx, 4), Some(1));
        // ★ A record the book already holds is not decoded: the same levels again, and a coarser record, are duplicates.
        let duplicates = rx.counters.duplicates;
        assert_eq!(
            rx.accept(far(4, 2, &levels(1, 3))),
            ArtifactIngest::Duplicate
        );
        assert_eq!(
            rx.accept(far(4, 2, &levels(3, 6))),
            ArtifactIngest::Duplicate
        );
        assert_eq!(rx.counters.duplicates, duplicates + 2);
        assert_eq!(held_from(&rx, 4), Some(1));
        assert_eq!(rx.accept(far(5, 2, &levels(0, 2))), ArtifactIngest::Shape);
        assert_eq!(held_from(&rx, 5), None);
        // The chunk at rung 0 over cells 6 199 … 6 262 both ways reads samples 45 … 51: the tile (1, 1) alone.
        let cache = rx.book().get(wet).cloned().expect("a cache");
        let inner: SharedField = Arc::new(TileCache::new(68));
        let at = |rung: u8, x: i32| ChunkKey {
            face,
            rung,
            x,
            y: 100,
            z: 0,
        };
        // ★ THE 16 m LEVEL (ruling B95): with no 16 m tile here the chunk is COARSE — built on the 128 m ground, and the
        // cache's coarse view reads the same chunk on it as ready; a rung over 6 is ready on the 128 m ground alone.
        let try_lattice = MacroLattice::of(&home_moon()).expect("a lattice");
        let wrapped = coarse(cache.with_fine(
            FieldPick::Ready(Arc::clone(&inner)),
            at(0, 100),
            &try_lattice,
        ))
        .expect("coarse");
        assert!(!Arc::ptr_eq(&wrapped, &inner));
        assert_eq!(
            wrapped.fine_z(face, 0, 0, 6_230, 6_230),
            cache.fine().expect("a book").z(face, 0, 0, 6_230, 6_230)
        );
        let lattice = MacroLattice::of(&home_moon()).expect("a lattice");
        // Its span waits for the 16 m ground; a rung over 6 and the rough and coarse views do not.
        assert!(cache.finer_waits(face, 0, 100, 100));
        assert!(!cache.finer_waits(face, 7, 1, 100));
        assert!(!cache.rough_view().finer_waits(face, 0, 100, 100));
        assert!(!cache.coarse_view().finer_waits(face, 0, 100, 100));
        let view = cache.coarse_view();
        assert_eq!(
            (view.is_coarse_view(), cache.is_coarse_view()),
            (true, false)
        );
        assert!(view.is_coarse(&lattice, at(0, 100)));
        assert!(
            ready(view.with_fine(
                FieldPick::Ready(Arc::clone(&inner)),
                at(0, 100),
                &try_lattice
            ))
            .is_some()
        );
        // A rung over 6 is ready on the 128 m ground alone: the chunk (1, 1) at rung 7 reads the samples 59 … 127 both
        // ways, the 128 m tiles (1 … 3, 1 … 3), all sent now.
        for ty in 1..=3u32 {
            for tx in 1..=3u32 {
                rx.accept(BulkMsg::FineTilePart {
                    realm: wet,
                    level: 1,
                    face: 2,
                    tx,
                    ty,
                    part: 0,
                    parts: 1,
                    bytes: record.clone(),
                });
            }
        }
        let cache = rx.book().get(wet).cloned().expect("a cache");
        let r7 = ChunkKey {
            face,
            rung: 7,
            x: 1,
            y: 1,
            z: 0,
        };
        assert!(
            ready(cache.with_fine(FieldPick::Ready(Arc::clone(&inner)), r7, &try_lattice))
                .is_some()
        );
        assert!(!cache.is_coarse(&lattice, r7));
        // The 16 m tile under the chunk (samples 384 … 394 at rung 4: the tile (12, 12) alone) lands; the chunk is ready
        // on it, and reads the 16 m ground.
        let finer = |tx: u32, bytes: &[u8]| BulkMsg::FineTilePart {
            realm: wet,
            level: 2,
            face: 2,
            tx,
            ty: 12,
            part: 0,
            parts: 1,
            bytes: bytes.to_vec(),
        };
        assert_eq!(
            rx.accept(finer(12, &fine_record_of(5, 2))),
            ArtifactIngest::FineTile
        );
        // A 16 m record that carries the 128 m level's count of levels is refused by shape.
        assert_eq!(rx.accept(finer(13, &record)), ArtifactIngest::Shape);
        let cache = rx.book().get(wet).cloned().expect("a cache");
        assert!(!cache.finer_waits(face, 0, 100, 100));
        let wrapped = ready(cache.with_fine(
            FieldPick::Ready(Arc::clone(&inner)),
            at(0, 100),
            &try_lattice,
        ))
        .expect("ready");
        assert_eq!(
            wrapped.fine_z(face, 0, 0, 6_230, 6_230),
            cache.finer().expect("a book").z(face, 0, 0, 6_230, 6_230)
        );
        assert_ne!(
            wrapped.fine_z(face, 0, 0, 6_230, 6_230),
            cache.fine().expect("a book").z(face, 0, 0, 6_230, 6_230)
        );
        // A chunk over a tile not held stands on the rough ground (B86 item 7): the field under the fine ground, and the
        // cache's rough view reads the same chunk on it too; a rung over 12 and a waiting pick stand as they were.
        assert!(
            ready(cache.with_fine(
                FieldPick::Ready(Arc::clone(&inner)),
                at(0, 400),
                &try_lattice
            ))
            .is_none()
        );
        let under = rough(cache.with_fine(
            FieldPick::Ready(Arc::clone(&inner)),
            at(0, 400),
            &try_lattice,
        ))
        .expect("rough");
        assert!(Arc::ptr_eq(&under, &inner));
        let view = cache.rough_view();
        assert_eq!((view.is_rough_view(), cache.is_rough_view()), (true, false));
        assert!(Arc::ptr_eq(
            &ready(view.with_fine(
                FieldPick::Ready(Arc::clone(&inner)),
                at(0, 100),
                &try_lattice
            ))
            .expect("ready"),
            &inner
        ));
        assert!(
            rough(cache.with_fine(
                FieldPick::Ready(Arc::clone(&inner)),
                at(0, 100),
                &try_lattice
            ))
            .is_none()
        );
        let kept = ready(cache.with_fine(
            FieldPick::Ready(Arc::clone(&inner)),
            at(13, 0),
            &try_lattice,
        ))
        .expect("ready");
        assert!(Arc::ptr_eq(&kept, &inner));
        assert!(ready(cache.with_fine(FieldPick::Waiting, at(0, 100), &try_lattice)).is_none());
        // The rung's field reads the fine ground too, at rungs it serves: the 16 m ground where its tile is held (the cell
        // 778 at rung 3 lies on the 16 m tile (12, 12)), the 128 m ground where it is not (the cell 1 200: the 16 m tile
        // (18, 18) is not here, the 128 m tile (2, 2) is).
        let near = cache.field_at_rung(&lattice, 3).expect("a field");
        assert_eq!(
            near.fine_z(face, 3, 3, 778, 778),
            cache.finer().expect("a 16 m book").z(face, 3, 3, 778, 778)
        );
        assert_eq!(
            near.fine_z(face, 3, 3, 1_200, 1_200),
            cache.fine().expect("a book").z(face, 3, 3, 1_200, 1_200)
        );
        // A dry realm's chunk stands on its pick, with or without a book.
        let dry = RealmId::Planet(78);
        assert_eq!(
            rx.accept(stated_head(dry, vd_terrain::artifact::DRY_M)),
            ArtifactIngest::Head
        );
        let dry_cache = rx.book().get(dry).cloned().expect("a cache");
        let kept = ready(dry_cache.with_fine(
            FieldPick::Ready(Arc::clone(&inner)),
            at(0, 100),
            &try_lattice,
        ))
        .expect("ready");
        assert!(Arc::ptr_eq(&kept, &inner));
        assert!(!dry_cache.finer_waits(face, 0, 100, 100));
        // A wet realm with no tile yet waits, and its fine rungs' field is not here yet (a reader stands on a coarser level
        // and reads again); over rung 12 the plain field answers.
        let bare = RealmId::Planet(79);
        assert_eq!(rx.accept(stated_head(bare, 0)), ArtifactIngest::Head);
        let bare_cache = rx.book().get(bare).cloned().expect("a cache");
        assert!(
            ready(bare_cache.with_fine(
                FieldPick::Ready(Arc::clone(&inner)),
                at(0, 100),
                &try_lattice
            ))
            .is_none()
        );
        assert!(bare_cache.field_at_rung(&lattice, 3).is_none());
        assert!(bare_cache.field_at_rung(&lattice, 13).is_some());
        // A dry realm's fine rung answers its plain field.
        assert!(dry_cache.field_at_rung(&lattice, 3).is_some());
        // A realm forgotten forgets its parts.
        assert_eq!(
            rx.accept(part(0, 2, &record[..half])),
            ArtifactIngest::FinePart
        );
        rx.forget(wet);
        assert_eq!(
            rx.accept(part(1, 2, &record[half..])),
            ArtifactIngest::FinePart
        );
    }

    /// A head over the moon's 68-node lattice (no solve needed), its sea at nought, with two levels and no wind.
    fn small_head(digest: [u64; 2], coast_parts: u32) -> BulkMsg {
        late_head(digest, coast_parts, 0)
    }

    /// That head, which announces a coast in `coast_parts` parts and a wind in `wind_parts`.
    fn late_head(digest: [u64; 2], coast_parts: u32, wind_parts: u32) -> BulkMsg {
        BulkMsg::ArtifactHead {
            realm: realm(),
            world_tag: 1,
            version: vd_terrain::artifact::ARTIFACT_VERSION,
            edge: 68,
            digest,
            tiles_per_edge: 2,
            levels: 2,
            sea_m: 0,
            coast_parts,
            low_m: -100,
            high_m: 100,
            wind_parts,
            records: false,
        }
    }

    /// A receiver with that head and its two pyramid levels: each block 100 m high, and the first level's block 5 at 40 m.
    fn two_levels() -> ArtifactReceiver {
        let mut rx = ArtifactReceiver::default();
        assert_eq!(rx.accept(small_head([5, 6], 0)), ArtifactIngest::Head);
        let mut finest = vec![100; 6 * 34 * 34];
        finest[5] = 40;
        rx.accept(part_of(1, 0, 1, finest));
        rx.accept(part_of(2, 0, 1, vec![100; 6 * 17 * 17]));
        assert!(rx.book().get(realm()).expect("a cache").whole());
        rx
    }

    /// ★ G-HEAD-AGAIN: THE SAME GROUND UNDER A HEAD OF OTHER LATE COUNTS STAYS (F8-15d, ruling PH83; the step 1 plan's
    /// §3.122; written before its run). A coast lands late behind a ground whose head announced none.
    ///
    /// 1. A head of the same ground that announces three coast parts comes: the client says that it holds the ground, each level
    ///    is the one that it held, and the coast is there.
    /// 2. A client that lacks the coast keeps its levels, and is whole when the coast has come in the newer head's count.
    /// 3. A head of another world starts the ground over.
    /// 4. The first half of a coast and of a wind that came under the older head never joins a half of the newer streams, also
    ///    where both are cut in two.
    ///
    /// PREDICTED on the text before the cure: FAILS at 1, where the whole ground goes.
    #[test]
    fn g_head_again_the_same_ground_stays_under_a_newer_head() {
        let mask = vec![0u8; vd_terrain::artifact::coast_bytes(6 * 68 * 68)];
        let digest = [5, 6];
        let whole = ArtifactIngest::ArtifactWhole {
            realm: realm(),
            digest,
        };
        let level = |rx: &ArtifactReceiver| {
            let book = rx.book();
            let level = book.get(realm()).and_then(|cache| cache.level(1).cloned());
            level.expect("the first level")
        };
        // (1)
        let mut rx = two_levels();
        assert_eq!(rx.accept(coast_part(&mask, 0, 1)), whole);
        let before = level(&rx);
        let held = ArtifactIngest::HeldHead {
            realm: realm(),
            digest,
        };
        assert_eq!(rx.accept(small_head(digest, 3)), held);
        assert!(Arc::ptr_eq(&before, &level(&rx)), "the level stands");
        // (2)
        let mut rx = two_levels();
        let before = level(&rx);
        assert_eq!(rx.accept(small_head(digest, 2)), ArtifactIngest::SameHead);
        assert!(Arc::ptr_eq(&before, &level(&rx)), "the level stands");
        assert_eq!(rx.accept(coast_part(&mask, 0, 1)), ArtifactIngest::Shape);
        let parts = [0, 1].map(|part| rx.accept(coast_part(&mask, part, 2)));
        assert_eq!(parts, [ArtifactIngest::CoastPart, whole]);
        // (3)
        assert_eq!(rx.accept(small_head([5, 7], 2)), ArtifactIngest::Head);
        let book = rx.book();
        assert!(
            book.get(realm())
                .is_some_and(|cache| cache.level(1).is_none())
        );
        // (4)
        let sea = vec![0x55u8; mask.len()];
        let [calm, windy] = [400, 500].map(|cms| even_wind(cms).to_bytes());
        let begun = |newer: BulkMsg| {
            let mut rx = ArtifactReceiver::default();
            assert_eq!(rx.accept(late_head(digest, 2, 2)), ArtifactIngest::Head);
            let first = [coast_part(&mask, 0, 2), wind_part(&calm, 0, 2)];
            let kept = [ArtifactIngest::CoastPart, ArtifactIngest::WindPart];
            assert_eq!(first.map(|part| rx.accept(part)), kept);
            assert_eq!(rx.accept(newer), ArtifactIngest::SameHead);
            rx
        };
        let mut rx = begun(late_head(digest, 2, 1));
        let parts = [0, 1].map(|part| rx.accept(coast_part(&sea, part, 2)));
        let both = [ArtifactIngest::CoastPart, ArtifactIngest::CoastWhole];
        assert_eq!(parts, both);
        let book = rx.book();
        let coast = book.get(realm()).and_then(|cache| cache.coast.as_deref());
        assert_eq!(coast, Some(&sea[..]));
        let mut rx = begun(late_head(digest, 1, 2));
        let parts = [0, 1].map(|part| rx.accept(wind_part(&windy, part, 2)));
        assert_eq!(parts, [ArtifactIngest::WindPart, ArtifactIngest::WindWhole]);
        let book = rx.book();
        let wind = book.get(realm()).and_then(|cache| cache.wind());
        assert_eq!(wind.map(|wind| wind.speed_cms[0]), Some(500));
    }

    /// ★ G-WORLD-GOES (F8-15d, the third reader's points 11 and 13; written before its run): WHAT IS HALF DONE OF A GROUND
    /// GOES WITH IT. A client holds a planet's ground. A 128 m tile of it landed and is not said yet, and the first half of
    /// another tile, of a plants piece, of a newer coast, of a newer climate record and of the far lakes came. (Another client
    /// has the first half of a level. A third one has the rows of a tile, which wait for their rock record, and the first half
    /// of another tile's record.) Then another ground's head comes, or the planet is forgotten. Nothing is said of the older
    /// tile, and no half waits for the rest of it.
    ///
    /// PREDICTED on the text before the cure: FAILS (at another ground's head all three stay; of a forgotten planet the
    /// plants' half stays).
    #[test]
    fn g_world_goes_nothing_half_done_of_the_older_ground_stays() {
        let begun = || {
            let mut rx = two_levels();
            let tile = |tx: u32, parts: u32| BulkMsg::FineTilePart {
                realm: realm(),
                level: 1,
                face: 2,
                tx,
                ty: 0,
                part: 0,
                parts,
                bytes: fine_record(5),
            };
            assert_eq!(rx.accept(tile(0, 1)), ArtifactIngest::FineTile);
            assert_eq!(rx.accept(tile(1, 2)), ArtifactIngest::FinePart);
            let plants = BulkMsg::PlantsPart {
                realm: realm(),
                face: 2,
                tx: 0,
                ty: 0,
                piece: vd_terrain::plants::record::PLANTS_PIECE,
                part: 0,
                parts: 2,
                bytes: vec![1],
            };
            assert_eq!(rx.accept(plants), ArtifactIngest::PlantsPart);
            let lakes = BulkMsg::ArtifactLakes {
                realm: realm(),
                part: 0,
                parts: 2,
                bytes: vec![1],
            };
            let late = [coast_part(&[0; 4], 0, 2), wind_part(&[9; 4], 0, 2), lakes];
            let halves = [
                ArtifactIngest::CoastPart,
                ArtifactIngest::WindPart,
                ArtifactIngest::LakesPart,
            ];
            assert_eq!(late.map(|part| rx.accept(part)), halves);
            rx
        };
        let early = || {
            let mut rx = ArtifactReceiver::default();
            rx.accept(small_head([5, 6], 0));
            let half = part_of(1, 0, 2, vec![100; 3 * 34 * 34]);
            assert_eq!(rx.accept(half), ArtifactIngest::Part);
            rx
        };
        let rocky = || {
            let mut rx = ArtifactReceiver::default();
            let mut head = small_head([5, 6], 0);
            if let BulkMsg::ArtifactHead { records, .. } = &mut head {
                *records = true;
            }
            rx.accept(head);
            let width = tile_width(68, 0) as usize;
            let rows = BulkMsg::ArtifactTile {
                realm: realm(),
                face: 0,
                tx: 0,
                ty: 0,
                rows: Tile {
                    face: 0,
                    tx: 0,
                    ty: 0,
                    rows: vec![Row::default(); width * width],
                    structure: Vec::new(),
                }
                .to_bytes(),
            };
            assert_eq!(rx.accept(rows), ArtifactIngest::TileWaits);
            let half = BulkMsg::ArtifactRecordPart {
                realm: realm(),
                face: 0,
                tx: 1,
                ty: 0,
                part: 0,
                parts: 2,
                bytes: vec![1],
            };
            assert_eq!(rx.accept(half), ArtifactIngest::RecordPart);
            rx
        };
        let left = |mut rx: ArtifactReceiver| {
            let unsaid = rx.take_fine_held().len();
            let late = [rx.coasts.len(), rx.winds.len(), rx.lakes.len()];
            let tiles = [rx.fine_parts.len(), rx.plants_parts.len()];
            let rocks = [rx.waiting.len(), rx.records.len()];
            (unsaid, rx.assembling.len(), late, tiles, rocks)
        };
        let nothing = (0, 0, [0; 3], [0; 2], [0; 2]);
        assert_eq!(left(begun()), (1, 0, [1; 3], [1; 2], [0; 2]));
        assert_eq!(left(early()), (0, 1, [0; 3], [0; 2], [0; 2]));
        assert_eq!(left(rocky()), (0, 0, [0; 3], [0; 2], [1; 2]));
        for halves in [begun(), early(), rocky()] {
            let mut other = halves.clone();
            assert_eq!(other.accept(small_head([5, 7], 0)), ArtifactIngest::Head);
            let mut forgotten = halves;
            forgotten.forget(realm());
            assert_eq!([left(other), left(forgotten)], [nothing; 2]);
        }
    }

    /// ★ G-COAST-KEEPS (F8-15d, the third reader's point 5; written before its run): A COAST THAT BRINGS NO FAR SHARES TAKES
    /// NONE AWAY.
    ///
    /// **Example.** A new build changes the form of the climate's record. The home planet's computer starts, and it states the
    /// shoreline alone until the climate is computed again, some eight minutes later. The pilots over the planet keep the far
    /// country's colours that they have.
    ///
    /// 1. The same shoreline alone moves nothing. Neither does the same shoreline with far shares that this client cannot
    ///    read, and those are counted.
    /// 2. Newer far shares take the place of the ones that are held.
    /// 3. Another shoreline is another ground's: it leaves no older far shares behind.
    ///
    /// PREDICTED on the text before the cure: FAILS at 1 (the far shares go).
    #[test]
    fn g_coast_keeps_a_coast_with_no_far_shares_takes_none_away() {
        let digest = [5, 6];
        let lattice = vd_terrain::home::home_moon().macro_lattice();
        let lattice = lattice.expect("a lattice");
        let mask = vec![0u8; vd_terrain::artifact::coast_bytes(6 * 68 * 68)];
        let coast = |shares: Vec<u8>| coast_part(&[mask.clone(), shares].concat(), 0, 1);
        let whole = ArtifactIngest::ArtifactWhole {
            realm: realm(),
            digest,
        };
        let held = |rx: &ArtifactReceiver| rx.book().get(realm()).cloned().expect("a cache");
        let mut rx = two_levels();
        let first = coast(even_shares(digest, &lattice, 1_024));
        assert_eq!(rx.accept(first), whole);
        let before = held(&rx);
        // 1.
        let none = [Vec::new(), vec![9; 3]].map(|shares| rx.accept(coast(shares)));
        assert_eq!(none, [ArtifactIngest::Duplicate; 2]);
        assert_eq!(held(&rx), before);
        let counted = (rx.counters.far_shares, rx.counters.far_refused);
        assert_eq!(counted, (1, 1));
        // 2.
        let newer = coast(even_shares(digest, &lattice, 2_048));
        assert_eq!(rx.accept(newer), whole);
        let after = held(&rx);
        assert!(after.far_shares().is_some() & (after.far_shares() != before.far_shares()));
        // 3.
        let shore = vec![0b0100_0000; vd_terrain::artifact::coast_bytes(6 * 68 * 68)];
        assert_eq!(rx.accept(coast_part(&shore, 0, 1)), whole);
        assert_eq!(held(&rx).far_shares(), None);
    }

    /// ★ G-WIND-UNREAD (F8-15d, the third reader's point 6; written before its run): A CLIMATE RECORD THAT THIS CLIENT CANNOT
    /// READ HOLDS NO GROUND BACK.
    ///
    /// **Example.** A player's client was built a week before the form of the climate's record changed. The home planet's head
    /// announces the record, and its 44 parts come. The player gets the ground, the far lakes and every later word, and
    /// sees a clear sky until the client is updated.
    ///
    /// 1. With the record's last part the ground is whole, and the client says so. So it is when the head comes again.
    /// 2. A record that the client can read comes behind it, in any count of parts: it is taken.
    /// 3. A record that it cannot read moves nothing then.
    ///
    /// PREDICTED on the text before the cure: FAILS at 1 (the record is refused, and the ground is never whole).
    #[test]
    fn g_wind_unread_a_record_of_another_form_holds_no_ground_back() {
        let digest = [5, 6];
        let whole = ArtifactIngest::ArtifactWhole {
            realm: realm(),
            digest,
        };
        let held = |rx: &ArtifactReceiver| rx.book().get(realm()).cloned().expect("a cache");
        let head = || late_head(digest, 0, 2);
        let mut rx = ArtifactReceiver::default();
        rx.accept(head());
        rx.accept(part_of(1, 0, 1, vec![100; 6 * 34 * 34]));
        rx.accept(part_of(2, 0, 1, vec![100; 6 * 17 * 17]));
        // 1.
        let parts = [0, 1].map(|part| rx.accept(wind_part(&[9; 4], part, 2)));
        assert_eq!(parts, [ArtifactIngest::WindPart, whole]);
        assert_eq!((rx.counters.shape, held(&rx).wind()), (1, None));
        let again = ArtifactIngest::HeldHead {
            realm: realm(),
            digest,
        };
        assert_eq!(rx.accept(head()), again);
        // 2.
        let record = even_wind(400).to_bytes();
        let parts = [0, 1, 2].map(|part| rx.accept(wind_part(&record, part, 3)));
        assert_eq!(parts[2], whole);
        let before = held(&rx);
        assert_eq!(before.wind().map(|wind| wind.speed_cms[0]), Some(400));
        // 3.
        assert_eq!(rx.accept(wind_part(&[9; 4], 0, 1)), ArtifactIngest::Shape);
        assert_eq!(held(&rx), before);
    }

    /// The far lakes' list of a lake under the nodes 10 and 11 of the first face, its surface at `level_m`, in `parts` parts.
    fn a_lake_at(level_m: i16, parts: usize) -> Vec<BulkMsg> {
        let row = |node: u32| vd_terrain::fine::far::FarNode {
            node,
            share: 255,
            level_m,
            floor_m: level_m - 30,
            dry_m: vd_terrain::artifact::DRY_M,
        };
        let record = vd_terrain::fine::far::encode_far_nodes(&[row(10), row(11)]);
        let cut = record.chunks(record.len().div_ceil(parts));
        assert_eq!(cut.len(), parts);
        let part = |(part, bytes): (usize, &[u8])| BulkMsg::ArtifactLakes {
            realm: realm(),
            part: part as u32,
            parts: parts as u32,
            bytes: bytes.to_vec(),
        };
        cut.enumerate().map(part).collect()
    }

    /// ★ G-FAR-AGAIN: A NEWER FAR RECORD TAKES THE PLACE OF THE LAST ONE (F8-15d, ruling PH83). The realm's computer finds the
    /// lower spill of a lake some minutes after it began, and says its far record again, with the lake 40 m lower.
    ///
    /// 1. The client then holds what a client holds that got the newer record alone, level by level and block by block, and the
    ///    epoch went up, so the far pieces are built again.
    /// 2. The same record again is a duplicate: no epoch, nothing is built again.
    /// 3. Where a newer record comes in the middle of another one, no record is made of both.
    /// 4. The last part alone, after a whole record, is a duplicate and waits for nothing.
    ///
    /// PREDICTED on the text before: FAILS at 1, because a client that held one list refused every other.
    #[test]
    fn g_far_again_a_newer_far_record_takes_the_place_of_the_last_one() {
        let takes = |rx: &mut ArtifactReceiver, parts: Vec<BulkMsg>| -> Vec<ArtifactIngest> {
            parts.into_iter().map(|part| rx.accept(part)).collect()
        };
        let far_of = |rx: &ArtifactReceiver| {
            let book = rx.book();
            let cache = book.get(realm()).expect("a cache");
            let level = |k| cache.level(k).expect("a level").clone();
            let node = cache.far_node(10).expect("the lake's row");
            (
                (level(1), level(2), node, cache.far_block(1, 5)),
                cache.epoch,
            )
        };
        let whole = [ArtifactIngest::LakesPart, ArtifactIngest::LakesWhole];
        let mut only_the_newer = two_levels();
        assert_eq!(takes(&mut only_the_newer, a_lake_at(20, 2)), whole);
        let mut rx = two_levels();
        assert_eq!(takes(&mut rx, a_lake_at(60, 2)), whole);
        let (first, epoch) = far_of(&rx);
        assert_eq!((first.0.z_m[5], first.0.water_m[5]), (30, 60));
        // (1)
        assert_eq!(takes(&mut rx, a_lake_at(20, 2)), whole);
        let (second, epoch_2) = far_of(&rx);
        assert_eq!((second.0.z_m[5], second.0.water_m[5]), (-10, 20));
        assert_eq!(second, far_of(&only_the_newer).0);
        assert_eq!(epoch_2, epoch + 1);
        // (2)
        let again = takes(&mut rx, a_lake_at(20, 2));
        assert_eq!(
            again,
            [ArtifactIngest::LakesPart, ArtifactIngest::Duplicate]
        );
        assert_eq!(far_of(&rx), (second.clone(), epoch_2));
        // (3)
        let mut parts = a_lake_at(60, 2);
        parts.truncate(1);
        parts.extend(a_lake_at(20, 2));
        let mixed = takes(&mut rx, parts);
        let part = ArtifactIngest::LakesPart;
        assert_eq!(mixed, [part.clone(), part, ArtifactIngest::Duplicate]);
        assert_eq!(far_of(&rx), (second.clone(), epoch_2));
        // (4)
        let alone = a_lake_at(60, 2).split_off(1);
        assert_eq!(takes(&mut rx, alone), [ArtifactIngest::Duplicate]);
        assert!(rx.lakes.is_empty(), "nothing waits");
        assert_eq!(far_of(&rx), (second, epoch_2));
    }

    fn head_of(artifact: &Artifact) -> BulkMsg {
        // ★ NO COAST MASK ON THIS HEAD (2026-09-22): the tests around it weigh the pyramid's own
        // path, and a head that announces no part has none to wait for. The mask's own statements
        // state a head of one or two parts and ship them.
        head_with_coast_parts(artifact, 0)
    }

    /// The moon's head, announcing its mask in `coast_parts` parts.
    fn head_with_coast_parts(artifact: &Artifact, coast_parts: u32) -> BulkMsg {
        head_with_parts(artifact, coast_parts, 0)
    }

    /// The moon's head, announcing its mask in `coast_parts` parts and its climate record in `wind_parts`.
    fn head_with_parts(artifact: &Artifact, coast_parts: u32, wind_parts: u32) -> BulkMsg {
        BulkMsg::ArtifactHead {
            realm: realm(),
            world_tag: 9,
            version: artifact.version,
            edge: artifact.edge,
            digest: artifact.digest(),
            tiles_per_edge: artifact.tiles_per_edge(),
            levels: artifact.pyramid.len() as u32,
            sea_m: artifact.sea_m,
            coast_parts,
            low_m: drawn_of(artifact).0,
            high_m: drawn_of(artifact).1,
            wind_parts,
            records: false,
        }
    }

    /// The same head, announcing the moon's mask: one part (27 744 nodes are 3 468 bytes).
    fn head_with_coast(artifact: &Artifact) -> BulkMsg {
        head_with_coast_parts(artifact, 1)
    }

    /// One coast part of the moon's mask, whole.
    fn coast_of(artifact: &Artifact) -> BulkMsg {
        BulkMsg::ArtifactCoast {
            realm: realm(),
            part: 0,
            parts: 1,
            bits: artifact.coast.clone(),
        }
    }

    fn part_of(level: u32, part: u32, parts: u32, z_m: Vec<i16>) -> BulkMsg {
        BulkMsg::ArtifactPyramid {
            realm: realm(),
            level,
            part,
            parts,
            z_m,
            water_m: vec![],
        }
    }

    /// ★ THE COAST MASK AT THE CLIENT (2026-09-22, ruling W10). Six statements, each of which
    /// could fail:
    ///
    /// 1. a coast part for a realm with no head is refused, and a part whose count is not the
    ///    head's, or past the count, or twice, is refused by shape or as a duplicate;
    /// 2. a mask whose whole is not one bit per fine node is refused by SHAPE, never kept;
    /// 3. the parts assemble into the artifact's own mask, bit for bit;
    /// 4. a level assembled BEFORE the mask is REBUILT with it, and the level's own reader then
    ///    answers the row's side;
    /// 5. a level assembled AFTER the mask takes it at assembly;
    /// 6. the cache is not whole until the mask is here, and the epoch bumps when it lands;
    /// 7. ★ a far chunk WAITS for the mask (review finding 2 of plan step 2): a level held without
    ///    it is no chunk's field and no rung's field, and the same level is both once it lands.
    ///
    /// **Example.** A pilot in orbit holds the moon's two levels; its mask lands last, both levels
    /// take it, and the globe she draws has the shoreline her boots will stand on — and nothing
    /// of the globe was drawn from a level that had no shoreline at all.
    #[test]
    fn the_coast_mask_assembles_rebuilds_the_levels_and_refuses_a_wrong_shape() {
        let (_moon, lattice, artifact) = moon();
        let far = ChunkKey {
            face: Face::PosX,
            rung: 13,
            x: 0,
            y: 0,
            z: 0,
        };
        let mut rx = ArtifactReceiver::default();
        // (1) no head yet.
        assert_eq!(rx.accept(coast_of(&artifact)), ArtifactIngest::NoHead);
        rx.accept(head_with_coast(&artifact));
        // The first level lands BEFORE the mask.
        assert_eq!(
            rx.accept(part_of(1, 0, 1, artifact.pyramid[0].clone())),
            ArtifactIngest::LevelWhole
        );
        let book = rx.book();
        let cache = book.get(realm()).expect("a cache");
        assert!(!cache.coast_held(), "the mask is not here yet");
        assert!(!cache.whole(), "a cache without its mask is not whole");
        assert_eq!(cache.level(1).expect("level 1").coast, None);
        // (7) the level is held, and still no chunk and no rung reads it.
        assert_eq!(format!("{:?}", cache.field_for(&lattice, far)), "Waiting");
        assert!(cache.field_at_rung(&lattice, 13).is_none());
        let epoch = cache.epoch;
        // (1) the shapes refused: a count the head did not announce, a part past the count.
        let bad = |part: u32, parts: u32, bits: Vec<u8>| BulkMsg::ArtifactCoast {
            realm: realm(),
            part,
            parts,
            bits,
        };
        assert_eq!(rx.accept(bad(0, 2, vec![0])), ArtifactIngest::Shape);
        assert_eq!(rx.accept(bad(1, 1, vec![0])), ArtifactIngest::Shape);
        assert_eq!(rx.accept(bad(0, 0, vec![0])), ArtifactIngest::Shape);
        // (2) a mask of the wrong size is refused by shape and nothing is kept.
        assert_eq!(rx.accept(bad(0, 1, vec![0; 7])), ArtifactIngest::Shape);
        assert!(!rx.book().get(realm()).expect("a cache").coast_held());
        // (3) (4) (6) the real mask lands: the level held is rebuilt and the cache is whole.
        assert_eq!(
            rx.accept(coast_of(&artifact)),
            ArtifactIngest::CoastWhole,
            "level 2 is still owed, so the artifact is not whole yet"
        );
        let book = rx.book();
        let cache = book.get(realm()).expect("a cache");
        assert!(cache.coast_held());
        assert_eq!(
            cache.coast().map(|m| m.to_vec()),
            Some(artifact.coast.clone())
        );
        assert!(cache.epoch > epoch, "the epoch bumps when the mask lands");
        let level_1 = cache.level(1).expect("level 1");
        assert_eq!(
            level_1.coast.as_deref().map(<[u8]>::to_vec),
            Some(artifact.coast.clone())
        );
        // (7) with the mask here, the far chunk builds from the level and the rung reads it.
        assert_eq!(
            format!("{:?}", cache.field_for(&lattice, far)),
            "Ready(level 1)"
        );
        assert_eq!(
            cache.field_at_rung(&lattice, 13).expect("level 1").level(),
            1
        );
        // The level's own reader now answers the row's side for a fine node.
        let node = (0..artifact.rows.len() as u32)
            .find(|&n| artifact.water_side(n) == Some(vd_terrain::artifact::Side::Sea))
            .unwrap_or(0);
        assert_eq!(level_1.water_side(node), artifact.water_side(node));
        // A second part of the same mask is a duplicate.
        assert_eq!(rx.accept(coast_of(&artifact)), ArtifactIngest::Duplicate);
        assert!(!cache.whole(), "level 2 is still owed");
        // (5) the level assembled AFTER the mask takes it at assembly, and finishes the artifact.
        // The LAST PYRAMID part says so here; the other order — the last COAST part finishing it —
        // is `ArtifactWhole`, which the statement below drives.
        assert_eq!(
            rx.accept(part_of(2, 0, 1, artifact.pyramid[1].clone())),
            ArtifactIngest::PyramidWhole {
                realm: realm(),
                digest: artifact.digest(),
            }
        );
        let book = rx.book();
        let cache = book.get(realm()).expect("a cache");
        assert!(cache.whole());
        assert_eq!(
            cache
                .level(2)
                .expect("level 2")
                .coast
                .as_deref()
                .map(<[u8]>::to_vec),
            Some(artifact.coast.clone())
        );
        assert_eq!(rx.counters.coast_parts, 1);
        assert_eq!(rx.counters.coasts_whole, 1);
        // A head at ANOTHER digest starts the realm over: the mask goes with it.
        let mut moved = artifact.clone();
        moved.sea_m += 1;
        rx.accept(head_with_coast(&moved));
        assert!(!rx.book().get(realm()).expect("a cache").coast_held());
        // ★ THE OTHER ORDER: the pyramid lands first and the LAST COAST PART finishes the
        // artifact, so the client states it holds the realm then and not before — the gateway
        // stops serving on that word, so it must wait for the mask.
        let mut other = ArtifactReceiver::default();
        other.accept(head_with_coast(&artifact));
        other.accept(part_of(1, 0, 1, artifact.pyramid[0].clone()));
        assert_eq!(
            other.accept(part_of(2, 0, 1, artifact.pyramid[1].clone())),
            ArtifactIngest::LevelWhole,
            "every level is here and the mask is not: nothing is stated yet"
        );
        assert_eq!(
            other.accept(coast_of(&artifact)),
            ArtifactIngest::ArtifactWhole {
                realm: realm(),
                digest: artifact.digest(),
            }
        );
        assert!(other.book().get(realm()).expect("a cache").whole());
        // And forgetting the realm drops the parts still assembling.
        rx.forget(realm());
        assert!(rx.book().get(realm()).is_none());
    }

    /// ★ A MASK IN TWO PARTS (2026-09-28): the first part waits for the second, the same part again
    /// is a duplicate, and the second part finishes the mask, whose bits are the two parts in
    /// order.
    ///
    /// **Example.** The gateway paces the home planet's mask in 68 parts; a pilot's client holds
    /// the first 67 apart, drops a part the gateway sent twice, and takes the mask whole only when
    /// the last one lands.
    #[test]
    fn a_mask_in_two_parts_waits_for_both_and_drops_a_part_sent_twice() {
        let (_moon, _lattice, artifact) = moon();
        let half = artifact.coast.len() / 2;
        let part = |part: u32, bits: &[u8]| BulkMsg::ArtifactCoast {
            realm: realm(),
            part,
            parts: 2,
            bits: bits.to_vec(),
        };
        let mut rx = ArtifactReceiver::default();
        rx.accept(head_with_coast_parts(&artifact, 2));
        assert_eq!(
            rx.accept(part(0, &artifact.coast[..half])),
            ArtifactIngest::CoastPart
        );
        assert_eq!(
            rx.accept(part(0, &artifact.coast[..half])),
            ArtifactIngest::Duplicate
        );
        assert!(!rx.book().get(realm()).expect("a cache").coast_held());
        assert_eq!(
            rx.accept(part(1, &artifact.coast[half..])),
            ArtifactIngest::CoastWhole
        );
        let book = rx.book();
        let cache = book.get(realm()).expect("a cache");
        assert_eq!(
            cache.coast().map(|m| m.to_vec()),
            Some(artifact.coast.clone())
        );
        assert_eq!(rx.counters.coast_parts, 2);
        assert_eq!(rx.counters.coasts_whole, 1);
    }

    /// ★ THE FAR SHARES AFTER THE MASK (ruling B247 item 3): the coast stream holds the mask, then the far record on parts
    /// of its own; the cache holds the mask as before and the far shares beside it. A record of another digest, or bytes
    /// that are no record, are left aside (counted) and the mask is still held; a stream shorter than the mask is refused.
    #[test]
    fn the_far_shares_ride_the_coast_stream_after_the_mask() {
        let (_moon, lattice, artifact) = moon();
        let draw = |_n: u32| {
            Some(vd_terrain::far_shares::NodeShares {
                land: true,
                exposure: 1_024,
                ..Default::default()
            })
        };
        let record = |digest: [u64; 2]| {
            vd_terrain::far_shares::FarShares::make(digest, 3, &lattice, &draw, 1)
                .to_bytes()
                .expect("codes")
        };
        let stream = |tail: &[u8]| {
            let mut bits = artifact.coast.clone();
            bits.extend_from_slice(tail);
            BulkMsg::ArtifactCoast {
                realm: realm(),
                part: 0,
                parts: 1,
                bits,
            }
        };
        let mut rx = ArtifactReceiver::default();
        rx.accept(head_with_coast_parts(&artifact, 1));
        assert_eq!(
            rx.accept(stream(&record(artifact.digest()))),
            ArtifactIngest::CoastWhole
        );
        let book = rx.book();
        let cache = book.get(realm()).expect("a cache");
        assert_eq!(
            cache.coast().map(|m| m.to_vec()),
            Some(artifact.coast.clone())
        );
        let far = cache.far_shares().expect("the far shares");
        assert_eq!(far.digest, artifact.digest());
        assert_eq!(
            far.cell(2, vd_seed::bend::Face::ALL[0], 0, 0)
                .map(|c| c[vd_terrain::far_shares::EXPOSURE]),
            Some(64)
        );
        assert_eq!((rx.counters.far_shares, rx.counters.far_refused), (1, 0));
        for tail in [record([9, 9]), vec![1, 2, 3]] {
            let mut rx = ArtifactReceiver::default();
            rx.accept(head_with_coast_parts(&artifact, 1));
            assert_eq!(rx.accept(stream(&tail)), ArtifactIngest::CoastWhole);
            let book = rx.book();
            let cache = book.get(realm()).expect("a cache");
            assert!(cache.coast_held());
            assert!(cache.far_shares().is_none());
            assert_eq!((rx.counters.far_shares, rx.counters.far_refused), (0, 1));
        }
        let mut rx = ArtifactReceiver::default();
        rx.accept(head_with_coast_parts(&artifact, 1));
        assert_eq!(
            rx.accept(BulkMsg::ArtifactCoast {
                realm: realm(),
                part: 0,
                parts: 1,
                bits: artifact.coast[1..].to_vec(),
            }),
            ArtifactIngest::Shape
        );
    }

    /// The moon's far shares, every node of one exposure: another exposure is another record.
    fn far_shares_of(artifact: &Artifact, lattice: &MacroLattice, exposure: u16) -> Vec<u8> {
        even_shares(artifact.digest(), lattice, exposure)
    }

    /// The same of the ground `digest`.
    fn even_shares(digest: [u64; 2], lattice: &MacroLattice, exposure: u16) -> Vec<u8> {
        let draw = |_n: u32| {
            Some(vd_terrain::far_shares::NodeShares {
                land: true,
                exposure,
                ..Default::default()
            })
        };
        vd_terrain::far_shares::FarShares::make(digest, 3, lattice, &draw, 1)
            .to_bytes()
            .expect("codes")
    }

    /// Part `part` of `parts` of a coast stream, cut into equal lengths (the last one shorter).
    fn coast_part(stream: &[u8], part: u32, parts: u32) -> BulkMsg {
        let cut = stream.len().div_ceil(parts as usize);
        BulkMsg::ArtifactCoast {
            realm: realm(),
            part,
            parts,
            bits: stream[part as usize * cut..((part as usize + 1) * cut).min(stream.len())]
                .to_vec(),
        }
    }

    /// ★ THE FAR SHARES LAND LATE (2026-12-22): the coast's stream comes again under the head held, longer by the far shares,
    /// in a count the head did not announce. The mask is the same, so the levels stay as they stand; the shares are taken
    /// and the late number counts them; a stream started over begins at its first part; the same stream again, whole, is a
    /// duplicate that moves nothing. A stream whose mask is another replaces the mask in every level.
    ///
    /// **Example.** A pilot takes a planet the minute its artifact is solved; the shard folds its far shares half a minute
    /// later, and the far country shows its forests without a new login.
    #[test]
    fn a_late_coast_stream_brings_the_far_shares_and_leaves_the_levels() {
        let (_moon, lattice, artifact) = moon();
        let mut rx = ArtifactReceiver::default();
        rx.accept(head_with_coast(&artifact));
        rx.accept(part_of(1, 0, 1, artifact.pyramid[0].clone()));
        rx.accept(part_of(2, 0, 1, artifact.pyramid[1].clone()));
        rx.accept(coast_of(&artifact));
        let whole = ArtifactIngest::ArtifactWhole {
            realm: realm(),
            digest: artifact.digest(),
        };
        let before = rx.book().get(realm()).cloned().expect("a cache");
        assert!(before.whole());
        assert_eq!(before.stamp(), (artifact.digest(), 0));
        let stream = [
            artifact.coast.clone(),
            far_shares_of(&artifact, &lattice, 1_024),
        ]
        .concat();
        // The second part, then the first: a late stream starts over at its first part, so the second goes again.
        for (part, answer) in [
            (1, ArtifactIngest::CoastPart),
            (1, ArtifactIngest::Duplicate),
            (0, ArtifactIngest::CoastPart),
            (1, whole),
        ] {
            assert_eq!(rx.accept(coast_part(&stream, part, 2)), answer);
        }
        let after = rx.book().get(realm()).cloned().expect("a cache");
        assert_eq!(after.stamp(), (artifact.digest(), 1));
        assert_eq!(after.epoch, before.epoch + 1);
        assert!(before.far_shares().is_none() & after.far_shares().is_some());
        assert!(
            Arc::ptr_eq(
                before.level(1).expect("level 1"),
                after.level(1).expect("level 1")
            ),
            "the same mask: the level stands"
        );
        // The same stream again, whole: nothing moves.
        assert_eq!(
            rx.accept(coast_part(&stream, 0, 1)),
            ArtifactIngest::Duplicate
        );
        assert_eq!(rx.book().get(realm()), Some(&after));
        // Another mask: every level takes it.
        let mut turned = artifact.coast.clone();
        turned[0] ^= 1;
        assert_eq!(rx.accept(coast_part(&turned, 0, 1)), whole);
        let book = rx.book();
        let cache = book.get(realm()).expect("a cache");
        assert_eq!(cache.late, 2);
        assert!(cache.far_shares().is_none(), "the stream held no shares");
        assert_eq!(
            cache.level(2).expect("level 2").coast.as_deref(),
            Some(&turned[..])
        );
    }

    /// Part `part` of `parts` of a climate record, cut into equal lengths (the last one shorter).
    fn wind_part(record: &[u8], part: u32, parts: u32) -> BulkMsg {
        let cut = record.len().div_ceil(parts as usize);
        BulkMsg::ArtifactWind {
            realm: realm(),
            part,
            parts,
            bytes: record[part as usize * cut..((part as usize + 1) * cut).min(record.len())]
                .to_vec(),
        }
    }

    /// ★ THE CLIMATE RECORD, AT FIRST AND LATE (ruling B109; 2026-12-22): a head that announces the record's parts is whole
    /// only with them, and its record counts as no late one; under a head that announced none, or once a record is held, a
    /// record comes in any count, starts over at its first part, replaces what is held and is counted; the record held is a
    /// duplicate; a part for no head, past its count or of a count not announced is refused, and so is a record the
    /// generator does not read.
    ///
    /// **Example.** The home planet's artifact reaches a pilot 40 s before its climate is computed: she sees no cloud; the
    /// record's parts land under the same head, and her sky fills.
    #[test]
    fn the_climate_record_lands_with_the_artifact_or_after_it() {
        let (_moon, _lattice, artifact) = moon();
        let whole = ArtifactIngest::ArtifactWhole {
            realm: realm(),
            digest: artifact.digest(),
        };
        let record = even_wind(400).to_bytes();
        let mut rx = ArtifactReceiver::default();
        assert_eq!(rx.accept(wind_part(&record, 0, 1)), ArtifactIngest::NoHead);
        // Announced in two parts: refused in another count, whole with both, and no late one.
        rx.accept(head_with_parts(&artifact, 0, 2));
        assert_eq!(rx.accept(wind_part(&record, 0, 1)), ArtifactIngest::Shape);
        assert_eq!(
            rx.accept(BulkMsg::ArtifactWind {
                realm: realm(),
                part: 2,
                parts: 2,
                bytes: vec![1],
            }),
            ArtifactIngest::Shape
        );
        assert_eq!(
            rx.accept(wind_part(&record, 0, 2)),
            ArtifactIngest::WindPart
        );
        assert_eq!(
            rx.accept(wind_part(&record, 0, 2)),
            ArtifactIngest::Duplicate
        );
        assert_eq!(
            rx.accept(wind_part(&record, 1, 2)),
            ArtifactIngest::WindWhole,
            "the levels are still owed"
        );
        assert_eq!(rx.book().get(realm()).expect("a cache").late, 0);
        // A head that announced none: the record lands late, in three parts, started over once.
        let mut rx = ArtifactReceiver::default();
        rx.accept(head_of(&artifact));
        rx.accept(part_of(1, 0, 1, artifact.pyramid[0].clone()));
        rx.accept(part_of(2, 0, 1, artifact.pyramid[1].clone()));
        assert!(rx.book().get(realm()).expect("a cache").whole());
        for (part, answer) in [
            (2, ArtifactIngest::WindPart),
            (0, ArtifactIngest::WindPart),
            (1, ArtifactIngest::WindPart),
            (2, whole),
        ] {
            assert_eq!(rx.accept(wind_part(&record, part, 3)), answer);
        }
        let held = rx.book().get(realm()).cloned().expect("a cache");
        assert_eq!(held.stamp(), (artifact.digest(), 1));
        assert_eq!(held.wind().map(|w| w.speed_cms[0]), Some(400));
        // The record held, and bytes the generator does not read: nothing moves.
        assert_eq!(
            rx.accept(wind_part(&record, 0, 1)),
            ArtifactIngest::Duplicate
        );
        assert_eq!(rx.accept(wind_part(&[9; 3], 0, 1)), ArtifactIngest::Shape);
        assert_eq!(rx.book().get(realm()), Some(&held));
        // Another record replaces it.
        assert_eq!(
            rx.accept(wind_part(&even_wind(500).to_bytes(), 0, 1)),
            whole
        );
        let book = rx.book();
        let cache = book.get(realm()).expect("a cache");
        assert_eq!((cache.late, cache.epoch), (2, held.epoch + 1));
        assert_eq!(cache.wind().map(|w| w.speed_cms[0]), Some(500));
    }

    /// ★ A NEW HEAD DROPS THE PARTS STILL ASSEMBLING, of every group: a coast, a climate record or a far lake list never
    /// mixes two artifacts' parts. Example: the home planet is solved again while half its climate record is at a client;
    /// the new head's record starts from nothing.
    #[test]
    fn a_new_head_drops_the_parts_of_the_old_ones_records() {
        let (_moon, _lattice, artifact) = moon();
        let mut moved = artifact.clone();
        moved.sea_m += 1;
        let lakes = |part: u32| BulkMsg::ArtifactLakes {
            realm: realm(),
            part,
            parts: 2,
            bytes: vec![part as u8],
        };
        let halves = |part: u32| {
            [
                coast_part(&artifact.coast, part, 2),
                wind_part(&even_wind(400).to_bytes(), part, 2),
                lakes(part),
            ]
        };
        let waits = [
            ArtifactIngest::CoastPart,
            ArtifactIngest::WindPart,
            ArtifactIngest::LakesPart,
        ];
        let mut rx = ArtifactReceiver::default();
        rx.accept(head_of(&artifact));
        assert_eq!(halves(0).map(|m| rx.accept(m)), waits);
        rx.accept(head_of(&moved));
        assert_eq!(halves(1).map(|m| rx.accept(m)), waits);
    }

    /// ★ THE WATER WORDS' SHAPE (2026-09-21): a part whose water words are neither none nor one
    /// per height is refused, and a level whose parts assemble to water words of another count
    /// than its heights is refused too — never a level with a word for some nodes and not others.
    #[test]
    fn a_part_or_a_level_whose_water_words_do_not_match_its_heights_is_refused() {
        let mut rx = ArtifactReceiver::default();
        // A head of a tiny lattice: edge 2, one level of 6 · 1² words.
        rx.accept(BulkMsg::ArtifactHead {
            realm: realm(),
            world_tag: 9,
            version: 3,
            edge: 2,
            digest: [1, 2],
            tiles_per_edge: 1,
            levels: 1,
            sea_m: vd_terrain::artifact::DRY_M,
            coast_parts: 0,
            low_m: 0,
            high_m: 0,
            wind_parts: 0,
            records: false,
        });
        let wrong = BulkMsg::ArtifactPyramid {
            realm: realm(),
            level: 1,
            part: 0,
            parts: 1,
            z_m: vec![1, 2, 3, 4, 5, 6],
            water_m: vec![7, 8],
        };
        assert_eq!(rx.accept(wrong), ArtifactIngest::Shape);
        // Two parts: the first carries water words, the second none — the level's count is off.
        let first = BulkMsg::ArtifactPyramid {
            realm: realm(),
            level: 1,
            part: 0,
            parts: 2,
            z_m: vec![1, 2, 3],
            water_m: vec![7, 8, 9],
        };
        let second = BulkMsg::ArtifactPyramid {
            realm: realm(),
            level: 1,
            part: 1,
            parts: 2,
            z_m: vec![4, 5, 6],
            water_m: vec![],
        };
        assert_eq!(rx.accept(first), ArtifactIngest::Part);
        assert_eq!(rx.accept(second), ArtifactIngest::Shape);
        assert_eq!(rx.counters.shape, 2);
        assert_eq!(rx.book().get(realm()).expect("a head").levels_held(), 0);
    }

    /// The moon's artifact with a rock record on every tile: each node one formation of three metres under its row.
    fn recorded_moon() -> Artifact {
        use vd_terrain::structure::{Formation, NodeColumn, encode_tile};
        let (_, _, mut artifact) = moon();
        let per = artifact.tiles_per_edge();
        let mut blocks = Vec::new();
        for face in Face::ALL {
            for ty in 0..per {
                for tx in 0..per {
                    let z: Vec<i16> = artifact
                        .tile(face, tx, ty)
                        .rows
                        .iter()
                        .map(|r| r.z_m)
                        .collect();
                    let columns: Vec<NodeColumn> = z
                        .iter()
                        .map(|&z| NodeColumn {
                            base_m: i32::from(z) - 3,
                            formations: vec![Formation {
                                thick_m: 3,
                                age: 7,
                                first: 2,
                                setting: 0,
                                share: 40,
                                evap: 0,
                            }],
                            belt: None,
                        })
                        .collect();
                    let (w, h) = (
                        tile_width(artifact.edge, tx) as usize,
                        tile_width(artifact.edge, ty) as usize,
                    );
                    blocks.push(encode_tile(&columns, &z, w, h).expect("codes"));
                }
            }
        }
        artifact.structure = blocks;
        artifact
    }

    /// A head of `artifact` that states its tiles' records follow (ruling B263).
    fn head_with_records(artifact: &Artifact) -> BulkMsg {
        let mut head = head_of(artifact);
        if let BulkMsg::ArtifactHead { records, .. } = &mut head {
            *records = true;
        }
        head
    }

    /// The tile's rows alone, as the shard ships them to a world with the record.
    fn rows_of(artifact: &Artifact, face: Face, tx: u32, ty: u32) -> BulkMsg {
        BulkMsg::ArtifactTile {
            realm: realm(),
            face: face.index(),
            tx,
            ty,
            rows: Tile {
                structure: Vec::new(),
                ..artifact.tile(face, tx, ty)
            }
            .to_bytes(),
        }
    }

    /// Part `part` of `parts` of the tile's record, the record cut in `parts` equal pieces.
    fn record_part(
        artifact: &Artifact,
        (face, tx, ty): (Face, u32, u32),
        part: u32,
        parts: u32,
    ) -> BulkMsg {
        let block = artifact.tile(face, tx, ty).structure;
        let size = block.len().div_ceil(parts as usize);
        BulkMsg::ArtifactRecordPart {
            realm: realm(),
            face: face.index(),
            tx,
            ty,
            part,
            parts,
            bytes: block
                .chunks(size)
                .nth(part as usize)
                .unwrap_or_default()
                .to_vec(),
        }
    }

    /// ★ A TILE OF A WORLD WITH THE RECORD IS HELD ONLY WITH ITS WHOLE RECORD (ruling B263): its rows wait for its parts
    /// and its parts for its rows, in either order, and the held tile reads its record back; a tile and its parts before
    /// the head land with the head; a part of a held tile is a duplicate; a part past its count, a count past the bound,
    /// another cut of an assembling record and a joined record that is not the record's form are refused by shape; a new
    /// head of another digest drops the old world's parts, and a forget the realm's.
    #[test]
    fn a_tile_of_a_world_with_the_record_is_held_only_with_its_whole_record() {
        let artifact = recorded_moon();
        let holds = |rx: &ArtifactReceiver, face: Face, tx: u32, ty: u32| {
            rx.book()
                .get(realm())
                .is_some_and(|c| c.tiles().holds(face.index(), tx, ty))
        };
        let mut rx = ArtifactReceiver::default();
        assert_eq!(
            rx.accept(head_with_records(&artifact)),
            ArtifactIngest::Head
        );
        // Rows first: they wait; the parts out of order; the second one holds the tile with its record.
        assert_eq!(
            rx.accept(rows_of(&artifact, Face::PosX, 0, 0)),
            ArtifactIngest::TileWaits
        );
        assert!(!holds(&rx, Face::PosX, 0, 0));
        let a = (Face::PosX, 0, 0);
        assert_eq!(
            rx.accept(record_part(&artifact, a, 1, 2)),
            ArtifactIngest::RecordPart
        );
        assert_eq!(
            rx.accept(record_part(&artifact, a, 1, 2)),
            ArtifactIngest::Duplicate
        );
        assert_eq!(
            rx.accept(record_part(&artifact, a, 0, 2)),
            ArtifactIngest::Tile
        );
        assert!(holds(&rx, Face::PosX, 0, 0));
        let book = rx.book();
        let cache = book.get(realm()).expect("a cache");
        assert_eq!(
            cache
                .tiles()
                .record(Face::PosX.index(), 0, 0)
                .map(|(_, columns)| columns.len()),
            Some((tile_width(artifact.edge, 0) * tile_width(artifact.edge, 0)) as usize),
            "the held tile reads its record"
        );
        assert_eq!(
            rx.accept(record_part(&artifact, a, 0, 2)),
            ArtifactIngest::Duplicate
        );
        // Parts first, then the rows.
        let b = (Face::PosY, 1, 0);
        assert_eq!(
            rx.accept(record_part(&artifact, b, 0, 1)),
            ArtifactIngest::RecordPart
        );
        assert_eq!(
            rx.accept(rows_of(&artifact, Face::PosY, 1, 0)),
            ArtifactIngest::Tile
        );
        // Refusals by shape.
        let c = (Face::PosZ, 0, 1);
        assert_eq!(
            rx.accept(record_part(&artifact, c, 2, 2)),
            ArtifactIngest::Shape
        );
        assert_eq!(
            rx.accept(record_part(&artifact, c, 0, MAX_RECORD_PARTS + 1)),
            ArtifactIngest::Shape
        );
        assert_eq!(
            rx.accept(record_part(&artifact, c, 0, 2)),
            ArtifactIngest::RecordPart
        );
        assert_eq!(
            rx.accept(record_part(&artifact, c, 0, 3)),
            ArtifactIngest::Shape
        );
        let junk = BulkMsg::ArtifactRecordPart {
            realm: realm(),
            face: Face::NegZ.index(),
            tx: 0,
            ty: 0,
            part: 0,
            parts: 1,
            bytes: vec![0xEE, 1, 2],
        };
        assert_eq!(rx.accept(junk), ArtifactIngest::Shape);
        assert_eq!(rx.counters.record_parts, 3);
        assert_eq!(rx.counters.tiles_waiting, 1);
        // Before the head: the rows park, the parts assemble, the head lands both.
        let mut early = ArtifactReceiver::default();
        assert_eq!(
            early.accept(rows_of(&artifact, Face::PosX, 0, 0)),
            ArtifactIngest::Parked
        );
        assert_eq!(
            early.accept(record_part(&artifact, a, 0, 1)),
            ArtifactIngest::RecordPart
        );
        assert_eq!(
            early.accept(head_with_records(&artifact)),
            ArtifactIngest::Head
        );
        assert!(holds(&early, Face::PosX, 0, 0));
        // A new world drops the old one's parts: the rows then wait again.
        let mut renewed = ArtifactReceiver::default();
        renewed.accept(head_with_records(&artifact));
        assert_eq!(
            renewed.accept(record_part(&artifact, a, 0, 1)),
            ArtifactIngest::RecordPart
        );
        let mut other = head_with_records(&artifact);
        if let BulkMsg::ArtifactHead { digest, .. } = &mut other {
            digest[0] ^= 1;
        }
        assert_eq!(renewed.accept(other), ArtifactIngest::Head);
        assert_eq!(
            renewed.accept(rows_of(&artifact, Face::PosX, 0, 0)),
            ArtifactIngest::TileWaits
        );
        renewed.forget(realm());
        assert!(renewed.records.is_empty() && renewed.waiting.is_empty());
        // A world without the record: the rows alone are the tile.
        let mut plain = ArtifactReceiver::default();
        plain.accept(head_of(&artifact));
        assert_eq!(
            plain.accept(rows_of(&artifact, Face::PosX, 0, 0)),
            ArtifactIngest::Tile
        );
    }

    fn tile_of(artifact: &Artifact, face: Face, tx: u32, ty: u32) -> BulkMsg {
        BulkMsg::ArtifactTile {
            realm: realm(),
            face: face.index(),
            tx,
            ty,
            rows: artifact.tile(face, tx, ty).to_bytes(),
        }
    }

    /// ★ THE MOON'S ARTIFACT RECEIVED: a part before the head is refused; the head opens the cache;
    /// level 2 in one part is whole at once, level 1 in two parts is whole on the second, and the
    /// second completion states the pyramid whole with the digest; a duplicate part and a duplicate
    /// head change nothing; a level past the head, a part past its count, a wrong part count and a
    /// level of the wrong length are refused by shape; a tile lands and reads back through the
    /// cache; a tile past the lattice or of the wrong length is refused; a chunk manifest is not an
    /// artifact; the book is shared copy-on-write so an older pointer keeps what it saw; a new head
    /// with another digest starts over; a forget drops the realm.
    #[test]
    fn the_moons_artifact_is_received_part_by_part() {
        let (_moon, lattice, artifact) = moon();
        let mut rx = ArtifactReceiver::default();
        assert_eq!(rx.accept(part_of(1, 0, 1, vec![])), ArtifactIngest::NoHead);
        // A tile before the head is PARKED and lands with the head; a torn one parked lands as a
        // shape refusal then; the bound drops the oldest.
        assert_eq!(
            rx.accept(tile_of(&artifact, Face::PosX, 1, 0)),
            ArtifactIngest::Parked
        );
        assert_eq!(
            rx.accept(BulkMsg::ArtifactTile {
                realm: realm(),
                face: 0,
                tx: 1,
                ty: 1,
                rows: vec![1, 2, 3],
            }),
            ArtifactIngest::Parked
        );
        for _ in 0..PARKED_TILES_MAX {
            assert_eq!(
                rx.accept(tile_of(&artifact, Face::PosX, 1, 1)),
                ArtifactIngest::Parked
            );
        }
        assert_eq!(rx.counters.parked_dropped, 2);
        assert_eq!(rx.accept(head_of(&artifact)), ArtifactIngest::Head);
        assert_eq!(rx.book().get(realm()).expect("held").tiles().len(), 1);
        assert!(rx.parked.is_empty());
        assert_eq!(rx.accept(head_of(&artifact)), ArtifactIngest::SameHead);
        let before = rx.book();
        let cache = rx.book().get(realm()).copied_head();
        assert_eq!(cache.levels, 2);
        assert_eq!(cache.edge, 68);
        assert_eq!(cache.sea(), None, "the airless moon states no sea");
        let wet = ArtifactHead {
            sea_m: -40,
            ..cache
        };
        assert_eq!(wet.sea(), Some(-40));
        // Level 2 whole in one part (6 · 17² = 1 734 words).
        let l2 = artifact.pyramid[1].clone();
        assert_eq!(l2.len(), 1_734);
        assert_eq!(
            rx.accept(part_of(2, 0, 1, l2.clone())),
            ArtifactIngest::LevelWhole
        );
        assert_eq!(rx.accept(part_of(2, 0, 1, l2)), ArtifactIngest::Duplicate);
        // Shapes refused.
        assert_eq!(rx.accept(part_of(3, 0, 1, vec![0])), ArtifactIngest::Shape);
        assert_eq!(rx.accept(part_of(0, 0, 1, vec![0])), ArtifactIngest::Shape);
        assert_eq!(rx.accept(part_of(1, 2, 2, vec![0])), ArtifactIngest::Shape);
        assert_eq!(rx.accept(part_of(1, 0, 0, vec![0])), ArtifactIngest::Shape);
        // Level 1 in two parts (6 · 34² = 6 936 words): the first is kept, a second copy of it is
        // a duplicate, a part with another count is a shape error, the second completes it.
        let l1 = artifact.pyramid[0].clone();
        assert_eq!(l1.len(), 6_936);
        let (a, b) = l1.split_at(4_000);
        assert_eq!(
            rx.accept(part_of(1, 0, 2, a.to_vec())),
            ArtifactIngest::Part
        );
        assert_eq!(
            rx.accept(part_of(1, 0, 2, a.to_vec())),
            ArtifactIngest::Duplicate
        );
        assert_eq!(
            rx.accept(part_of(1, 1, 3, b.to_vec())),
            ArtifactIngest::Shape
        );
        assert_eq!(
            rx.accept(part_of(1, 1, 2, b.to_vec())),
            ArtifactIngest::PyramidWhole {
                realm: realm(),
                digest: artifact.digest()
            }
        );
        let cache = rx.book().get(realm()).cloned().expect("a cache");
        assert!(cache.whole());
        assert_eq!(cache.levels_held(), 2);
        assert_eq!(cache.level(1).expect("level 1").z_m, artifact.pyramid[0]);
        assert_eq!(cache.level(2).expect("level 2").z_m, artifact.pyramid[1]);
        assert_eq!(cache.level(0), None);
        assert_eq!(cache.level(3), None);
        // The older pointer saw no level (copy-on-write).
        assert_eq!(before.get(realm()).expect("held").levels_held(), 0);
        // A rung-13 chunk reads level 1 and a rung-15 chunk level 2, ready; a rung-0 chunk reads
        // the tiles, waiting.
        let key = |rung: u8| ChunkKey {
            face: Face::PosX,
            rung,
            x: 0,
            y: 0,
            z: 0,
        };
        assert_eq!(
            format!("{:?}", cache.field_for(&lattice, key(13))),
            "Ready(level 1)"
        );
        assert_eq!(
            format!("{:?}", cache.field_for(&lattice, key(15))),
            "Ready(level 2)"
        );
        assert_eq!(
            format!("{:?}", cache.field_for(&lattice, key(0))),
            "Waiting"
        );
        assert_eq!(
            cache.field_at_rung(&lattice, 0).expect("the tiles").level(),
            0
        );
        assert_eq!(
            cache.field_at_rung(&lattice, 13).expect("level 1").level(),
            1
        );
        assert_eq!(
            cache.field_at_rung(&lattice, 15).expect("level 2").level(),
            2
        );
        // A level of the wrong length is refused by shape, and the level stays absent.
        let mut short = ArtifactReceiver::default();
        assert_eq!(short.accept(head_of(&artifact)), ArtifactIngest::Head);
        assert_eq!(
            short.accept(part_of(2, 0, 1, vec![0; 100])),
            ArtifactIngest::Shape
        );
        assert!(
            short
                .book()
                .get(realm())
                .expect("held")
                .field_at_rung(&lattice, 13)
                .is_none()
        );
        // The tiles: one lands and reads back; the same one again is a duplicate; a tile past the
        // lattice, a face past six, and rows of the wrong length are shape errors.
        let epoch = cache.epoch;
        assert_eq!(
            rx.accept(tile_of(&artifact, Face::PosX, 0, 0)),
            ArtifactIngest::Tile
        );
        assert_eq!(
            rx.accept(tile_of(&artifact, Face::PosX, 0, 0)),
            ArtifactIngest::Duplicate
        );
        let cache = rx.book().get(realm()).cloned().expect("a cache");
        assert_eq!(cache.epoch, epoch + 1);
        assert_eq!(cache.tiles().len(), 2);
        let node = lattice.index(Face::PosX, 3, 3);
        assert_eq!(cache.tiles().z_m(node), artifact.z_m(node));
        let bad_tile = |face: u8, tx: u32, ty: u32, rows: Vec<u8>| BulkMsg::ArtifactTile {
            realm: realm(),
            face,
            tx,
            ty,
            rows,
        };
        assert_eq!(rx.accept(bad_tile(0, 2, 0, vec![])), ArtifactIngest::Shape);
        assert_eq!(rx.accept(bad_tile(0, 0, 2, vec![])), ArtifactIngest::Shape);
        assert_eq!(rx.accept(bad_tile(6, 0, 0, vec![])), ArtifactIngest::Shape);
        assert_eq!(
            rx.accept(bad_tile(0, 0, 0, vec![0; 5])),
            ArtifactIngest::Shape
        );
        assert_eq!(
            rx.accept(bad_tile(
                0,
                0,
                0,
                vec![0; vd_terrain::artifact::ROW_BYTES * 3]
            )),
            ArtifactIngest::Shape
        );
        // ★ A ROW OF NINE BYTES IS REFUSED (slice 8d step 2): the row grew to ten when the rock map
        // landed, and a whole tile of the OLD row is exactly what an older shard would ship. Nine
        // and ten share no common multiple under a tile's own count, so the length test alone
        // catches it and the client keeps the coarser rung standing.
        let want = (tile_width(artifact.edge, 0) * tile_width(artifact.edge, 0)) as usize;
        assert_eq!(vd_terrain::artifact::ROW_BYTES, 10);
        assert_eq!(
            rx.accept(bad_tile(1, 0, 0, vec![0; want * 9])),
            ArtifactIngest::Shape
        );
        // ★ Bytes past the rows that are no rock record's block (S2) are refused too.
        assert_eq!(
            rx.accept(bad_tile(1, 0, 0, vec![0; want * 10 + 1])),
            ArtifactIngest::Shape
        );
        // The same tile at the row's real width is taken.
        assert_eq!(
            rx.accept(bad_tile(1, 0, 0, vec![0; want * 10])),
            ArtifactIngest::Tile
        );
        // A chunk over that tile alone is ready now.
        let mid = ChunkKey {
            face: Face::PosX,
            rung: 0,
            x: 4_000,
            y: 4_000,
            z: 0,
        };
        assert_eq!(
            format!("{:?}", cache.field_for(&lattice, mid)),
            "Ready(level 0)"
        );
        // Not an artifact.
        assert_eq!(
            rx.accept(BulkMsg::ChunkManifest {
                realm: realm(),
                coarse: vd_core::grid::ChunkCoord {
                    body: realm(),
                    face: vd_core::grid::Face::PosY,
                    rung: vd_core::grid::Rung::new(3).expect("rung 3"),
                    x: 0,
                    y: 0,
                    z: 0,
                },
                digests: vec![],
            }),
            ArtifactIngest::NotArtifact
        );
        assert_eq!(
            rx.counters,
            ArtifactCounters {
                heads: 1,
                parts: 3,
                levels_whole: 2,
                pyramids_whole: 1,
                // Three: the two the moon's own tiles gave, and the ten-byte tile the row-width
                // refusal above takes after refusing its nine-byte twin (slice 8d step 2).
                tiles: 3,
                parked: PARKED_TILES_MAX as u64 + 2,
                parked_dropped: 2,
                no_head: 1,
                shape: 12,
                duplicates: PARKED_TILES_MAX as u64 - 1 + 4,
                not_artifact: 1,
                // This statement ships no mask: its head announces none (`head_of`).
                coast_parts: 0,
                coasts_whole: 0,
                // Nor a wind: its head announces none.
                wind_parts: 0,
                winds_whole: 0,
                // Nor far shares (ruling B247 item 3): they ride the coast's stream.
                far_shares: 0,
                far_refused: 0,
                // No fine part rides this statement.
                fine_parts: 0,
                plants_parts: 0,
                plants_pieces: 0,
                fine_tiles: 0,
                fine_parked: 0,
                // Nor a rock record's part (ruling B263): this head states none.
                record_parts: 0,
                tiles_waiting: 0,
                records_dropped: 0,
            }
        );
        // A new head with another digest starts the realm over — with a part still assembling,
        // which it drops (on a fresh receiver, whose level 2 is not whole).
        let mut fresh = ArtifactReceiver::default();
        assert_eq!(fresh.accept(head_of(&artifact)), ArtifactIngest::Head);
        assert_eq!(
            fresh.accept(part_of(2, 0, 2, artifact.pyramid[1][..800].to_vec())),
            ArtifactIngest::Part
        );
        let head_with =
            |realm: RealmId, edge: u32, levels: u32, digest: [u64; 2]| BulkMsg::ArtifactHead {
                realm,
                world_tag: 9,
                version: artifact.version,
                edge,
                digest,
                tiles_per_edge: artifact.tiles_per_edge(),
                levels,
                sea_m: artifact.sea_m,
                coast_parts: 0,
                low_m: 0,
                high_m: 0,
                wind_parts: 0,
                records: false,
            };
        let mut other_digest = artifact.digest();
        other_digest[0] ^= 1;
        assert_eq!(
            fresh.accept(head_with(realm(), 68, 2, other_digest)),
            ArtifactIngest::Head
        );
        assert!(fresh.assembling.is_empty(), "the head dropped the part");
        assert_eq!(
            rx.accept(head_with(realm(), 68, 2, other_digest)),
            ArtifactIngest::Head
        );
        assert_eq!(rx.book().get(realm()).expect("held").levels_held(), 0);
        assert!(rx.book().get(realm()).expect("held").tiles().is_empty());
        // Before any level is here a coarse chunk WAITS for its level.
        assert_eq!(
            format!(
                "{:?}",
                rx.book()
                    .get(realm())
                    .expect("held")
                    .field_for(&lattice, key(13))
            ),
            "Waiting"
        );
        // A head of no edge or too many levels is refused.
        assert_eq!(
            rx.accept(head_with(RealmId::Planet(42), 0, 2, artifact.digest())),
            ArtifactIngest::Shape
        );
        assert_eq!(
            rx.accept(head_with(RealmId::Planet(42), 68, 12, artifact.digest())),
            ArtifactIngest::Shape
        );
        // A head whose levels the edge does not halve to: the level's part is refused by shape
        // once whole (68 does not halve three times).
        assert_eq!(
            rx.accept(head_with(RealmId::Planet(43), 68, 3, artifact.digest())),
            ArtifactIngest::Head
        );
        assert_eq!(
            rx.accept(BulkMsg::ArtifactPyramid {
                realm: RealmId::Planet(43),
                level: 3,
                part: 0,
                parts: 1,
                z_m: vec![0; 6 * 8 * 8],
                water_m: vec![],
            }),
            ArtifactIngest::Shape
        );
        rx.forget(RealmId::Planet(43));
        assert_eq!(rx.book().len(), 1);
        assert_eq!(rx.book().realms().count(), 1);
        // The forget, with a part assembling: both go.
        assert_eq!(
            rx.accept(part_of(2, 0, 2, artifact.pyramid[1][..800].to_vec())),
            ArtifactIngest::Part
        );
        rx.forget(realm());
        assert!(rx.assembling.is_empty());
        rx.forget(realm());
        assert!(rx.book().is_empty());
        assert_eq!(rx.book().get(realm()), None);
        assert_eq!(TILE_EDGE, 64);
    }

    /// ★ A REALM SERVED AGAIN STATES NEW EPOCHS: its first life's head and changes, then a forget and the same head again —
    /// the second life's epochs lie past every epoch of the first, so an epoch of a digest names one content.
    #[test]
    fn a_realm_served_again_never_states_an_epoch_of_its_first_life() {
        let realm = RealmId::Planet(44);
        let first =
            crate::surface::tests::tiny_cache(realm, 0, Some(crate::surface::tests::six_blocks()));
        let again = crate::surface::tests::tiny_cache(realm, 0, None);
        assert_eq!(first.head, again.head);
        assert!(
            again.epoch > first.epoch,
            "{} after {}",
            again.epoch,
            first.epoch
        );
        assert!(again.epoch - first.epoch >= EPOCHS_A_CACHE - 1);
    }

    trait CopiedHead {
        fn copied_head(self) -> ArtifactHead;
    }

    impl CopiedHead for Option<&ArtifactCache> {
        fn copied_head(self) -> ArtifactHead {
            self.expect("a cache").head
        }
    }
}
