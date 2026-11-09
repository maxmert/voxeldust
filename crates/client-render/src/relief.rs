//! ★ THE GROUND'S RELIEF NEAR THE EYE — ITS DRAWING (the near-eye relief design
//! `docs/investigation/2026-11-03/near_eye_displacement_design.md` §3 (b2), §4, §5; step R2; rulings B178 Q12, B180 item 3).
//! Look only (SL10: the shape the player stands on is the server's); its law and its base are `vd_client::relief`.
//!
//! **What it holds.** The base mesh of every rung-0 piece the workers built (`ChunkReady::base`); per COLUMN of rung-0
//! pieces near the eye a BASE MAP (`vd_client::relief::base_map`, built on its own thread from the column's and its eight
//! neighbours' base meshes) in one of [`SLOTS`] slots of ONE storage buffer; each frame the column's NODES
//! (`vd_client::relief::select`, by the law of the materials it draws) as records in the same buffer, and a pool of node
//! entities — the shared 33² grid, placed like the column's reference piece, its `MeshTag` the record's index.
//!
//! **The buffer** (`vec4` words; `ladder_fade.wesl`'s `RELIEF_*` constants, stated by `detail.rs`' shader test):
//! - the header: the CPU's render pixel (radians), the deepest hollow (metres, rung 0's sink under the relief), the drawn
//!   reach (metres: the relief stands inside it, rung 0 sinks inside it), the node count;
//! - [`MAX_NODES`] records of two words: the node's corner in its piece's cells, its cells, its level; its base slot,
//!   its detail slot;
//! - each slot's column grid, `GRID²` points of two words (`[point at the reference radius, 0]`, `[unit radial, 0]`,
//!   relative to the reference piece's origin);
//! - each slot's base map, `SIDE²` heights over the reference radius (metres), four a word.
//!
//! **The drawn reach** is the farthest any wanted column's law reaches, pulled in to the nearest column whose base map is
//! not ready (the design §5.3's readiness; R2a: no slew yet), so rung 0 sinks only where the relief stands.

use crossbeam_channel::{Receiver, Sender, unbounded as channel};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use bevy::camera::primitives::Aabb;
use bevy::prelude::*;
use bevy::render::render_resource::{Buffer, BufferDescriptor, BufferUsages};
use bevy::render::renderer::{RenderDevice, RenderQueue};
use vd_client::relief::{
    BASE_PER_CELL, BaseMap, BaseMesh, LayerRelief, NODE_QUADS, base_map, lattice_dir, level_for,
    select,
};
use vd_core::glam::DVec3;
use vd_core::pose::RealmId;
use vd_seed::bend::Face;
use vd_terrain::chunk::{CHUNK_EDGE, ChunkKey};

/// The base-map slots held.
pub(crate) const SLOTS: u32 = 16;
/// ★ A BASE SAMPLE NO RAY MET ON A MAP THAT MET NO GROUND AT ALL (`vd_client::relief::fill_missing` stands every other
/// one under the water): the shader cuts the relief's points over it (`ladder_fade.wesl`'s `RELIEF_MISSING`).
pub(crate) const MISSING: f32 = 1.0e30;
/// The nodes a frame may draw.
pub(crate) const MAX_NODES: u32 = 4096;
/// A piece's cells along a side.
const EDGE: i32 = CHUNK_EDGE as i32;
/// A base map's samples along a side.
pub(crate) const SIDE: u32 = EDGE as u32 * BASE_PER_CELL + 1;
/// The column grid's points along a side.
pub(crate) const GRID: u32 = EDGE as u32 + 1;
/// The buffer's header, in `vec4` words.
pub(crate) const HEADER_VEC4S: u64 = 1;
/// A node record's words.
pub(crate) const NODE_VEC4S: u64 = 2;
/// A slot's column grid's words.
const GRID_VEC4S: u64 = 2 * (GRID as u64) * (GRID as u64);
/// A slot's base map's words.
const HEIGHT_VEC4S: u64 = ((SIDE as u64) * (SIDE as u64)).div_ceil(4);

/// The first word of the node records.
pub(crate) const fn nodes_at() -> u64 {
    HEADER_VEC4S
}

/// The first word of a slot's column grid.
pub(crate) const fn grid_at(slot: u32) -> u64 {
    HEADER_VEC4S + NODE_VEC4S * MAX_NODES as u64 + slot as u64 * GRID_VEC4S
}

/// The first word of a slot's base map.
pub(crate) const fn heights_at(slot: u32) -> u64 {
    grid_at(SLOTS) + slot as u64 * HEIGHT_VEC4S
}

/// A column of rung-0 pieces: its realm and its face's piece.
pub(crate) type Column = (RealmId, Face, i32, i32);

/// A base map's job: the column, its reference piece's origin, and the base meshes around it with their offsets.
struct BaseJob {
    column: Column,
    /// The ask's number (`ReliefState::asked`): a map from an older ask is never landed.
    ask: u64,
    origin: DVec3,
    n_l: u32,
    around: Vec<(i32, i32, Arc<BaseMesh>)>,
}

/// A base map, built.
struct BaseDone {
    column: Column,
    ask: u64,
    /// The reference piece's origin the map was made from.
    origin: DVec3,
    map: BaseMap,
    took_ms: f64,
}

/// A column's relief: waiting for its base map, or drawn from a slot.
enum ColumnState {
    Building,
    Ready {
        slot: u32,
        origin: [f64; 3],
        materials: u32,
        heights: Arc<Vec<f32>>,
        reference_m: f64,
    },
}

/// ★ THE RELIEF'S STATE in the main world (the terrain's).
pub(crate) struct ReliefState {
    /// Every rung-0 piece's base mesh, as the workers built it ([`ReliefState::hold_base`]).
    bases: BTreeMap<(RealmId, ChunkKey), Arc<BaseMesh>>,
    /// Every drawn rung-0 piece's detail slot ([`ReliefState::set_detail_slot`]).
    detail_slots: BTreeMap<(RealmId, ChunkKey), u32>,
    /// ★ THE STALE COLUMNS (2026-11-04): a column whose map was made before one of its pieces or its neighbours' was built
    /// again, landed or released — asked again, its old map drawn until the new one lands in its slot. MEASURED before: a
    /// map was made once from whatever pieces a login held then, so the relief stood on an older ground and the eye read
    /// its height under it at one walker login in three (683 nodes against 58).
    stale: BTreeSet<Column>,
    /// Each column's ask in flight, by its number; the next number.
    asked: BTreeMap<Column, u64>,
    asks: u64,
    /// Each ground layer's relief and real size (the sidecar's), by layer.
    layers: Vec<(Option<LayerRelief>, f64)>,
    /// Each kind's layer (`vd_client::ground_lattice::kind_layers`).
    material_layers: [Option<u32>; vd_client::ground_lattice::KINDS],
    columns: BTreeMap<Column, ColumnState>,
    /// Each ready column's grid, held on the CPU for its nodes' bounds.
    grids: BTreeMap<Column, Arc<Vec<[f32; 6]>>>,
    slots: Vec<Option<Column>>,
    jobs: Sender<BaseJob>,
    done: Receiver<BaseDone>,
    buffer: Option<Buffer>,
    pool: Vec<Entity>,
    mesh: Option<Handle<Mesh>>,
    /// The render pixel the selection reads (radians): the main camera's, written each frame.
    pub(crate) pixel_rad: f64,
    /// The base maps built since the start and their milliseconds.
    pub(crate) built: (u64, f64),
    /// The nodes drawn last frame.
    pub(crate) drawn: u32,
    /// Frames since the start (the log's beat).
    frames: u64,
    /// ★ THE RELIEF'S CHANGES (the placement's still test, `terrain::place_chunks`): bumped whenever a pool entity takes a
    /// new origin or the drawn count changes, so a still picture places its new nodes.
    pub(crate) changes: u64,
    /// Each pool entity's origin last frame (its node's piece).
    placed_origins: Vec<[f64; 3]>,
}

impl Default for ReliefState {
    fn default() -> ReliefState {
        let (jobs, todo) = channel::<BaseJob>();
        let (out, done) = channel::<BaseDone>();
        std::thread::Builder::new()
            .name("vd relief base maps".into())
            .spawn(move || {
                while let Ok(job) = todo.recv() {
                    let started = std::time::Instant::now();
                    let (face, x, y) = (job.column.1, job.column.2, job.column.3);
                    let around: Vec<(i32, i32, &BaseMesh)> = job
                        .around
                        .iter()
                        .map(|(dx, dy, m)| (*dx, *dy, &**m))
                        .collect();
                    let map = base_map(
                        &around,
                        &|a, b| lattice_dir(face, job.n_l, (x, y), EDGE, (a, b)),
                        job.origin,
                        EDGE,
                    );
                    let took_ms = started.elapsed().as_secs_f64() * 1e3;
                    if out
                        .send(BaseDone {
                            column: job.column,
                            ask: job.ask,
                            origin: job.origin,
                            map,
                            took_ms,
                        })
                        .is_err()
                    {
                        break;
                    }
                }
            })
            .expect("the relief's thread starts");
        ReliefState {
            bases: BTreeMap::new(),
            detail_slots: BTreeMap::new(),
            stale: BTreeSet::new(),
            asked: BTreeMap::new(),
            asks: 0,
            layers: Vec::new(),
            material_layers: [None; vd_client::ground_lattice::KINDS],
            columns: BTreeMap::new(),
            grids: BTreeMap::new(),
            slots: vec![None; SLOTS as usize],
            jobs,
            done,
            buffer: None,
            pool: Vec::new(),
            mesh: None,
            pixel_rad: vd_client::ladder_view::reference_pixel_rad(),
            built: (0, 0.0),
            drawn: 0,
            frames: 0,
            changes: 0,
            placed_origins: Vec::new(),
        }
    }
}

/// What a frame's relief needs from the terrain: the realm's body, its eye in the body's frame and its material.
pub(crate) struct ReliefFrame<'a> {
    pub(crate) realm: RealmId,
    pub(crate) body: &'a vd_terrain::BodyDefinition,
    pub(crate) eye: [f64; 3],
    pub(crate) material: Handle<crate::GroundMaterial>,
}

impl ReliefState {
    /// The ground layers' reliefs and sizes (the sidecar's), and each material's layer.
    pub(crate) fn set_layers(&mut self, layers: &[vd_client::ground_lattice::Layer]) {
        self.layers = layers
            .iter()
            .map(|l| (l.relief.clone(), l.real_size_m))
            .collect();
        self.material_layers = vd_client::ground_lattice::kind_layers(layers);
    }

    /// A rung-0 piece's base mesh, held while the piece is: its column and the columns around it go stale (their maps read
    /// the pieces around them).
    pub(crate) fn hold_base(&mut self, realm: RealmId, key: ChunkKey, base: Arc<BaseMesh>) {
        self.bases.insert((realm, key), base);
        self.stale_around(realm, key);
    }

    /// A rung-0 piece released: its base mesh and detail slot gone, its column and the columns around it stale.
    pub(crate) fn release(&mut self, realm: RealmId, key: ChunkKey) {
        let held = self.bases.remove(&(realm, key)).is_some();
        if (self.detail_slots.remove(&(realm, key)).is_some()) | held {
            self.stale_around(realm, key);
        }
    }

    /// A drawn rung-0 piece's detail slot (none for a piece drawn without its map): a change makes its column stale.
    pub(crate) fn set_detail_slot(&mut self, realm: RealmId, key: ChunkKey, slot: Option<u32>) {
        let before = match slot {
            Some(slot) => self.detail_slots.insert((realm, key), slot),
            None => self.detail_slots.remove(&(realm, key)),
        };
        if before != slot {
            self.stale_around(realm, key);
        }
    }

    /// The held columns a piece's map is read by — its own and the eight around it — marked stale.
    fn stale_around(&mut self, realm: RealmId, key: ChunkKey) {
        for (dx, dy) in (-1..=1).flat_map(|dx| (-1..=1).map(move |dy| (dx, dy))) {
            let column = (realm, key.face, key.x + dx, key.y + dy);
            if self.columns.contains_key(&column) {
                self.stale.insert(column);
            }
        }
    }

    /// The buffer every ground material binds (created once, zeroed).
    pub(crate) fn buffer(&mut self, device: &RenderDevice) -> Buffer {
        if let Some(b) = &self.buffer {
            return b.clone();
        }
        let buffer = device.create_buffer(&BufferDescriptor {
            label: Some("vd relief"),
            size: 16 * heights_at(SLOTS),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.buffer = Some(buffer.clone());
        buffer
    }

    /// The layers a column's materials draw, each with its real size.
    fn column_layers(&self, materials: u32) -> Vec<(&LayerRelief, f64)> {
        (0..vd_client::ground_lattice::KINDS)
            .filter(|m| materials & (1 << m) != 0)
            .filter_map(|m| self.material_layers[m])
            .collect::<BTreeSet<u32>>()
            .into_iter()
            .filter_map(|l| {
                let (r, size) = self.layers.get(l as usize)?;
                r.as_ref().map(|r| (r, *size))
            })
            .collect()
    }

    /// A column's materials: every one of its pieces' bases'.
    fn column_materials(&self, realm: RealmId, face: Face, x: i32, y: i32) -> u32 {
        self.bases
            .range((realm, low_key(face, x, y))..=(realm, high_key(face, x, y)))
            .fold(0, |m, (_, b)| m | b.materials)
    }

    /// ★ ONE FRAME: the base maps landed into their slots, the columns near the eye wanted, the drawn reach, the nodes
    /// selected and written, the pool's entities placed. Nothing for a frame with no realm under the eye but the header
    /// (the render pixel and `star_disc_rad`, the star's angular diameter the textures' own shadow reads, B187).
    pub(crate) fn update(
        &mut self,
        frame: Option<ReliefFrame>,
        star_disc_rad: f64,
        commands: &mut Commands,
        meshes: &mut Assets<Mesh>,
        (device, queue): (&RenderDevice, &RenderQueue),
    ) {
        let buffer = self.buffer(device);
        // 1. The base maps that landed.
        while let Ok(done) = self.done.try_recv() {
            self.built.0 += 1;
            self.built.1 += done.took_ms;
            self.land(done, queue, &buffer);
        }
        let Some(frame) = frame else {
            write_header(queue, &buffer, [self.pixel_rad, 0.0, 0.0, star_disc_rad]);
            self.hide_from(commands, 0);
            return;
        };
        let theta = self.pixel_rad;
        let eye = DVec3::from_array(frame.eye);
        let n_l = frame.body.ladder().cells_per_edge(0);
        // 2. The columns of the realm's rung-0 pieces, each with its nearest distance and its law's reach.
        let mut near: BTreeMap<(Face, i32, i32), (f64, f64)> = BTreeMap::new();
        for ((realm, key), base) in &self.bases {
            if *realm != frame.realm {
                continue;
            }
            let d = (base.origin() - eye).length() - PIECE_HALF_DIAGONAL_M;
            let e = near.entry((key.face, key.x, key.y)).or_insert((d, 0.0));
            e.0 = e.0.min(d);
        }
        for ((face, x, y), (_, reach)) in &mut near {
            let materials = self.column_materials(frame.realm, *face, *x, *y);
            *reach = self
                .column_layers(materials)
                .iter()
                .map(|(l, _)| l.reach_m(theta))
                .fold(0.0, f64::max);
        }
        let law = near
            .values()
            .filter(|(d, r)| d < r)
            .map(|(_, r)| *r)
            .fold(0.0, f64::max);
        // 3. Every column inside the law's reach wants its base map; a column not ready pulls the drawn reach in.
        let mut drawn_reach = law;
        let mut wanted: BTreeSet<Column> = BTreeSet::new();
        for ((face, x, y), (d, _)) in &near {
            if *d >= law {
                continue;
            }
            let column = (frame.realm, *face, *x, *y);
            wanted.insert(column);
            let ready = matches!(self.columns.get(&column), Some(ColumnState::Ready { .. }));
            if !ready {
                drawn_reach = drawn_reach.min(d.max(0.0));
            }
            // A column with no ask in flight is asked when it has no map or its map is stale; a stale column that holds no
            // drawn piece any more gives its slot back (asked afresh once one lands).
            let due = !self.columns.contains_key(&column) || self.stale.contains(&column);
            if due && !self.asked.contains_key(&column) {
                self.stale.remove(&column);
                if !self.ask(column, n_l) && ready {
                    self.forget(column);
                }
            }
        }
        // Columns no longer wanted give their slots back.
        let gone: Vec<Column> = self
            .columns
            .keys()
            .filter(|c| !wanted.contains(*c))
            .copied()
            .collect();
        for c in gone {
            self.forget(c);
        }
        // 4. THE EYE'S HEIGHT over the drawn ground, from the ready column it stands over (its base map at the eye's point);
        // nought where no ready column holds it (more nodes, never fewer). One height for every column — a column's own
        // reference radius is its key's middle cell, tens of metres off the ground (MEASURED: no node drawn at two stands).
        let eye_height = wanted
            .iter()
            .find_map(|column| {
                let Some(ColumnState::Ready {
                    heights,
                    reference_m,
                    ..
                }) = self.columns.get(column)
                else {
                    return None;
                };
                let (_, face, x, y) = *column;
                let at = eye_in_piece(eye, face, n_l, (x, y));
                let inside = |l: f64| (0.0..f64::from(EDGE)).contains(&l);
                (inside(at.0) && inside(at.1))
                    .then(|| sample(heights, at))
                    .flatten()
                    .map(|h| eye.length() - (reference_m + h))
            })
            .unwrap_or(0.0)
            .max(0.0);
        // 5. The nodes of every ready column, inside the drawn reach.
        let mut records: Vec<[f32; 8]> = Vec::new();
        let mut placed: Vec<([f64; 3], Aabb)> = Vec::new();
        let mut hollow = 0.0f64;
        for column in &wanted {
            let Some(ColumnState::Ready {
                slot,
                origin,
                materials,
                heights,
                reference_m,
                ..
            }) = self.columns.get(column)
            else {
                continue;
            };
            // The slot and the map's origin set the texture's phase together: no node while no drawn piece at that origin
            // holds one (the column is stale then, and asked again).
            let Some(detail_slot) = self.slot_at(column, *origin) else {
                continue;
            };
            let layers = self.column_layers(*materials);
            hollow = layers
                .iter()
                .map(|(l, _)| l.amplitude_m * l.height_mean)
                .fold(hollow, f64::max);
            let (_, face, x, y) = *column;
            let eye_cells = eye_in_piece(eye, face, n_l, (x, y));
            let level_at = |d: f64| {
                (d < drawn_reach).then(|| {
                    let spacing = layers
                        .iter()
                        .map(|(l, size)| l.spacing_m(*size, theta, d))
                        .fold(f64::INFINITY, f64::min);
                    level_for(spacing, f64::from(vd_seed::ladder::cell_m(0)))
                })
            };
            let sel = select(
                [eye_cells.0, eye_cells.1],
                eye_height,
                f64::from(vd_seed::ladder::cell_m(0)),
                f64::from(EDGE),
                &level_at,
            );
            for node in sel.nodes {
                if records.len() as u32 >= MAX_NODES {
                    break;
                }
                records.push([
                    node.x as f32,
                    node.y as f32,
                    node.cells() as f32,
                    node.level as f32,
                    *slot as f32,
                    detail_slot as f32,
                    0.0,
                    0.0,
                ]);
                placed.push((
                    *origin,
                    node_bounds(node, heights, *reference_m, &self.grid_of(column)),
                ));
            }
        }
        self.drawn = records.len() as u32;
        self.frames += 1;
        if self.frames.is_multiple_of(120) {
            let ready = self
                .columns
                .values()
                .filter(|c| matches!(c, ColumnState::Ready { .. }))
                .count();
            tracing::info!(
                nodes = records.len(),
                columns_wanted = wanted.len(),
                columns_ready = ready,
                law_reach_m = law,
                drawn_reach_m = drawn_reach,
                hollow_m = hollow,
                pixel_mrad = theta * 1e3,
                bases = self.bases.len(),
                eye_height_m = eye_height,
                base_maps = self.built.0,
                base_map_ms = self.built.1 / self.built.0.max(1) as f64,
                "THE RELIEF (R2): its nodes, its columns, its reach"
            );
        }
        // 6. The header and the records.
        write_header(queue, &buffer, [theta, hollow, drawn_reach, star_disc_rad]);
        let bytes: Vec<u8> = records
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        if !bytes.is_empty() {
            queue.write_buffer(&buffer, 16 * nodes_at(), &bytes);
        }
        // 7. The pool: one entity a node.
        let mesh = self
            .mesh
            .get_or_insert_with(|| meshes.add(node_mesh()))
            .clone();
        while self.pool.len() < records.len() {
            let entity = commands
                .spawn((
                    Mesh3d(mesh.clone()),
                    MeshMaterial3d(frame.material.clone()),
                    Transform::default(),
                    // ★ ITS OWN BOUNDS (the shader places its points; the mesh's are its grid's indices).
                    bevy::camera::visibility::NoAutoAabb,
                    Visibility::Hidden,
                ))
                .id();
            self.pool.push(entity);
        }
        let origins: Vec<[f64; 3]> = placed.iter().map(|(o, _)| *o).collect();
        if origins != self.placed_origins {
            self.changes = self.changes.wrapping_add(1);
            self.placed_origins = origins;
        }
        for (i, (origin, bounds)) in placed.into_iter().enumerate() {
            commands.entity(self.pool[i]).insert((
                MeshMaterial3d(frame.material.clone()),
                crate::terrain::TerrainChunk {
                    realm: frame.realm,
                    rung: 0,
                },
                crate::terrain::ChunkOrigin(origin),
                bounds,
                bevy::mesh::MeshTag::new(i as u32),
                Visibility::Inherited,
            ));
        }
        self.hide_from(commands, records.len());
    }

    /// The pool's entities from `first` on, hidden.
    fn hide_from(&self, commands: &mut Commands, first: usize) {
        for e in self.pool.iter().skip(first) {
            commands.entity(*e).insert(Visibility::Hidden);
        }
    }

    /// The detail slot a drawn piece of the column holds now at the map's own origin; none while no such piece holds one.
    fn slot_at(&self, column: &Column, origin: [f64; 3]) -> Option<u32> {
        let (realm, face, x, y) = *column;
        self.bases
            .range((realm, low_key(face, x, y))..=(realm, high_key(face, x, y)))
            .find(|(_, b)| b.origin().to_array() == origin)
            .and_then(|((_, k), _)| self.detail_slots.get(&(realm, *k)).copied())
    }

    /// A column dropped: its slot given back, its ask and its stale mark forgotten.
    fn forget(&mut self, column: Column) {
        self.grids.remove(&column);
        self.asked.remove(&column);
        self.stale.remove(&column);
        if let Some(ColumnState::Ready { slot, .. }) = self.columns.remove(&column) {
            self.slots[slot as usize] = None;
        }
    }

    /// Ask for a column's base map: its reference piece (a drawn piece with a detail slot) and the base meshes around it.
    /// False when no drawn piece of the column holds a detail slot (nothing asked).
    fn ask(&mut self, column: Column, n_l: u32) -> bool {
        let (realm, face, x, y) = column;
        let reference = self
            .bases
            .range((realm, low_key(face, x, y))..=(realm, high_key(face, x, y)))
            .find_map(|((_, k), b)| {
                self.detail_slots
                    .get(&(realm, *k))
                    .map(|s| (*k, *s, b.origin()))
            });
        let Some((_, _, origin)) = reference else {
            return false;
        };
        let around: Vec<(i32, i32, Arc<BaseMesh>)> = (-1..=1)
            .flat_map(|dx| (-1..=1).map(move |dy| (dx, dy)))
            .flat_map(|(dx, dy)| {
                self.bases
                    .range(
                        (realm, low_key(face, x + dx, y + dy))
                            ..=(realm, high_key(face, x + dx, y + dy)),
                    )
                    .map(move |(_, b)| (dx * EDGE, dy * EDGE, Arc::clone(b)))
            })
            .collect();
        self.asks += 1;
        let ask = self.asks;
        if self
            .jobs
            .send(BaseJob {
                column,
                ask,
                origin,
                n_l,
                around,
            })
            .is_err()
        {
            return false;
        }
        self.asked.insert(column, ask);
        self.columns.entry(column).or_insert(ColumnState::Building);
        true
    }

    /// A base map landed: into its column's slot, or a free one (or none, and asked again later), its grid and heights
    /// written. A map from an ask no longer in flight is dropped.
    fn land(&mut self, done: BaseDone, queue: &RenderQueue, buffer: &Buffer) {
        if self.asked.get(&done.column) != Some(&done.ask) {
            return;
        }
        self.asked.remove(&done.column);
        let held = match self.columns.get(&done.column) {
            Some(ColumnState::Ready { slot, .. }) => Some(*slot as usize),
            _ => self.slots.iter().position(Option::is_none),
        };
        let Some(slot) = held else {
            self.forget(done.column);
            return;
        };
        let (realm, face, x, y) = done.column;
        let origin = done.origin;
        let slot = slot as u32;
        self.slots[slot as usize] = Some(done.column);
        let mut grid: Vec<u8> = Vec::with_capacity(GRID_VEC4S as usize * 16);
        for c in &done.map.columns {
            for v in [c[0], c[1], c[2], 0.0, c[3], c[4], c[5], 0.0] {
                grid.extend_from_slice(&v.to_le_bytes());
            }
        }
        queue.write_buffer(buffer, 16 * grid_at(slot), &grid);
        let mut heights: Vec<u8> = Vec::with_capacity(HEIGHT_VEC4S as usize * 16);
        for h in &done.map.heights {
            // ★ A sample no ray met on a map that met no ground at all (elsewhere it stands under the water,
            // `vd_client::relief::fill_missing`) reads [`MISSING`]: the shader cuts the relief there (`relief_base`).
            let h = if h.is_finite() { *h } else { MISSING };
            heights.extend_from_slice(&h.to_le_bytes());
        }
        queue.write_buffer(buffer, 16 * heights_at(slot), &heights);
        let materials = self.column_materials(realm, face, x, y);
        self.columns.insert(
            done.column,
            ColumnState::Ready {
                slot,
                origin: origin.to_array(),
                materials,
                heights: Arc::new(done.map.heights),
                reference_m: done.map.reference_m,
            },
        );
        self.grids.insert(done.column, Arc::new(done.map.columns));
    }

    /// A ready column's grid (empty where not held).
    fn grid_of(&self, column: &Column) -> Arc<Vec<[f32; 6]>> {
        self.grids.get(column).cloned().unwrap_or_default()
    }
}

/// ★ THE HEADER: the render pixel (radians), the deepest hollow and the drawn reach (metres), the star's angular diameter.
fn write_header(queue: &RenderQueue, buffer: &Buffer, words: [f64; 4]) {
    let header: Vec<u8> = words
        .iter()
        .flat_map(|v| (*v as f32).to_le_bytes())
        .collect();
    queue.write_buffer(buffer, 0, &header);
}

/// Half a piece's diagonal at rung 0, metres: a piece within this of the eye's sphere may hold its nearest point.
const PIECE_HALF_DIAGONAL_M: f64 = CHUNK_EDGE as f64 * std::f64::consts::FRAC_1_SQRT_2;

/// The lowest and highest key of a column (every radial key between).
fn low_key(face: Face, x: i32, y: i32) -> ChunkKey {
    ChunkKey {
        face,
        rung: 0,
        x,
        y,
        z: i32::MIN,
    }
}

fn high_key(face: Face, x: i32, y: i32) -> ChunkKey {
    ChunkKey {
        face,
        rung: 0,
        x,
        y,
        z: i32::MAX,
    }
}

/// The eye's place on a piece's lattice (cell-centre coordinates of the piece `(x, y)` on `face`).
fn eye_in_piece(eye: DVec3, face: Face, n_l: u32, (x, y): (i32, i32)) -> (f64, f64) {
    let d = eye.normalize().to_array();
    let (t, s) = vd_seed::bend::face_coords(face, d);
    let cells = |p: f64| ((vd_seed::bend::unbend(p) + 1.0) * f64::from(n_l) - 1.0) / 2.0;
    (
        cells(t) - f64::from(x * EDGE),
        cells(s) - f64::from(y * EDGE),
    )
}

/// A base map's height at a lattice point (nearest sample), where the point is on the piece.
fn sample(heights: &[f32], (a, b): (f64, f64)) -> Option<f64> {
    let per = f64::from(BASE_PER_CELL);
    let (i, j) = ((a * per).round(), (b * per).round());
    let side = f64::from(SIDE);
    ((0.0..side).contains(&i) && (0.0..side).contains(&j))
        .then(|| f64::from(heights[(j as usize) * SIDE as usize + i as usize]))
        .filter(|h| h.is_finite())
}

/// A node's bounds relative to its piece's origin: its corners' grid points at the lowest and highest base height under it,
/// grown by half a metre (the relief's swing passes F2's bound nowhere).
fn node_bounds(
    node: vd_client::relief::Node,
    heights: &[f32],
    _reference_m: f64,
    grid: &[[f32; 6]],
) -> Aabb {
    let per = BASE_PER_CELL as usize;
    let lo_cell = |v: f64| (v.max(0.0) as usize).min(EDGE as usize);
    let (x0, y0) = (lo_cell(node.x), lo_cell(node.y));
    let (x1, y1) = (
        lo_cell(node.x + node.cells()),
        lo_cell(node.y + node.cells()),
    );
    let side = SIDE as usize;
    let step = ((x1 - x0) * per / 8).max(1);
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    let mut j = y0 * per;
    while j <= y1 * per {
        let mut i = x0 * per;
        while i <= x1 * per {
            let h = heights[j.min(side - 1) * side + i.min(side - 1)];
            if h.is_finite() {
                lo = lo.min(h);
                hi = hi.max(h);
            }
            i += step;
        }
        j += step;
    }
    if !lo.is_finite() {
        (lo, hi) = (0.0, 0.0);
    }
    let g = GRID as usize;
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    for (gx, gy) in [(x0, y0), (x1, y0), (x0, y1), (x1, y1)] {
        let Some(c) = grid.get(gy.min(g - 1) * g + gx.min(g - 1)) else {
            continue;
        };
        let p = Vec3::new(c[0], c[1], c[2]);
        let r = Vec3::new(c[3], c[4], c[5]);
        for h in [lo, hi] {
            let q = p + r * h;
            min = min.min(q);
            max = max.max(q);
        }
    }
    if !min.is_finite() {
        return Aabb::from_min_max(Vec3::splat(-1.0), Vec3::splat(1.0));
    }
    Aabb::from_min_max(min - Vec3::splat(0.5), max + Vec3::splat(0.5))
}

/// ★ THE NODES' SHARED GRID: `(NODE_QUADS + 1)²` points, each its `(i, j)` in the position and the ground's attributes
/// at nought (the pipeline's vertex layout is the ground's; the vertex stage reads none of them under `RELIEF`).
fn node_mesh() -> Mesh {
    let n = NODE_QUADS + 1;
    let points: Vec<[f32; 3]> = (0..n)
        .flat_map(|j| (0..n).map(move |i| [i as f32, j as f32, 0.0]))
        .collect();
    let count = points.len();
    let mut indices: Vec<u32> = Vec::with_capacity((NODE_QUADS * NODE_QUADS * 6) as usize);
    for j in 0..NODE_QUADS {
        for i in 0..NODE_QUADS {
            let a = j * n + i;
            let (b, c, d) = (a + 1, a + n, a + n + 1);
            indices.extend_from_slice(&[a, b, d, a, d, c]);
        }
    }
    Mesh::new(
        bevy::mesh::PrimitiveTopology::TriangleList,
        bevy::asset::RenderAssetUsages::RENDER_WORLD,
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, points)
    .with_inserted_attribute(crate::ATTRIBUTE_MORPH, vec![0.0f32; count])
    .with_inserted_attribute(
        crate::ATTRIBUTE_MORPH_NORMAL,
        bevy::mesh::VertexAttributeValues::Snorm16x2(vec![[0, 0]; count]),
    )
    .with_inserted_attribute(
        crate::ATTRIBUTE_SURFACE,
        bevy::mesh::VertexAttributeValues::Unorm8x4(vec![[0, 0, 0, 0]; count]),
    )
    .with_inserted_attribute(crate::ATTRIBUTE_HEIGHT, vec![0.0f32; count])
    .with_inserted_attribute(
        crate::ATTRIBUTE_DETAIL,
        bevy::mesh::VertexAttributeValues::Uint16x4(vec![[0, 0, 0, 1]; count]),
    )
    .with_inserted_attribute(
        crate::ATTRIBUTE_OCT_NORMAL,
        bevy::mesh::VertexAttributeValues::Snorm16x2(vec![[0, 0]; count]),
    )
    .with_inserted_indices(bevy::mesh::Indices::U32(indices))
}

/// ★ THE RENDER PIXEL the relief reads (the ruling's "one render pixel", B180 item 3): the main camera's vertical field over
/// the rows it renders — its viewport's (the display's) times the reconstruction's render scale where it renders smaller.
/// The selection and BOTH shader passes read this one angle (the header's x), so the shadow pass lifts a point as the
/// picture does.
pub(crate) fn relief_pixel(
    cams: Query<(&Camera, &Projection), With<crate::FollowCam>>,
    measure: Option<Res<crate::measure::RenderMeasure>>,
    terrain: Option<ResMut<crate::terrain::Terrain>>,
) {
    let Some(mut terrain) = terrain else {
        return;
    };
    let Some((camera, Projection::Perspective(p))) = cams.iter().next() else {
        return;
    };
    let Some(size) = camera.physical_viewport_size() else {
        return;
    };
    let scale = measure
        .filter(|m| m.temporal)
        .and_then(|m| m.render_scale)
        .unwrap_or(1.0);
    let rows = f64::from(size.y) * f64::from(scale);
    if rows > 0.0 {
        terrain.relief.pixel_rad = 2.0 * f64::from((p.fov * 0.5).tan()) / rows;
    }
}

/// ★ CONTACT SHADOWS ON BY DEFAULT (the relief design's Q4, ruled "switch on, price them", B180 item 3; B186): the follow
/// camera has Bevy 0.20's screen-space contact shadows (the engine's own march, its defaults — an interim until a law sizes
/// it) and the sun its part in them — the relief's centimetres and every contact cast a shadow the shadow map's texel
/// cannot. MEASURED at the walker: +0.37 ms on the capture's render, 3.7 % of the pixels darker by over 8 levels along
/// ledges. `VD_CONTACT_SHADOWS=0` turns them off for a run; `blink` toggles the sun's part every four seconds by the band
/// clock (a pair or a price inside one login).
pub(crate) fn contact_shadows(
    mut commands: Commands,
    cams: Query<Entity, (With<crate::FollowCam>, Without<bevy::pbr::ContactShadows>)>,
    mut suns: Query<&mut DirectionalLight, With<crate::terrain::TerrainSun>>,
    terrain: Option<Res<crate::terrain::Terrain>>,
) {
    let mode = std::env::var("VD_CONTACT_SHADOWS").unwrap_or_default();
    if mode == "0" {
        return;
    }
    for cam in &cams {
        commands
            .entity(cam)
            .insert(bevy::pbr::ContactShadows::default());
    }
    let on = mode != "blink" || terrain.is_none_or(|t| (t.frame_ticks >> 12) & 1 == 0);
    for mut sun in &mut suns {
        if sun.contact_shadows_enabled != on {
            sun.contact_shadows_enabled = on;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The buffer's layout as `ladder_fade.wesl` reads it: the header, two words a record, two a grid point, four heights a
    /// word (`relief_grid_at`, `relief_heights_at`).
    #[test]
    fn the_buffer_is_laid_out_as_the_shader_reads_it() {
        assert_eq!((HEADER_VEC4S, NODE_VEC4S), (1, 2));
        assert_eq!(nodes_at(), 1);
        assert_eq!(grid_at(0), 1 + 2 * u64::from(MAX_NODES));
        assert_eq!(
            grid_at(1) - grid_at(0),
            2 * u64::from(GRID) * u64::from(GRID)
        );
        assert_eq!(heights_at(0), grid_at(SLOTS));
        assert_eq!(
            heights_at(1) - heights_at(0),
            (u64::from(SIDE) * u64::from(SIDE)).div_ceil(4)
        );
        assert_eq!((SIDE, GRID), (497, 63));
    }

    #[test]
    fn the_node_grid_is_its_points_in_order_and_two_triangles_a_quad() {
        let mesh = node_mesh();
        let n = (NODE_QUADS + 1) as usize;
        assert_eq!(mesh.count_vertices(), n * n);
        assert_eq!(
            mesh.indices().map(bevy::mesh::Indices::len),
            Some((NODE_QUADS * NODE_QUADS * 6) as usize)
        );
    }

    #[test]
    fn the_eye_on_its_piece_reads_the_face_parameter_back() {
        // The piece (3, 5) on a face of 1 024 cells: its lattice point (10.5, 20.25) back from its own radial.
        let d = lattice_dir(Face::PosZ, 1024, (3, 5), EDGE, (10.5, 20.25));
        let (a, b) = eye_in_piece(d * 6.4e6, Face::PosZ, 1024, (3, 5));
        assert!(
            (a - 10.5).abs() < 1e-6 && (b - 20.25).abs() < 1e-6,
            "{a} {b}"
        );
        // A sample reads its nearest base height, none off the piece or where no ray met the ground.
        let mut heights = vec![1.5f32; (SIDE * SIDE) as usize];
        heights[0] = f32::NAN;
        assert_eq!(sample(&heights, (10.0, 10.0)), Some(1.5));
        assert_eq!(sample(&heights, (0.0, 0.0)), None);
        assert_eq!(sample(&heights, (-5.0, 0.0)), None);
    }
}
