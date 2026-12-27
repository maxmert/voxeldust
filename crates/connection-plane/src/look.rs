//! ★ THE LOOKS, EACH ONE ONCE (the physics track's F8-15c, ruling PH83; the step 1 plan's §3.120 item 3 (b)).
//!
//! A realm's look is a bag of bytes: its outline, its surface, the digest of its ground. Its parent states a charter
//! about it in a second bag. Many windows and many sessions hold the same bag at one time. The gateway keeps each
//! distinct bag once and shares it, so two holders of one look hold one pointer, and to compare two looks costs a
//! compare of two pointers.
//!
//! **Example.** 1 000 pilots fly in 1 000 hulls of System 7. Each hull's window on the star system states the look of
//! the home planet. The gateway holds that look once, and each window and each picture points at it.
//!
//! Owns: the bags, the look as a client reads it (a realm's own look with its parent's charter), and what the gateway
//! itself reads in such a look: the digest of the ground, the air, the terrain's body. Does NOT own: which look a
//! picture shows ([`crate::scene`]) and who may state one ([`crate::gateway`]'s window lane).

use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

use vd_core::pose::RealmId;

/// One bag about a realm, held once ([`LookTable::share`]).
#[derive(Debug)]
pub struct Look {
    bag: Box<[u8]>,
    /// What the gateway reads in it, read at the first question and kept with it.
    read: OnceLock<Reading>,
}

/// What the gateway itself reads in the look of a realm.
#[derive(Debug)]
struct Reading {
    ground: Option<[u64; 2]>,
    air: bool,
    body: Option<vd_terrain::BodyDefinition>,
}

/// Two looks are one where their bytes are one: what was read in them follows from the bytes.
impl PartialEq for Look {
    fn eq(&self, other: &Look) -> bool {
        self.bag == other.bag
    }
}

impl Eq for Look {}

impl Look {
    fn of(bag: &[u8]) -> Look {
        Look {
            bag: bag.into(),
            read: OnceLock::new(),
        }
    }

    /// The bytes, as a client reads them.
    #[must_use]
    pub fn bag(&self) -> &[u8] {
        &self.bag
    }

    fn reading(&self) -> &Reading {
        self.read.get_or_init(|| Reading {
            ground: vd_core::look::artifact_of_bag(&self.bag).ok().flatten(),
            air: vd_core::look::charter_of_bag(&self.bag)
                .ok()
                .flatten()
                .is_some_and(|c| c.flags & vd_core::look::CHARTER_FLAG_HAS_AIR != 0),
            body: body_of_bag(&self.bag),
        })
    }

    /// The digest of the realm's solved ground, where the look names one.
    #[must_use]
    pub fn ground(&self) -> Option<[u64; 2]> {
        self.reading().ground
    }

    /// Whether the realm's charter states air.
    #[must_use]
    pub fn has_air(&self) -> bool {
        self.reading().air
    }

    /// The terrain's body that the look states ([`body_of_bag`]), built once for each distinct look.
    #[must_use]
    pub fn body(&self) -> Option<&vd_terrain::BodyDefinition> {
        self.reading().body.as_ref()
    }
}

/// The body a realm's look bag states, for the tile reach: its seed off the surface's frame, its
/// radius off the look, its two charter words. `None` for a realm that states no surface, no
/// charter, or a surface that is not a PLANET's — a star states its surface in its own
/// star-centred frame — and such a realm draws no tiles.
#[must_use]
pub fn body_of_bag(bag: &[u8]) -> Option<vd_terrain::BodyDefinition> {
    let surface = vd_core::look::surface_of(bag).ok().flatten()?;
    let charter = vd_core::look::charter_of_bag(bag).ok().flatten()?;
    let RealmId::Planet(seed) = surface.frame.realm() else {
        return None;
    };
    let radius_m = vd_core::look::look_of(bag).ok()?.finite_extent();
    vd_terrain::BodyDefinition::from_seed(
        seed,
        radius_m,
        vd_terrain::BodyFacts::new(charter.gravity_mm_s2, charter.bulk_density_kgm3),
    )
}

/// ★ A REALM'S LOOK AS A CLIENT READS IT (ruling B140): its own look with the charter its PARENT stated about it
/// spliced in (`vd_core::look::with_parents_charter`); the look alone where no charter is held (a hull, a star, a body
/// whose parent's statement has not landed) or where the splice is refused (a malformed bag: the look is never lost to
/// a bad charter). Example: the home planet's own bag (outline, surface, artifact) and the home system's charter make
/// the one bag the client draws the planet's ground from.
#[must_use]
pub fn composed_bag(own: &[u8], charter: Option<&[u8]>) -> Vec<u8> {
    // ★ SL1 clause 3: a charter the realm states about ITSELF is refused — only its parent's reaches a client. A bag
    // that does not parse passes as it came (no reader can find a charter in it).
    let own = vd_core::look::without_own_charter(own).unwrap_or_else(|_| own.to_vec());
    charter
        .and_then(|c| vd_core::look::with_parents_charter(&own, c).ok())
        .unwrap_or(own)
}

/// Every look that the gateway holds, each distinct bag of a realm once.
#[derive(Debug, Default)]
pub struct LookTable {
    /// By realm: its own looks, its parent's charters and the looks that they made. A handful a realm: the newest of
    /// each, and an older one until the next [`LookTable::sweep`].
    of: BTreeMap<RealmId, Vec<Arc<Look>>>,
}

impl LookTable {
    /// The one look of `realm` with these bytes: the one that is held already, else a new one.
    pub fn share(&mut self, realm: RealmId, bag: &[u8]) -> Arc<Look> {
        let held = self.of.entry(realm).or_default();
        let found = held.iter().find(|look| *look.bag == *bag).cloned();
        found.unwrap_or_else(|| {
            let look = Arc::new(Look::of(bag));
            held.push(Arc::clone(&look));
            look
        })
    }

    /// The look of `realm` that a client reads, made from its own look and its parent's charter ([`composed_bag`]).
    pub fn compose(&mut self, realm: RealmId, own: &Look, charter: Option<&Look>) -> Arc<Look> {
        self.share(realm, &composed_bag(own.bag(), charter.map(Look::bag)))
    }

    /// Let go of each look that nobody else holds. A walk of the table, so it runs at the keep-alive beat.
    pub fn sweep(&mut self) {
        self.of.retain(|_, held| {
            held.retain(|look| Arc::strong_count(look) > 1);
            !held.is_empty()
        });
    }

    /// How many distinct looks are held.
    #[must_use]
    pub fn len(&self) -> usize {
        self.of.values().map(Vec::len).sum()
    }

    /// Whether no look is held.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.of.is_empty()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use vd_core::geometry::Boundary;
    use vd_core::look::{
        BodyCharter, CHARTER_FLAG_HAS_AIR, SurfaceStmt, charter_bag, surface_look_bag_told,
    };
    use vd_core::pose::FrameRef;

    /// The look of a planet that states this ground.
    pub(crate) fn planet_look(ground: Option<[u64; 2]>) -> Vec<u8> {
        surface_look_bag_told(
            &Boundary::Shell { r: 6.37e6 },
            None,
            &SurfaceStmt {
                frame: FrameRef::PlanetCentered { planet_seed: 7 },
                generator: 0x2298,
            },
            ground,
            None,
        )
    }

    /// What a star system states about a planet with these flags.
    pub(crate) fn charter(flags: u32) -> Vec<u8> {
        charter_bag(&BodyCharter {
            gravity_mm_s2: 9_820,
            bulk_density_kgm3: 5_513,
            escape_velocity_mps: 11_185,
            insolation_q12: 3_065,
            t_eq_mk: 236_785,
            t_surface_mk: None,
            bond_albedo_q12: 1_228,
            mu_q8: None,
            scale_height_m: None,
            p_surf_pa: None,
            tau_vis_q12: None,
            tau_ir_q12: None,
            day_s: Some(259_597),
            obliquity_cos_q1024: Some(586),
            water_km3: None,
            sea_offset_mm: None,
            elastic_thickness_m: None,
            ecc_q16: 1_130,
            year_s: 34_766_100,
            flags,
            gm_m3_s2: 398_600_441_800_000,
        })
    }

    #[test]
    fn one_bag_is_held_once_and_let_go_with_its_last_holder() {
        let (planet, star) = (RealmId::Planet(7), RealmId::Star(1));
        let mut table = LookTable::default();
        assert!(table.is_empty());
        let first = table.share(planet, &[1, 2]);
        let again = table.share(planet, &[1, 2]);
        assert!(Arc::ptr_eq(&first, &again), "one bag, one pointer");
        let other = table.share(planet, &[3]);
        let elsewhere = table.share(star, &[1, 2]);
        assert_ne!(first, other);
        assert_eq!(first, elsewhere, "the same bytes are the same look");
        assert_eq!(table.len(), 3);
        drop((again, other));
        table.sweep();
        assert_eq!(table.len(), 2, "nobody held the second bag any more");
        drop((first, elsewhere));
        table.sweep();
        assert!(table.is_empty());
    }

    #[test]
    fn a_look_says_its_ground_its_air_and_its_body() {
        let mut table = LookTable::default();
        let planet = RealmId::Planet(7);
        let own = table.share(planet, &planet_look(Some([5, 6])));
        assert_eq!(own.ground(), Some([5, 6]));
        assert!(!own.has_air(), "its parent alone states a charter");
        assert!(own.body().is_none(), "no charter, no body");
        let stated = table.share(planet, &charter(CHARTER_FLAG_HAS_AIR));
        let read = table.compose(planet, &own, Some(&stated));
        assert_eq!(read.ground(), Some([5, 6]));
        assert!(read.has_air());
        assert!(read.body().is_some());
        assert_eq!(read.bag(), composed_bag(own.bag(), Some(stated.bag())));
        let bare = table.compose(planet, &own, None);
        assert!(Arc::ptr_eq(&own, &bare), "no charter: the look as it came");
        // A star's surface stands in the star's own frame: no ground of a planet is drawn from it.
        let star = surface_look_bag_told(
            &Boundary::Shell { r: 6.96e8 },
            None,
            &SurfaceStmt {
                frame: FrameRef::StarCentered { star_seed: 7 },
                generator: 0x2298,
            },
            None,
            None,
        );
        let star = table.share(RealmId::Star(7), &star);
        let read = table.compose(RealmId::Star(7), &star, Some(&stated));
        assert!(read.has_air(), "the charter reached the look");
        assert!(read.body().is_none(), "a star has no ground");
        let garbled = table.share(planet, &[0xFF]);
        assert_eq!(garbled.ground(), None);
        assert!(!garbled.has_air());
        assert!(garbled.body().is_none());
        let kept = table.compose(planet, &garbled, Some(&stated));
        assert!(
            Arc::ptr_eq(&garbled, &kept),
            "a look is never lost to a splice"
        );
    }
}
