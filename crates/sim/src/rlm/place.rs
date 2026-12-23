//! ★ ONE ROW FOR ONE REALM, AT THE PLACE THAT THE DIRECTORY GIVES (F8-14a; ruling PH83; D-PHYS-1 (xxxx), (zzzzzzz) and
//! (vvvvvvvv); the step 1 plan's §3.115). A row of the ledger stands at a PATH, and the path of a realm whose parent can
//! change is new after each crossing. The old parent, the realm itself and each realm inside it name the old path for a
//! while after that. So a message's path alone makes no row of such a realm: the directory says which shard holds the
//! realm's exterior key, that shard is its parent's, and the parent's own path stands above it.
//!
//! It names no kind of realm. A realm has a parent to read exactly where it has an exterior key
//! ([`DirectoryKey::exterior_of`], a fact of the key space); each other realm stands where the seed put it, as its path
//! says.
//!
//! **Example.** A ship flew from System 7 into the galaxy at tick 100. At tick 101 System 7's last keep-alive names
//! `System 7 / ship`. The directory says that the galaxy holds the ship, so the keep-alive goes into the row
//! `galaxy / ship`, and no row stands under System 7 again.

use std::borrow::Cow;

use vd_core::realm_path::RealmLevel;

use super::*;

/// The path of the realm that a node was launched for, as the launcher's record names it (`None` for a node with no
/// record).
pub type Launched<'a> = dyn Fn(NodeId) -> Option<RealmPath> + 'a;

/// A path of a realm that a launch record names, at the realm or above the realm that the record is for (`None` where no
/// record names the realm).
pub type Recorded<'a> = dyn Fn(RealmId) -> Option<RealmPath> + 'a;

/// Whether `node` holds `realm`'s key.
fn holds(dir: &DirectoryCore, node: NodeId, realm: RealmId) -> bool {
    dir.head(DirectoryKey::Realm(realm))
        .is_some_and(|record| record.authority.node() == node)
}

/// The path `above` with the levels `under` after it.
fn joined(above: &RealmPath, under: &[RealmLevel]) -> RealmPath {
    RealmPath::from_levels([above.levels(), under].concat())
}

impl DemandLedger {
    /// The paths of `realm` that the ledger names, in their order: each path that ends at `realm` and that a row stands
    /// at or under. A realm with an exterior key has at most one ([`DemandLedger::one_row_each`]).
    pub fn paths_of(&self, realm: RealmId) -> impl Iterator<Item = &RealmPath> {
        self.pace.paths_of(realm)
    }

    /// The path of the one realm that `node` holds: the path of its launch record, which is exact by node, else the one
    /// that a row names. `None` where the node holds no realm or more than one, or where nothing names the path.
    fn path_held_by(
        &self,
        node: NodeId,
        dir: &DirectoryCore,
        launched: &Launched<'_>,
    ) -> Option<RealmPath> {
        let mut realms = dir.realms_of(node);
        let realm = realms.next().filter(|_| realms.next().is_none())?;
        launched(node)
            .filter(|path| path.realm_id() == Some(realm))
            .or_else(|| self.paths_of(realm).next().cloned())
    }

    /// ★ THE PLACE OF A PATH (the step 1 plan's §3.115 item 3 (a)). The path is read from its root. At a realm with an
    /// exterior key, the holder of that key is the shard of the realm's parent:
    /// - where that shard holds the realm of the level above, the level stands where the path says;
    /// - else the path of the one realm that the shard holds takes the place of everything above it, and the reading
    ///   starts again from the new root (a parent can have moved too).
    ///
    /// `None` where the directory names no place: the exterior key has no holder, the holder holds no realm or more than
    /// one, nothing names the parent's path, or two realms would stand inside each other. A path with no such realm
    /// costs no lookup in the directory.
    ///
    /// **Example.** A small ship stands in the bay of a carrier, and the carrier flew from System 7 to System 8. The path
    /// `System 7 / carrier / small ship` gives `System 8 / carrier / small ship`: System 8's shard holds the carrier's
    /// exterior key, and the carrier's shard holds the small ship's.
    #[must_use]
    pub fn placed<'a>(
        &self,
        stated: &'a RealmPath,
        dir: &DirectoryCore,
        launched: &Launched<'_>,
    ) -> Option<Cow<'a, RealmPath>> {
        let mut path = Cow::Borrowed(stated);
        let mut replaced: BTreeSet<RealmId> = BTreeSet::new();
        let mut depth = 0;
        while let Some(level) = path.levels().get(depth) {
            let realm = level.to_realm_id();
            let Some(key) = DirectoryKey::exterior_of(realm) else {
                depth += 1;
                continue;
            };
            let parent = dir.head(key)?.authority.node();
            let above = path.levels()[..depth].last().map(|up| up.to_realm_id());
            if above.is_some_and(|up| holds(dir, parent, up)) {
                depth += 1;
                continue;
            }
            // Its parent is replaced once. A second time means a ring of realms, each inside the next one.
            if !replaced.insert(realm) {
                return None;
            }
            let above = self.path_held_by(parent, dir, launched)?;
            path = Cow::Owned(joined(&above, &path.levels()[depth..]));
            depth = 0;
        }
        Some(path)
    }

    /// The path at which `stated` stands here: from the deepest realm on it that has an exterior key and a path in a row,
    /// or else in a launch record. `None` where there is none.
    fn standing(&self, stated: &RealmPath, recorded: &Recorded<'_>) -> Option<RealmPath> {
        let levels = stated.levels();
        (0..levels.len()).rev().find_map(|depth| {
            let realm = levels[depth].to_realm_id();
            let _ = DirectoryKey::exterior_of(realm)?;
            let row = self.paths_of(realm).next().cloned();
            let own = row.or_else(|| recorded(realm))?;
            Some(joined(&own, &levels[depth + 1..]))
        })
    }

    /// ★ THE PATH OF THE ONE ROW (the step 1 plan's §3.115 item 3 (b)): where a statement that names `stated` goes, and
    /// whether the directory names it. The place that the directory gives ([`DemandLedger::placed`]); where it gives none,
    /// the path at which the rows stand; ★ where no row stands, the path at which the launch record stands (ADDED after
    /// the review of its code: after a restart no row stands, and the launch in flight is at the record's path); where
    /// there is none, the path that the sender names.
    ///
    /// **Example.** A ship's parent dies, and the reaper revokes the ship's exterior key. The ship's own keep-alive goes
    /// into the row that the ship has, until a new shard takes the key.
    #[must_use]
    pub fn row_path<'a>(
        &self,
        stated: &'a RealmPath,
        dir: &DirectoryCore,
        launched: &Launched<'_>,
        recorded: &Recorded<'_>,
    ) -> (Cow<'a, RealmPath>, bool) {
        match self.placed(stated, dir, launched) {
            Some(place) => (place, true),
            None => {
                let standing = self.standing(stated, recorded).map(Cow::Owned);
                (standing.unwrap_or(Cow::Borrowed(stated)), false)
            }
        }
    }

    /// ★ REALMS MOVED (the step 1 plan's §3.115 item 3 (c)): each realm of `landed` stands at its new place, with every
    /// row at it and under it. Two rows that meet become one ([`one_row`]). It reads the rows of those realms alone, a
    /// range of the ordered map for each old path.
    ///
    /// **Example.** A carrier flies from System 7 to System 8 with a small ship in its bay. The rows of the carrier and
    /// of the small ship go from under System 7 to under System 8, and nothing holds System 7 awake any more.
    pub fn move_realms(&mut self, landed: &BTreeMap<RealmId, RealmPath>) {
        for (realm, place) in landed {
            let old: Vec<RealmPath> = self
                .paths_of(*realm)
                .filter(|path| *path != place)
                .cloned()
                .collect();
            for from in &old {
                self.move_under(from, place);
            }
        }
    }

    /// Each row at `from` and under it goes to `to` and under it.
    fn move_under(&mut self, from: &RealmPath, to: &RealmPath) {
        let depth = from.levels().len();
        let rows: Vec<RealmPath> = self
            .rows
            .range(from.clone()..)
            .map(|(path, _)| path)
            .take_while(|path| path.levels().starts_with(from.levels()))
            .cloned()
            .collect();
        for path in &rows {
            let coord = RealmCoord::from_path(joined(to, &path.levels()[depth..]))
                .expect("a place has a leaf");
            let there = self.take_row(coord.path());
            let cell = there
                .into_iter()
                .chain(self.take_row(path))
                .reduce(one_row)
                .expect("the row that moves");
            let moved = LedgerCell {
                coord: coord.clone(),
                ..cell
            };
            self.row_of(&coord).cell = moved;
        }
    }

    /// Whether `path` stands at the place that the directory gives, or the directory gives it none, or a realm on it
    /// waits for its place (`waits`).
    #[must_use]
    pub fn stands(
        &self,
        path: &RealmPath,
        dir: &DirectoryCore,
        launched: &Launched<'_>,
        waits: &dyn Fn(RealmId) -> bool,
    ) -> bool {
        let mut levels = path.levels().iter();
        let waiting = levels.any(|level| waits(level.to_realm_id()));
        let place = self.placed(path, dir, launched);
        waiting | place.is_none_or(|place| *place == *path)
    }

    /// ★ THE HARNESS'S CHECK (the step 1 plan's §3.115 item 3 (g)): every realm with an exterior key has at most one path
    /// in the ledger, and each row stands at the place that the directory gives, except under a realm whose move waits
    /// (`waits`). One pass over the rows: the harness asks it after each step of each orchestrator, never the game.
    #[must_use]
    pub fn one_row_each(
        &self,
        dir: &DirectoryCore,
        launched: &Launched<'_>,
        waits: &dyn Fn(RealmId) -> bool,
    ) -> bool {
        let mut at: BTreeMap<RealmId, &[RealmLevel]> = BTreeMap::new();
        self.rows.keys().all(|path| {
            let levels = path.levels();
            let one = (0..levels.len()).all(|depth| {
                let realm = levels[depth].to_realm_id();
                DirectoryKey::exterior_of(realm).is_none_or(|_| {
                    let here = &levels[..=depth];
                    *at.entry(realm).or_insert(here) == here
                })
            });
            one & self.stands(path, dir, launched, waits)
        })
    }
}
