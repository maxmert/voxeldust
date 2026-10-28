//! ★ THE CLIENT'S WEATHER BOOK (ruling B147 WA1; the weather design §4.2–§4.4): the storm systems a planet's shard states
//! each weather step, held per realm and drawn ONE STATEMENT BACK — never computed here (live state, T3 class 2; the client
//! never links the storms' laws).
//!
//! - **Two statements a realm**: the newest and the one before; a statement no newer is refused and counted; a new
//!   GENERATION (a new epoch after a lost store) drops the book, so an old id never names a new storm.
//! - **Drawn one statement back**: at the render clock's instant the systems are interpolated between the two statements
//!   by their own instants and never extrapolated — each system matched by id, its centre along the great circle, its
//!   radius, pressure, drift and strength linearly; a system only in the newer one rises from no pressure, one only in the
//!   older falls to none, so nothing appears or vanishes in one frame (the life's curve already starts and ends at
//!   nought).
//! - **Held, then stale** (WQ11): past the newer statement the picture HOLDS it; [`WeatherBook::age_ticks`] says how old
//!   it is, for the stamp and for the fade the clouds owe (WP3).
//!
//! **Example.** The home planet's statements of steps 7 and 8 are held; at the instant halfway between their ticks the
//! southern low stands halfway along its drift, its pressure the mean of the two.

use std::collections::BTreeMap;

use vd_core::pose::RealmId;
/// The body's own units a statement is written in — the renderer reads them here (it names no wire type).
pub use vd_wire::channels::WeatherUnits;
use vd_wire::channels::{WeatherStatement, WeatherSystem};

/// What became of a statement offered to the book.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeatherIngest {
    /// Held as the realm's newest.
    Held,
    /// Of a new generation: the realm's book was dropped and this one held.
    NewGeneration,
    /// No newer than the newest held: refused.
    Stale,
}

/// One system as drawn at an instant, in the body's own units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DrawnSystem {
    /// Its identity within its generation.
    pub id: u32,
    /// A low or a high.
    pub low: bool,
    /// Its centre's unit direction in the body's own axes.
    pub dir: [f64; 3],
    /// Its radius, metres.
    pub radius_m: f64,
    /// Its central pressure against its surroundings, Pa.
    pub dp_pa: f64,
    /// Its drift east and north, m/s.
    pub drift_ms: [f64; 2],
    /// Its strength on its life's curve, nought to one.
    pub strength: f64,
}

/// One realm's two newest statements.
#[derive(Clone, Debug, Default, PartialEq)]
struct Held {
    newer: Option<WeatherStatement>,
    older: Option<WeatherStatement>,
}

/// ★ THE BOOK: per realm, the two newest statements; counters for the stamp.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WeatherBook {
    realms: BTreeMap<RealmId, Held>,
    /// Statements held, refused as stale, and books dropped by a new generation.
    pub held: u64,
    pub stale: u64,
    pub generations: u64,
}

/// The great-circle blend of two unit directions at `w` (the chord's normalisation: no turn where the two agree).
fn slerp(a: [f64; 3], b: [f64; 3], w: f64) -> [f64; 3] {
    let v = [0, 1, 2].map(|i| a[i] + (b[i] - a[i]) * w);
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if n > 0.0 { v.map(|x| x / n) } else { a }
}

fn drawn(s: &WeatherSystem, units: &WeatherUnits) -> DrawnSystem {
    DrawnSystem {
        id: s.id,
        low: s.is_low(),
        dir: s.dir(),
        radius_m: s.radius_m(units),
        dp_pa: s.dp_pa(units),
        drift_ms: s.drift_ms(units),
        strength: s.strength(),
    }
}

fn blend(a: &DrawnSystem, b: &DrawnSystem, w: f64) -> DrawnSystem {
    let lerp = |x: f64, y: f64| x + (y - x) * w;
    DrawnSystem {
        id: b.id,
        low: b.low,
        dir: slerp(a.dir, b.dir, w),
        radius_m: lerp(a.radius_m, b.radius_m),
        dp_pa: lerp(a.dp_pa, b.dp_pa),
        drift_ms: [
            lerp(a.drift_ms[0], b.drift_ms[0]),
            lerp(a.drift_ms[1], b.drift_ms[1]),
        ],
        strength: lerp(a.strength, b.strength),
    }
}

impl WeatherBook {
    /// ★ A STATEMENT ARRIVES: held as its realm's newest when newer (or of a new generation, which drops the realm's
    /// book first); refused when no newer.
    pub fn accept(&mut self, statement: WeatherStatement) -> WeatherIngest {
        let held = self.realms.entry(statement.realm).or_default();
        let result = match &held.newer {
            Some(n) if n.generation != statement.generation => {
                *held = Held::default();
                self.generations += 1;
                WeatherIngest::NewGeneration
            }
            Some(n) if n.step >= statement.step => {
                self.stale += 1;
                return WeatherIngest::Stale;
            }
            _ => WeatherIngest::Held,
        };
        held.older = held.newer.take();
        held.newer = Some(statement);
        self.held += 1;
        result
    }

    /// Every realm's newest statement, by realm.
    pub fn newest_all(&self) -> impl Iterator<Item = &WeatherStatement> {
        self.realms.values().filter_map(|h| h.newer.as_ref())
    }

    /// Forget a realm (nobody draws it any more).
    pub fn forget(&mut self, realm: RealmId) {
        self.realms.remove(&realm);
    }

    /// The newest statement held for `realm`.
    #[must_use]
    pub fn newest(&self, realm: RealmId) -> Option<&WeatherStatement> {
        self.realms.get(&realm)?.newer.as_ref()
    }

    /// How old the newest statement of `realm` is at the universe tick `at`, ticks (nought before it).
    #[must_use]
    pub fn age_ticks(&self, realm: RealmId, at: u64) -> Option<u64> {
        Some(at.saturating_sub(self.newest(realm)?.at.0))
    }

    /// ★ THE SYSTEMS DRAWN at the universe tick `at` (fractional: the render clock's), one statement back: between the
    /// older and the newer statement by their instants, the newer held past it, the older alone before it; `units` the
    /// body's (off its charter). Empty with no statement.
    #[must_use]
    pub fn systems_at(&self, realm: RealmId, at: f64, units: &WeatherUnits) -> Vec<DrawnSystem> {
        let Some(held) = self.realms.get(&realm) else {
            return Vec::new();
        };
        let Some(newer) = held.newer.as_ref() else {
            return Vec::new();
        };
        let Some(older) = held.older.as_ref() else {
            return newer.systems.iter().map(|s| drawn(s, units)).collect();
        };
        let (t0, t1) = (older.at.0 as f64, newer.at.0 as f64);
        let w = if t1 > t0 {
            ((at - t0) / (t1 - t0)).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let before: BTreeMap<u32, DrawnSystem> = older
            .systems
            .iter()
            .map(|s| (s.id, drawn(s, units)))
            .collect();
        let after: BTreeMap<u32, DrawnSystem> = newer
            .systems
            .iter()
            .map(|s| (s.id, drawn(s, units)))
            .collect();
        // A system in one statement alone rises from (or falls to) no pressure where it stands.
        let calm = |s: &DrawnSystem| DrawnSystem {
            dp_pa: 0.0,
            strength: s.strength,
            ..*s
        };
        let mut out: Vec<DrawnSystem> = after
            .values()
            .map(|b| {
                let a = before.get(&b.id).copied().unwrap_or_else(|| calm(b));
                blend(&a, b, w)
            })
            .collect();
        out.extend(
            before
                .values()
                .filter(|a| !after.contains_key(&a.id))
                .map(|a| blend(a, &calm(a), w)),
        );
        out.sort_by_key(|s| s.id);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vd_core::UniverseTick;

    fn units() -> WeatherUnits {
        WeatherUnits {
            radius_m: 6.4e6,
            surface_pa: 1.0e5,
            wave_speed_ms: 290.0,
        }
    }

    fn system(id: u32, dir: [f64; 3], dp_pa: f64) -> WeatherSystem {
        WeatherSystem::written(
            &units(),
            u64::from(id),
            dp_pa < 0.0,
            dir,
            1.0e6,
            dp_pa,
            [10.0, 0.0],
            0.5,
        )
        .expect("in its fields")
    }

    fn statement(
        generation: u32,
        step: u64,
        at: u64,
        systems: Vec<WeatherSystem>,
    ) -> WeatherStatement {
        WeatherStatement {
            realm: RealmId::Planet(7),
            generation,
            step,
            at: UniverseTick(at),
            systems,
        }
    }

    #[test]
    fn the_book_holds_the_two_newest_and_refuses_an_older_one() {
        let mut book = WeatherBook::default();
        let realm = RealmId::Planet(7);
        assert!(book.systems_at(realm, 0.0, &units()).is_empty());
        assert_eq!(book.newest(realm), None);
        assert_eq!(
            book.accept(statement(1, 7, 100, vec![])),
            WeatherIngest::Held
        );
        assert_eq!(
            book.accept(statement(1, 7, 100, vec![])),
            WeatherIngest::Stale
        );
        assert_eq!(
            book.accept(statement(1, 6, 90, vec![])),
            WeatherIngest::Stale
        );
        assert_eq!(
            book.accept(statement(1, 8, 300, vec![])),
            WeatherIngest::Held
        );
        assert_eq!(book.newest(realm).map(|s| s.step), Some(8));
        assert_eq!(book.newest_all().count(), 1);
        assert_eq!(book.age_ticks(realm, 350), Some(50));
        assert_eq!(book.age_ticks(realm, 200), Some(0));
        // A new generation drops the book: an old id never names a new storm.
        assert_eq!(
            book.accept(statement(2, 1, 400, vec![])),
            WeatherIngest::NewGeneration
        );
        assert_eq!((book.held, book.stale, book.generations), (3, 2, 1));
        book.forget(realm);
        assert_eq!(book.age_ticks(realm, 500), None);
    }

    #[test]
    fn the_systems_are_drawn_one_statement_back_and_never_extrapolated() {
        let mut book = WeatherBook::default();
        let realm = RealmId::Planet(7);
        let (a, b) = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]);
        // One statement: drawn as it stands.
        book.accept(statement(
            1,
            7,
            100,
            vec![system(1, a, -2_000.0), system(2, a, 900.0)],
        ));
        let one = book.systems_at(realm, 150.0, &units());
        assert_eq!(one.len(), 2);
        assert!((one[0].dp_pa + 2_000.0).abs() < 5.0);
        // Two: system 1 moves a → b and deepens; system 2 leaves (falls to no pressure); system 3 is born (rises from none).
        book.accept(statement(
            1,
            8,
            300,
            vec![system(1, b, -3_000.0), system(3, b, -500.0)],
        ));
        let at = |t: f64| book.systems_at(realm, t, &units());
        let mid = at(200.0);
        assert_eq!(mid.iter().map(|s| s.id).collect::<Vec<_>>(), vec![1, 2, 3]);
        let half = std::f64::consts::FRAC_1_SQRT_2;
        assert!((mid[0].dir[0] - half).abs() < 1.0e-3 && (mid[0].dir[1] - half).abs() < 1.0e-3);
        assert!((mid[0].dp_pa + 2_500.0).abs() < 5.0, "{}", mid[0].dp_pa);
        assert!((mid[1].dp_pa - 450.0).abs() < 5.0, "{}", mid[1].dp_pa);
        assert!((mid[2].dp_pa + 250.0).abs() < 5.0, "{}", mid[2].dp_pa);
        // Before the older statement: the older alone; past the newer: the newer held, never run forward.
        assert_eq!(at(50.0)[0].dir, at(100.0)[0].dir);
        let held = at(10_000.0);
        assert_eq!(held, at(300.0));
        assert!(
            held[1].dp_pa.abs() < 1.0e-9,
            "the departed system has no pressure left"
        );
        // Two statements at one instant: the newer.
        let mut same = WeatherBook::default();
        same.accept(statement(1, 1, 100, vec![system(1, a, -1_000.0)]));
        same.accept(statement(1, 2, 100, vec![system(1, b, -1_000.0)]));
        assert!((same.systems_at(realm, 100.0, &units())[0].dir[1] - 1.0).abs() < 1.0e-3);
        // The blend of two opposite centres has no chord: it keeps the older one's.
        assert_eq!(slerp(a, [-1.0, 0.0, 0.0], 0.5), a);
    }
}
