//! ★ THE PLANET'S LIVE WEATHER, server only (the weather design `docs/investigation/2026-10-08/weather_step_design.md` §3.3,
//! §3.6, §17; rulings B131, B147): the storm laws on the body's own facts and its season, and the list of its storm systems
//! as a closed form of a secret epoch and the tick — so a planet that sleeps, or a shard that restarts, comes back to the
//! same storms, and nobody predicts them from the world's seed.
//!
//! Owns: the laws ([`laws`]) and, built on them, the list. Does NOT own: where the body is or how it faces (its almanac,
//! read off its told row, `vd_core::almanac`), its climate (the seasons chain, `vd_terrain::seasons`), the lane or the
//! drawing. The client never links this crate: the weather is live state from a server-private epoch (SL10, T3 class 2).

pub mod laws;
pub mod list;
pub mod season;
