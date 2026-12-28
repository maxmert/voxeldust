//! ★ THE ROWS THAT COME BEFORE THEIR WORD (the physics track's F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule
//! 14).
//!
//! In the tick in which a computer takes a player over, it says two things to the player's gateway: "the player is here"
//! (`SubscriptionReady`, a reliable word, which opens the picture of its realm for the player), and the player's first row
//! in that realm (a datagram). The two take two lanes, so the row can come first. Before, this gateway had no picture for
//! that row yet and dropped it, and the client's first row of the new realm was the one of a later tick. The client takes
//! its look over with the realm's turn in the tick of the first row that it has, so the look stood beside the body for the
//! player's whole stay.
//!
//! So this gateway keeps the last bodies of each computer that somebody comes to. When the word comes, the client gets
//! them behind it, from the tick of the player's own first row on: the same as if the word had come first.
//!
//! Owns: who comes to which computer (made anew at each tick from the sessions' own hand-overs, `window_lane.rs`), and
//! those bodies.
//!
//! Does NOT own: who reads a picture, and at which fence (`session.rs`), nor how a body goes to a client (`client.rs`).
//!
//! ITS SIZE: of each computer that somebody comes to, the bodies of one hold of its ticks (the turn of a picture waits no
//! longer for a part that is missing), and of these only the ones for somebody who comes. In a quiet tick it is empty.
//!
//! **Example.** A player flies into their own ship, which turns at 50° a second. The player's first row in the ship comes,
//! and one tick later the word. Before, the player looked 2.5° beside the way that their body stood in the ship.

use std::collections::{BTreeMap, BTreeSet};
use vd_core::{EntityId, Fence, NodeId, SessionId, TickId};

/// One body of a computer that came before the word.
#[derive(Clone, Debug)]
pub(crate) struct EarlyBody {
    /// The tick of that computer in which it was said; all bodies of one tick name the same one.
    said_at: TickId,
    pub(crate) realm_fence: Fence,
    /// For whom of those who come.
    whom: BTreeSet<SessionId>,
    pub(crate) bytes: vd_sim::io::Bytes,
}

/// The bodies that came before their word, of each computer that somebody comes to.
#[derive(Debug, Default)]
pub(crate) struct EarlyBodies {
    /// Who comes to each computer and has no picture of it yet ([`super::Session::comes_to`]).
    coming: BTreeMap<NodeId, BTreeSet<SessionId>>,
    kept: BTreeMap<NodeId, Vec<EarlyBody>>,
    /// For how many ticks of its computer a body is kept.
    lasts: u64,
}

impl EarlyBodies {
    /// From now on `coming` say who comes to which computer. What was kept of a computer that nobody comes to goes.
    pub(crate) fn are_for(&mut self, coming: BTreeMap<NodeId, BTreeSet<SessionId>>, lasts: u64) {
        self.kept.retain(|node, _| coming.contains_key(node));
        (self.coming, self.lasts) = (coming, lasts);
    }

    /// A body of the computer `from` came. `named` are the sessions that it names and that have no picture of that
    /// computer; none is named where the body is for everybody there.
    pub(crate) fn hear(
        &mut self,
        from: NodeId,
        (said_at, realm_fence): (TickId, Fence),
        named: Option<Vec<SessionId>>,
        body: &[u8],
    ) {
        let Some(coming) = self.coming.get(&from) else {
            return;
        };
        let mut whom = coming.clone();
        whom.retain(|one| named.as_ref().is_none_or(|named| named.contains(one)));
        if whom.is_empty() {
            return;
        }
        let kept = self.kept.entry(from).or_default();
        kept.retain(|older| older.said_at.0.abs_diff(said_at.0) < self.lasts);
        kept.push(EarlyBody {
            said_at,
            realm_fence,
            whom,
            bytes: body.into(),
        });
    }

    /// The bodies of the computer `from` for `session`, in the order of their ticks, from the first tick on that says the
    /// row of `player`.
    pub(crate) fn behind_the_word(
        &self,
        from: NodeId,
        session: SessionId,
        player: EntityId,
    ) -> Vec<EarlyBody> {
        let kept = self.kept.get(&from).into_iter().flatten();
        let kept = kept.filter(|body| body.whom.contains(&session));
        let mut bodies: Vec<EarlyBody> = kept.cloned().collect();
        bodies.sort_by_key(|body| body.said_at);
        let says_it = |body: &&EarlyBody| {
            super::artifact::avatar_at(&mut None, &body.bytes, player).is_some()
        };
        let first = bodies.iter().find(says_it).map(|body| body.said_at);
        bodies.retain(|body| first.is_some_and(|first| body.said_at >= first));
        bodies
    }

    /// How many bodies are kept of each computer.
    #[cfg(test)]
    pub(crate) fn how_many(&self) -> BTreeMap<NodeId, usize> {
        let kept = self.kept.iter();
        kept.map(|(node, bodies)| (*node, bodies.len())).collect()
    }
}
