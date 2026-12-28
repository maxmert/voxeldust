//! ★ THE INPUTS THAT WAIT FOR THEIR STEPS (F8-16b; rulings PH70 and PH83; the step 1 plan's §3.124 part A2, rule 6; the
//! track's decision under PH30, NOT A RULING).
//!
//! THE RULE: AN INPUT ACTS IN THE STEP OF ITS OWN TICK. A shard hears the inputs of a tick and then steps its walkers, so on
//! a computer that is on time each input acts in the step of the tick that heard it, and nothing waits. Two things part the
//! two. A computer that hung takes many steps in one tick, and its line holds the inputs of all of them. And a walker whose
//! ground is on its way takes its steps later. In both the inputs wait here, each for its own step.
//!
//! WHICH STEP IS ITS OWN. The newest input of a pass came in that pass's tick. A client says [`INPUT_LANE_HZ`] inputs a
//! second and counts them (`InputDatagram::seq`), so an input whose count is `n` lower came `n` periods of that lane before.
//!
//! Owns: the lists of the inputs that wait ([`LateInputs`]), their bound, and the tick in which each acts.
//!
//! Does NOT own: what an input does to a copy ([`Dot::hears`](crate::stub::Dot)), nor how a walker steps (`stub::walker`).
//! The lists stand in the book of copies (`stub::copy_book`), so a list leaves with its copy.
//!
//! **Example.** A player floats beside a station, and System 7's computer hangs for 2.3 s. In the last moment of it the
//! player presses `W`. The computer goes on: it takes 47 steps and finds 47 inputs in its line. In 46 of the steps the
//! player floats, and in the last one the player goes. Before, the player went for all of them, 35 m.
//!
//! Cost: nothing on a computer that is on time; behind a hang one list for each player, one window of inputs at most. Crash:
//! the lists are in RAM, as the copies are.

use std::collections::{BTreeMap, VecDeque};
use vd_core::{SessionId, UniverseTick};
use vd_wire::channels::{INPUT_LANE_HZ, InputDatagram};

/// An input that waits, and the tick of the universe in which this shard heard it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LateInput {
    /// What the client said.
    pub(crate) input: InputDatagram,
    /// The tick of the pass that heard it.
    pub(crate) heard: UniverseTick,
}

/// The inputs of one copy, each with the tick in which it acts, in the order in which the client said them.
pub(crate) type InTheirTicks = VecDeque<(UniverseTick, LateInput)>;

/// The inputs that wait, by the session of their copy.
#[derive(Debug, Default)]
pub struct LateInputs(BTreeMap<SessionId, Vec<LateInput>>);

impl LateInputs {
    /// `late` waits behind the others of `session`. A list holds `most` inputs: past it the two oldest become one, with the
    /// looks of both and the stick and the keys of the later one.
    pub(crate) fn keep(&mut self, session: SessionId, late: LateInput, most: usize) {
        let list = self.0.entry(session).or_default();
        list.push(late);
        if list.len() > most.max(1) {
            let first = list.remove(0).input.look;
            let second = &mut list[0].input.look;
            *second = [second[0] + first[0], second[1] + first[1]];
        }
    }

    /// Whether an input of `session` waits.
    pub(crate) fn waits(&self, session: &SessionId) -> bool {
        self.0.contains_key(session)
    }

    /// The inputs of `session` out of their list, each with the tick in which it acts, at `tick_hz` ticks a second.
    pub(crate) fn take(&mut self, session: &SessionId, tick_hz: u64) -> InTheirTicks {
        let list = self.0.remove(session).unwrap_or_default();
        let mut due = VecDeque::with_capacity(list.len());
        let mut newest: Option<LateInput> = None;
        for late in list.into_iter().rev() {
            // The newest input of the same pass: this one came so many periods of the lane before it.
            let last = newest.filter(|n| n.heard == late.heard).unwrap_or(late);
            newest = Some(last);
            let behind = (last.input.seq - late.input.seq).saturating_mul(tick_hz)
                / u64::from(INPUT_LANE_HZ);
            due.push_front((UniverseTick(late.heard.0.saturating_sub(behind)), late));
        }
        due
    }

    /// The inputs `rest` of `session` wait on, in their order.
    pub(crate) fn put_back(&mut self, session: SessionId, rest: InTheirTicks) {
        if !rest.is_empty() {
            let list = rest.into_iter().map(|(_, late)| late).collect();
            self.0.insert(session, list);
        }
    }

    /// The copy of `session` left, and its inputs with it.
    pub(crate) fn forget(&mut self, session: &SessionId) {
        self.0.remove(session);
    }

    /// Every copy left.
    pub(crate) fn clear(&mut self) {
        self.0.clear();
    }

    /// The sessions whose inputs wait.
    pub(crate) fn sessions(&self) -> impl Iterator<Item = &SessionId> {
        self.0.keys()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vd_core::TickId;

    const SESSION: SessionId = SessionId(9);

    /// The input `seq`, which looks `look` rad to the left, heard in the tick `heard`.
    fn late(seq: u64, look: f32, heard: u64) -> LateInput {
        LateInput {
            input: InputDatagram {
                seq,
                is_cut_marker: false,
                client_tick: TickId(seq),
                movement: [seq as f32, 0.0, 0.0],
                look: [look, -look],
                action_bits: seq as u32,
            },
            heard: UniverseTick(heard),
        }
    }

    /// The ticks and the counts of the inputs that `take` gives.
    fn ticks(due: &InTheirTicks) -> Vec<(u64, u64)> {
        due.iter()
            .map(|(at, late)| (at.0, late.input.seq))
            .collect()
    }

    /// ★ THE TICK OF AN INPUT (F8-16b, rule 6): the newest of a pass came in the pass's tick, and each one before it so many
    /// periods of the lane before: 1 tick at 20 Hz, and 2 or 3 at 50 Hz. A count that is missing was lost on the way, and
    /// its period passed. The inputs of two passes keep their order, and nothing waits behind `take`.
    #[test]
    fn an_input_acts_so_many_periods_before_the_newest_one_of_its_pass() {
        let mut inputs = LateInputs::default();
        let said = [(4, 100), (5, 103), (6, 103), (9, 103)];
        let mut taken = |tick_hz: u64| {
            for (seq, heard) in said {
                inputs.keep(SESSION, late(seq, 0.0, heard), 57);
            }
            assert!(inputs.waits(&SESSION));
            let due = inputs.take(&SESSION, tick_hz);
            assert!(!inputs.waits(&SESSION));
            ticks(&due)
        };
        assert_eq!(taken(20), [(100, 4), (99, 5), (100, 6), (103, 9)]);
        assert_eq!(taken(50), [(100, 4), (93, 5), (96, 6), (103, 9)]);
        // Before the universe's first ticks there is no earlier one.
        let _ = [(1, 1), (9, 1)].map(|(seq, at)| inputs.keep(SESSION, late(seq, 0.0, at), 57));
        assert_eq!(ticks(&inputs.take(&SESSION, 20)), [(0, 1), (1, 9)]);
        assert!(inputs.take(&SESSION, 20).is_empty());
    }

    /// A LIST HAS A BOUND: past it the two oldest inputs are one, with both looks, and the stick and the keys of the later.
    #[test]
    fn a_long_list_folds_its_oldest_inputs_and_loses_no_look() {
        let mut inputs = LateInputs::default();
        let _ = [1, 2, 3, 4].map(|seq| inputs.keep(SESSION, late(seq, 0.25, seq), 3));
        let due = inputs.take(&SESSION, 20);
        let kept: Vec<_> = due.iter().map(|(_, late)| late.input).collect();
        let folded = InputDatagram {
            look: [0.5, -0.5],
            ..late(2, 0.25, 2).input
        };
        assert_eq!(
            kept,
            [folded, late(3, 0.25, 3).input, late(4, 0.25, 4).input]
        );
        // What waits on keeps its order and its ticks, and nothing is kept where nothing waits.
        inputs.put_back(SESSION, due.clone());
        assert_eq!(inputs.take(&SESSION, 20), due);
        inputs.put_back(SESSION, VecDeque::new());
        assert!(!inputs.waits(&SESSION));
    }
}
