//! ★ F8-16b (ruling PH83; the step 1 plan's §3.124 part A2, rule 1; FOUND by the sweep of random faults over 6 000 new seeds):
//! A COMPUTER THAT FELL SILENT IS NOTICED, HOWEVER FAR APART ITS NOTICES COME. The link says that nothing reaches a computer
//! at each of its dials, 8, 16, 32 and 64 ticks apart and then each 100 ticks. The orchestrator latches the computer dead
//! at the third notice with no word between them.
//!
//! Before, the three notices had to fall inside a window of 30 ticks, and only the first three of a silence are that close
//! together (24 ticks). A hang of the orchestrator between the first and the third takes its clock on by the hang, so the
//! count began anew, and no later three notices could ever fill the window: nobody noticed the death, and each hand-over
//! toward the dead computer waited for good.
//!
//! **Example.** The home planet's computer loses its power, and five seconds later the orchestrator reads a slow disk for
//! half a second. A player who was on the way down to the planet stands in the star system again seven seconds later.
//! Before, the player stood at the planet's edge for as long as they stayed logged in.

use super::*;

/// What the orchestrator reads of a computer: a notice that nothing reaches it, at its tick, or a word of it.
#[derive(Clone, Copy)]
enum Reads {
    Notice(u64),
    Word,
}
use Reads::{Notice, Word};

/// The tick in which the computer is latched dead, and the tick from which its death counts.
fn latched(reads: &[Reads]) -> Option<(u64, u64)> {
    let node = NodeId(5);
    let mut lv = LivenessTracker::new(LivenessTuning::cloud());
    reads.iter().find_map(|read| match *read {
        Notice(at) => {
            lv.record_unreachable(node, UniverseTick(at));
            lv.latched_since(node).map(|since| (at, since.0))
        }
        Word => {
            lv.record_ack(node);
            None
        }
    })
}

/// ★ G-SILENT (1): the computer spoke last at the tick 0, and its link gives a notice at 107, 115, 131, 163, 227 and then
/// each 100 ticks. Required: the third notice with no word between them latches it, and its death counts from the first
/// one. The orchestrator hangs for 12 ticks before the third notice; for 54 ticks behind the first one, so it reads two at
/// once; its link had nothing to say to the computer until the dials were 100 ticks apart; and a word of the computer
/// begins the count anew.
///
/// PREDICTED on the text before: the even case alone is right; the three others are never latched.
#[test]
fn g_silent_the_third_notice_latches_however_far_apart_they_come() {
    let cases = [
        ("no hang", vec![Notice(107), Notice(115), Notice(131)]),
        (
            "a hang before the third",
            vec![
                Notice(107),
                Notice(115),
                Notice(138),
                Notice(163),
                Notice(227),
            ],
        ),
        (
            "a hang behind the first",
            vec![
                Notice(107),
                Notice(162),
                Notice(162),
                Notice(163),
                Notice(227),
            ],
        ),
        (
            "dials 100 ticks apart",
            vec![Notice(327), Notice(427), Notice(527)],
        ),
        (
            "a word between",
            vec![Notice(107), Notice(115), Word, Notice(131), Notice(163)],
        ),
        (
            "a word, and then silence",
            vec![Notice(107), Word, Notice(217), Notice(225), Notice(241)],
        ),
    ];
    let is = cases.map(|(name, reads)| (name, latched(&reads)));
    assert_eq!(
        is,
        [
            ("no hang", Some((131, 107))),
            ("a hang before the third", Some((138, 107))),
            ("a hang behind the first", Some((162, 107))),
            ("dials 100 ticks apart", Some((527, 327))),
            ("a word between", None),
            ("a word, and then silence", Some((241, 217))),
        ],
        "(what the orchestrator reads, (latched dead in the tick, dead since))"
    );
}
