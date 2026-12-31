//! THE DOOR OF ONE QUEUE TOWARD A PEER, the game's side of it (F8-15a, ruling PH83, the step 1 plan's §3.118 item 3 (n);
//! F8-17c, ruling PH86, §3.129).
//!
//! ★ A QUEUE IS BOUNDED BY THE BYTES THAT WAIT IN IT, NEVER BY THE NUMBER OF WORDS. The game gives the line its words once
//! a tick, all of them in one moment. So a number of places would say how much one tick may say, on a line that carries a
//! hundred times as much.
//!
//! What waits is what the game gave and the peer did not take yet, wherever it is: in the queue, in the lane or on the
//! line. A frame that passes the window comes back to the game, so the door throws nothing away.
//!
//! **Example.** A thousand pilots fly near each other in System 7 and sit at one gateway. In each tick System 7's computer
//! says 1 168 datagrams to that gateway. Before, the queue had 256 places. From some 220 pilots on, the ships and System 7
//! itself left the pilots' pictures, again and again.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use tokio::sync::mpsc;

use super::weight;
use crate::OutFrame;

/// The game's side of one queue toward a peer. THE ONE BOUND OF THE QUEUE stands here, in bytes.
pub(super) struct Door {
    queue: mpsc::UnboundedSender<Waiting>,
    /// What waits behind this door: the [`Part`]s of all its frames together.
    waits: Arc<AtomicUsize>,
    /// The most that may wait.
    window: usize,
}

/// A frame that waits behind a door, with its part of what waits there.
pub(super) struct Waiting {
    pub(super) frame: OutFrame,
    pub(super) part: Part,
    /// The tick in which the game said it ([`crate::mesh::MeshTransport`]).
    pub(super) tick: u64,
}

/// ★ THE PART OF ONE FRAME IN WHAT WAITS. It goes back to the door when this value goes, and in no other way. So the door
/// has its room again whatever became of the frame: the peer has it, no stream can carry it, a newer datagram took its
/// place, no link came up for it, or the task of the queue ended.
pub(super) struct Part {
    waits: Arc<AtomicUsize>,
    weight: usize,
}

impl Drop for Part {
    fn drop(&mut self) {
        let _ = self.waits.fetch_sub(self.weight, Ordering::Relaxed);
    }
}

/// The end of the queue where a task of the line takes the frames.
pub(super) struct Given {
    pub(super) queue: mpsc::UnboundedReceiver<Waiting>,
    waits: Arc<AtomicUsize>,
    window: usize,
}

impl Given {
    /// Whether more than half of the window waits behind the door.
    pub(super) fn is_half_full(&self) -> bool {
        self.waits.load(Ordering::Relaxed) > self.window / 2
    }
}

impl Door {
    /// A door with room for `window` bytes, and the other end of its queue.
    pub(super) fn with(window: usize) -> (Door, Given) {
        let (queue, given) = mpsc::unbounded_channel();
        let waits = Arc::new(AtomicUsize::new(0));
        let door = Door {
            queue,
            waits: Arc::clone(&waits),
            window,
        };
        let given = Given {
            queue: given,
            waits,
            window,
        };
        (door, given)
    }

    /// Whether the queue still has its task.
    pub(super) fn is_open(&self) -> bool {
        !self.queue.is_closed()
    }

    /// How many bytes wait behind this door.
    pub(super) fn waits(&self) -> usize {
        self.waits.load(Ordering::Relaxed)
    }

    /// Give one frame of a tick. A frame that passes the window comes back, and so does one for a queue whose task ended. A
    /// door behind which nothing waits takes each frame, so no frame waits for ever.
    pub(super) fn give(&self, frame: OutFrame, tick: u64) -> Result<(), OutFrame> {
        let (waits, weight) = (self.waits(), weight(frame.bytes.len()));
        if (waits > 0) & (waits.saturating_add(weight) > self.window) {
            return Err(frame);
        }
        // Counted before the task of the queue can have the frame, because the part goes back when the frame goes.
        let _ = self.waits.fetch_add(weight, Ordering::Relaxed);
        let part = Part {
            waits: Arc::clone(&self.waits),
            weight,
        };
        let given = self.queue.send(Waiting { frame, part, tick });
        given.map_err(|refused| refused.0.frame)
    }
}

#[cfg(test)]
mod tests {
    use vd_core::{MsgId, NodeId};
    use vd_sim::io::{Durability, MsgClass};

    use super::*;

    /// Give a frame of `payload` bytes. The frame's payload where it comes back, and what waits behind the door then.
    fn give(door: &Door, payload: usize) -> (Option<usize>, usize) {
        let refused = door.give(
            OutFrame {
                to: NodeId(2),
                class: MsgClass::Bulk,
                bytes: vec![7; payload].into(),
                msg_id: MsgId(0),
                durability: Durability::Ephemeral,
            },
            0,
        );
        (refused.err().map(|frame| frame.bytes.len()), door.waits())
    }

    /// ★ THE ONE BOUND OF A QUEUE STANDS AT ITS DOOR. Two parts of a tile fill the window to its last byte, and the next
    /// message comes back whole. A door behind which nothing waits takes a message heavier than the window, so none waits
    /// for ever.
    #[test]
    fn a_frame_that_passes_the_window_comes_back_and_an_empty_door_takes_each_one() {
        let (door, mut line) = Door::with(1_000);
        let given = [give(&door, 436), give(&door, 436), give(&door, 0)];
        assert_eq!(given, [(None, 500), (None, 1_000), (Some(0), 1_000)]);
        // The peer took both of them.
        for left in [500, 0] {
            drop(line.queue.try_recv().expect("the line has it"));
            assert_eq!(door.waits(), left);
        }
        let given = [give(&door, 5_000), give(&door, 1)];
        assert_eq!(given, [(None, 5_064), (Some(1), 5_064)]);
    }

    /// ★ THE NUMBER OF THE WORDS BOUNDS NOTHING (F8-17c). Ten thousand questions of one tick go behind a door that has room
    /// for their bytes. More than half of its window waits from the moment on in which the bytes say so.
    #[test]
    fn ten_thousand_words_of_one_tick_find_their_room() {
        let (door, line) = Door::with(10_000 * weight(75));
        assert!((0..5_000).all(|_| give(&door, 75).0.is_none()));
        assert!(!line.is_half_full());
        assert!((0..5_000).all(|_| give(&door, 75).0.is_none()));
        assert!(line.is_half_full());
        assert_eq!(give(&door, 0), (Some(0), 1_390_000));
    }

    /// ★ EACH WAY OUT GIVES THE ROOM BACK (F8-17c, the advisor's point): a frame that the task took and lost, and all the
    /// frames that still stand in the queue when its task ends. A frame for a queue without a task comes back and counts
    /// nothing.
    ///
    /// **Example.** A planet's computer ended, and 3 MB of words waited for it. The door has its whole room again. A door
    /// that kept them would refuse each word for the next computer behind it, for ever.
    #[test]
    fn each_way_out_gives_the_room_back() {
        let (door, mut line) = Door::with(usize::MAX);
        let given = [give(&door, 100), give(&door, 200), give(&door, 300)];
        assert_eq!(given, [(None, 164), (None, 428), (None, 792)]);
        let Waiting { frame, part, .. } = line.queue.try_recv().expect("the line has it");
        drop(frame);
        assert_eq!(door.waits(), 792, "it counts until its part goes");
        drop(part);
        assert_eq!(door.waits(), 628);
        assert!(door.is_open());
        drop(line);
        assert!(!door.is_open());
        assert_eq!(door.waits(), 0);
        assert_eq!(give(&door, 1), (Some(1), 0));
    }
}
