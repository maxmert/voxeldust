//! ONE LANE (F8-15a, ruling PH83; the step 1 plan's §3.118 item 3 (c)): everything of one reliable class toward one
//! peer, in its order. A lane has its own queue, its own numbers, its own disk round and its own stream, so it waits
//! for nothing that is not its own.
//!
//! A frame stays in the lane until the peer said that it has it. Where the link ends before that, the frame goes again
//! over the next one, and the peer drops what it had already. What waits in a lane has one bound, the lane's window,
//! and the lane's door keeps it ([`Door`]): a frame that passes it comes back to the game. So the lane throws nothing
//! away. The game keeps the refused frame, as far as its own room goes ([`vd_sim::runtime::OutboundStagingCap`]). A
//! producer of much data, the ground's tiles, asks first what waits ([`vd_sim::io::Transport::waiting`]).
//!
//! **Example.** A player lands over a slow line. The lane of the ground's tiles waits for the line. The lane of the
//! session's words does not: the word that the player stands on the planet now goes out between two parts of a tile.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use tokio::sync::{mpsc, watch};
use vd_core::NodeId;
use vd_sim::io::{Durability, Inbound, MsgClass, ShedReason};

use super::peer::{CLOSED_STREAM_BROKE, Owed, ReplyPath, Up, close};
use super::{MeshNet, ReliableLaneSender, STREAM_KIND_DATA, Unframable, lock, push_notice, weight};
use crate::outbox::{OutboxSink, SharedOutbox};
use crate::store::DurabilityHandle;
use crate::{AckEntry, OutFrame, ReliableFrame, write_reliable_frame};

/// ★ THE DOOR OF ONE LANE, the game's side of it (F8-15a, ruling PH83; the step 1 plan's §3.118 item 3 (n)). THE ONE
/// BOUND OF A LANE stands here, in bytes: what the game gave and the peer did not take yet, wherever it waits (in the
/// queue, in the lane or on the line).
pub(super) struct Door {
    queue: mpsc::Sender<OutFrame>,
    /// What waits. The game's side adds a frame's [`weight`] when it gives the frame, and the lane's task takes the
    /// same weight back when the peer has the frame.
    waits: Arc<AtomicUsize>,
    /// The most that may wait.
    window: usize,
}

impl Door {
    /// Open the lane of `class` toward `peer`, with its task.
    pub(super) fn open(
        net: &Arc<MeshNet>,
        peer: NodeId,
        class: MsgClass,
        outbox: Option<SharedOutbox>,
        path: &ReplyPath,
    ) -> Door {
        let (given, queue) = mpsc::channel(net.outbound_capacity);
        let waits = Arc::new(AtomicUsize::new(0));
        let lane = Lane {
            net: Arc::clone(net),
            peer,
            class,
            outbox,
            queue,
            waits: Arc::clone(&waits),
            link: path.link.clone(),
            owed: Arc::clone(&path.owed),
        };
        drop(net.handle.spawn(lane.run()));
        Door {
            queue: given,
            waits,
            window: net.reliability.retry_buffer_max_bytes,
        }
    }

    /// Whether the lane still has its task.
    pub(super) fn is_open(&self) -> bool {
        !self.queue.is_closed()
    }

    /// How many bytes wait in this lane.
    pub(super) fn waits(&self) -> usize {
        self.waits.load(Ordering::Relaxed)
    }

    /// Give one frame to the lane. A frame that passes the window comes back, and so does one for which the queue has
    /// no place. A lane in which nothing waits takes each frame, so no frame waits for ever.
    pub(super) fn give(&self, frame: OutFrame) -> Result<(), OutFrame> {
        let (waits, weight) = (self.waits(), weight(frame.bytes.len()));
        if (waits > 0) & (waits.saturating_add(weight) > self.window) {
            return Err(frame);
        }
        // Counted before the lane's task can have the frame, because that task takes the weight back.
        let _ = self.waits.fetch_add(weight, Ordering::Relaxed);
        self.queue.try_send(frame).map_err(|refused| {
            let _ = self.waits.fetch_sub(weight, Ordering::Relaxed);
            refused.into_inner()
        })
    }
}

/// What the task of a lane works with.
struct Lane {
    net: Arc<MeshNet>,
    peer: NodeId,
    class: MsgClass,
    outbox: Option<SharedOutbox>,
    /// The frames that the game gave to this lane.
    queue: mpsc::Receiver<OutFrame>,
    /// What waits in this lane ([`Door`]).
    waits: Arc<AtomicUsize>,
    /// The link to the peer, as it stands. Its end is the end of the lane.
    link: watch::Receiver<Option<Up>>,
    owed: Arc<Owed>,
}

/// What the disk must do before the frames of one stage may go out.
enum DiskRound {
    /// None of them has a row.
    None,
    /// The disk has the rows when it has this batch.
    Batch(u64, DurabilityHandle),
    /// The store takes nothing more.
    Gone,
}

/// The number of a connection; none where there is no link.
fn number(link: &Option<Up>) -> Option<u64> {
    link.as_ref().map(|up| up.number)
}

impl Lane {
    async fn run(mut self) {
        let mut lane = ReliableLaneSender::new(self.peer, self.net.incarnation);
        self.speak(&mut lane).await;
        if self.owed.ended() {
            self.forget_rows(&lane).await;
        }
    }

    /// Bring the frames of the game to the peer, until the game has no more use for the peer or its link ends for good.
    async fn speak(&mut self, lane: &mut ReliableLaneSender) {
        let mut batch: Vec<OutFrame> = Vec::new();
        let mut up: Option<Up> = None;
        let mut stream: Option<quinn::SendStream> = None;
        let mut game_is_here = true;
        loop {
            // A new connection carries everything again that has no acknowledgement.
            let changed = {
                let now = self.link.borrow_and_update();
                (number(&now) != number(&up)).then(|| now.clone())
            };
            if let Some(now) = changed {
                if up.is_some() {
                    lane.on_link_lost();
                }
                stream = None;
                up = now;
            }
            if let Some(ack) = up.as_mut().and_then(|up| up.newest_ack(self.class)) {
                self.retire(lane, ack);
            }
            if let (Some(up), Some(frame)) = (&up, lane.unsent()) {
                if write(up, &mut stream, lane.epoch, frame).await.is_ok() {
                    lane.sent += 1;
                    continue;
                }
                close(&up.connection, CLOSED_STREAM_BROKE);
                if self.link.changed().await.is_err() {
                    return;
                }
                continue;
            }
            if !game_is_here {
                return;
            }
            let room = self.net.outbound_capacity;
            tokio::select! {
                biased;
                changed = self.link.changed() => if changed.is_err() {
                    return;
                },
                () = acknowledged(&mut up) => {}
                got = self.queue.recv_many(&mut batch, room) => {
                    game_is_here = got > 0;
                    if !self.stage(lane, &mut batch).await {
                        return;
                    }
                }
            }
        }
    }

    /// Give the taken frames their numbers, and wait until the disk has the rows of those that must outlive this
    /// process. `false`: the disk takes nothing more, so this lane may say nothing more.
    async fn stage(&self, lane: &mut ReliableLaneSender, taken: &mut Vec<OutFrame>) -> bool {
        let needs_a_row = |frame: &OutFrame| matches!(frame.durability, Durability::Retained);
        let disk = self
            .outbox
            .as_ref()
            .filter(|_| taken.iter().any(needs_a_row));
        // The rounds of all lanes together have a bound, so no count of peers fills the store's queue.
        let _place = match disk {
            Some(_) => self.net.disk_rounds.acquire().await.ok(),
            None => None,
        };
        match self.number(lane, taken, disk) {
            DiskRound::None => true,
            DiskRound::Batch(batch, disk) => {
                disk.wait_durable_through_async(batch).await;
                true
            }
            DiskRound::Gone => {
                tracing::error!(
                    peer = self.peer.0,
                    class = ?self.class,
                    "the store of the kept messages takes nothing more: this lane sends nothing more, because a \
                     message must be on the disk before it goes out"
                );
                false
            }
        }
    }

    /// ★ ONE STAGE, ONE DISK ROUND. The rows of all these frames go into the store under one lock and into one batch.
    /// Under the lock nothing waits for the disk, so one lane never holds up another one.
    fn number(
        &self,
        lane: &mut ReliableLaneSender,
        taken: &mut Vec<OutFrame>,
        disk: Option<&SharedOutbox>,
    ) -> DiskRound {
        let mut disk = disk.map(|disk| lock(disk));
        let mut rows = 0u64;
        for frame in taken.drain(..) {
            let keep = matches!(frame.durability, Durability::Retained) && disk.is_some();
            let sink = disk.as_deref_mut().filter(|_| keep);
            let sink = sink.map(|disk| &mut **disk as &mut dyn OutboxSink);
            match lane.assign_and_retain(self.net.local, self.class, &frame.bytes, keep, sink) {
                Ok(_) => {
                    rows += u64::from(keep);
                    self.owed.owe(self.class, frame.msg_id);
                }
                Err(Unframable) => self.shed(&frame),
            }
        }
        let Some(disk) = disk.as_deref_mut().filter(|_| rows > 0) else {
            return DiskRound::None;
        };
        let batch = disk.submit_barrier();
        // Counted behind the batch that carries them: a boot that sends its rows again waits for this count.
        let stats = &self.net.stats;
        stats
            .outbox_rows_retained
            .fetch_add(rows, Ordering::Relaxed);
        let Some((batch, disk)) = batch else {
            return DiskRound::Gone;
        };
        stats.outbox_batches.fetch_add(1, Ordering::Relaxed);
        DiskRound::Batch(batch, disk)
    }

    /// A frame that no stream can carry. It is refused here, counted and said: it tells nothing about the peer.
    fn shed(&self, frame: &OutFrame) {
        self.waits_no_more(weight(frame.bytes.len()));
        self.net.stats.reliable_shed.fetch_add(1, Ordering::Relaxed);
        tracing::warn!(
            "reliable frame (payload {}) would exceed MAX_STREAM_FRAME_BYTES framed; rejected (counted, not retained)",
            frame.bytes.len()
        );
        push_notice(
            &self.net,
            Inbound::SendShed {
                to: self.peer,
                class: self.class,
                undelivered: frame.msg_id,
                reason: ShedReason::Unframable,
            },
        );
    }

    /// `bytes` of what waited in this lane went, so its door has room for so many again.
    fn waits_no_more(&self, bytes: usize) {
        let _ = self.waits.fetch_sub(bytes, Ordering::Relaxed);
    }

    /// The peer said which frames it has. They leave the lane, and their rows leave the store with its next batch: a
    /// crash before that sends them again, and the game of the peer drops the copies.
    fn retire(&self, lane: &mut ReliableLaneSender, ack: AckEntry) {
        if !lane.concerns(ack.incarnation, ack.epoch, ack.ack_through) {
            return;
        }
        let disk = self.outbox.as_ref().filter(|_| lane.rows > 0);
        let mut disk = disk.map(|disk| lock(disk));
        let sink = disk
            .as_deref_mut()
            .map(|disk| &mut **disk as &mut dyn OutboxSink);
        let before = lane.retry_bytes;
        let retired = lane.on_ack(ack.incarnation, ack.epoch, ack.ack_through, sink);
        drop(disk);
        self.waits_no_more(before - lane.retry_bytes);
        self.net
            .stats
            .reliable_acked
            .fetch_add(retired as u64, Ordering::Relaxed);
        self.owed.taken(self.class, lane.owes());
    }

    /// ★ The peer ended for good, so the rows that this lane still has on the disk are for nobody (F8-15b; the step 1
    /// plan's §3.119 item 3 (c)). They leave the disk in parts. Each part is a disk round of its own, with its place
    /// among the rounds of all lanes, so an ended computer holds up no other one.
    ///
    /// **Example.** A ship's computer ended, and 40 kept words of a hand-over still waited for it. They leave the disk
    /// now. Before, the next start of this node read them and sent them to nobody.
    async fn forget_rows(&self, lane: &ReliableLaneSender) {
        let Some(outbox) = &self.outbox else {
            return;
        };
        for part in lane.kept_rows().chunks(self.net.outbound_capacity) {
            let _place = self.net.disk_rounds.acquire().await;
            let batch = {
                let mut disk = lock(outbox);
                part.iter().for_each(|row| disk.release(row));
                disk.submit_barrier()
            };
            let Some((batch, disk)) = batch else {
                return; // the store takes nothing more
            };
            let batches = &self.net.stats.outbox_batches;
            batches.fetch_add(1, Ordering::Relaxed);
            disk.wait_durable_through_async(batch).await;
        }
    }
}

/// The next acknowledgement over this link; never, where there is no link.
async fn acknowledged(up: &mut Option<Up>) {
    if let Some(up) = up
        && up.acks.changed().await.is_ok()
    {
        return;
    }
    std::future::pending().await
}

/// How a lane stands to the other ones of its peer while both have data that waits for the line: the higher number goes
/// first. The ground's tiles go behind every word of the game.
fn priority(class: MsgClass) -> i32 {
    if class == MsgClass::Bulk { -1 } else { 0 }
}

/// Write one frame at the lane's epoch. The first frame of a connection opens the lane's stream there.
async fn write(
    up: &Up,
    stream: &mut Option<quinn::SendStream>,
    epoch: u32,
    frame: &ReliableFrame,
) -> Result<(), ()> {
    let stream = match stream {
        Some(stream) => stream,
        None => {
            let mut opened = up.connection.open_uni().await.map_err(|_| ())?;
            opened.set_priority(priority(frame.class)).map_err(|_| ())?;
            let kind = opened.write_all(&[STREAM_KIND_DATA]).await;
            kind.map_err(|_| ())?;
            stream.insert(opened)
        }
    };
    write_reliable_frame(
        stream,
        frame.from,
        frame.class,
        frame.incarnation,
        epoch,
        frame.seq,
        &frame.bytes,
    )
    .await
}

#[cfg(test)]
mod tests {
    use vd_core::MsgId;

    use super::*;

    /// The door of a lane with room for `window` bytes and two frames in its queue, and the lane's end of that queue.
    fn a_door(window: usize) -> (Door, mpsc::Receiver<OutFrame>) {
        let (queue, lane) = mpsc::channel(2);
        let door = Door {
            queue,
            waits: Arc::default(),
            window,
        };
        (door, lane)
    }

    /// Give a frame of `payload` bytes. The frame's payload where it comes back, and what waits in the lane then.
    fn give(door: &Door, payload: usize) -> (Option<usize>, usize) {
        let refused = door.give(OutFrame {
            to: NodeId(2),
            class: MsgClass::Bulk,
            bytes: vec![7; payload].into(),
            msg_id: MsgId(0),
            durability: Durability::Ephemeral,
        });
        (refused.err().map(|frame| frame.bytes.len()), door.waits())
    }

    /// ★ THE ONE BOUND OF A LANE STANDS AT ITS DOOR. Two parts of a tile fill the window to its last byte, and the next
    /// message comes back whole. An empty lane takes a message heavier than the window, so none waits for ever.
    #[test]
    fn a_frame_that_passes_the_window_comes_back_and_an_empty_lane_takes_each_one() {
        let (door, mut lane) = a_door(1_000);
        let given = [give(&door, 436), give(&door, 436), give(&door, 0)];
        assert_eq!(given, [(None, 500), (None, 1_000), (Some(0), 1_000)]);
        // The peer took both of them.
        for _ in 0..2 {
            let _ = lane.try_recv().expect("the lane has it");
            let _ = door.waits.fetch_sub(500, Ordering::Relaxed);
        }
        let given = [give(&door, 5_000), give(&door, 1)];
        assert_eq!(given, [(None, 5_064), (Some(1), 5_064)]);
    }

    /// The queue between the game and the lane's task has a place for each of two frames here. A frame that finds no
    /// place, and one for a lane whose task ended, comes back and counts nothing.
    #[test]
    fn a_frame_that_finds_no_place_in_the_queue_counts_nothing() {
        let (door, lane) = a_door(usize::MAX);
        let given = [give(&door, 100), give(&door, 100), give(&door, 100)];
        assert_eq!(given, [(None, 164), (None, 328), (Some(100), 328)]);
        assert!(door.is_open());
        drop(lane);
        assert!(!door.is_open());
        assert_eq!(give(&door, 1), (Some(1), 328));
    }

    /// The ground's tiles go behind every other word toward the same peer.
    #[test]
    fn the_tiles_go_behind_the_words() {
        let words = [
            MsgClass::Control,
            MsgClass::Saga,
            MsgClass::Membership,
            MsgClass::GhostReliable,
        ];
        assert_eq!(words.map(priority), [0; 4]);
        assert_eq!(priority(MsgClass::Bulk), -1);
    }
}
