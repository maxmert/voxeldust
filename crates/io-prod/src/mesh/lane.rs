//! ONE LANE (F8-15a, ruling PH83; the step 1 plan's §3.118 item 3 (c)): everything of one reliable class toward one
//! peer, in its order. A lane has its own queue, its own numbers, its own disk round and its own stream, so it waits
//! for nothing that is not its own.
//!
//! A frame stays in the lane until the peer said that it has it. Where the link ends before that, the frame goes again
//! over the next one, and the peer drops what it had already. What waits in a lane has one bound, the lane's window in
//! bytes, and the lane's door keeps it ([`Door`]): a frame that passes it comes back to the game. So the lane throws nothing
//! away. The game keeps the refused frame, as far as its own room goes ([`vd_sim::runtime::OutboundStagingCap`]). A
//! producer of much data, the ground's tiles, asks first what waits ([`vd_sim::io::Transport::waiting`]).
//!
//! **Example.** A player lands over a slow line. The lane of the ground's tiles waits for the line. The lane of the
//! session's words does not: the word that the player stands on the planet now goes out between two parts of a tile.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use tokio::sync::watch;
use tokio::time::Instant;
use vd_core::NodeId;
use vd_sim::io::{Durability, Inbound, MsgClass, ShedReason};

use super::door::{Door, Given, Waiting};
use super::peer::{CLOSED_STREAM_BROKE, Owed, ReplyPath, Up, close};
use super::{MeshNet, ReliableLaneSender, STREAM_KIND_DATA, Unframable, lock, push_notice};
use crate::outbox::{OutboxSink, SharedOutbox};
use crate::store::DurabilityHandle;
use crate::{AckEntry, OutFrame, ReliableFrame, write_reliable_frame};

/// ★ THE MOST FRAMES OF ONE STAGE: so many get their numbers and their rows under one lock of the store, and wait for one
/// disk round. It bounds no queue. A lane that has more takes its next stage at once.
const A_STAGE: usize = 1_024;

/// What the task of a lane works with.
pub(super) struct Lane {
    net: Arc<MeshNet>,
    peer: NodeId,
    class: MsgClass,
    outbox: Option<SharedOutbox>,
    /// The frames that the game gave to this lane.
    given: Given,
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
    /// Open the lane of `class` toward `peer`, with its task. The game's side of it.
    pub(super) fn open(
        net: &Arc<MeshNet>,
        peer: NodeId,
        class: MsgClass,
        outbox: Option<SharedOutbox>,
        path: &ReplyPath,
    ) -> Door {
        let (door, given) = Door::with(net.reliability.retry_buffer_max_bytes);
        let lane = Lane {
            net: Arc::clone(net),
            peer,
            class,
            outbox,
            given,
            link: path.link.clone(),
            owed: Arc::clone(&path.owed),
        };
        drop(net.handle.spawn(lane.run()));
        door
    }

    async fn run(mut self) {
        let mut lane = ReliableLaneSender::new(self.peer, self.net.incarnation);
        self.speak(&mut lane).await;
        // ★ A lane that ended says nothing more, so it owes nothing: nobody makes room for its words (F8-17c, FOUND by an outside
        // reader). The store of the kept messages can be gone while the link stands and the pictures go on.
        self.owed.waits(self.class, None);
        if self.owed.ended() {
            self.forget_rows(&lane).await;
        }
    }

    /// Bring the frames of the game to the peer, until the game has no more use for the peer or its link ends for good.
    async fn speak(&mut self, lane: &mut ReliableLaneSender) {
        let mut batch: Vec<Waiting> = Vec::new();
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
            self.takes_back(lane, &mut up);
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
            tokio::select! {
                biased;
                changed = self.link.changed() => if changed.is_err() {
                    return;
                },
                () = acknowledged(&mut up) => {}
                got = self.given.queue.recv_many(&mut batch, A_STAGE) => {
                    game_is_here = got > 0;
                    if !self.stage(lane, &mut up, &mut batch).await {
                        return;
                    }
                }
            }
        }
    }

    /// Give the taken frames their numbers, and wait until the disk has the rows of those that must outlive this
    /// process. `false`: the disk takes nothing more, so this lane may say nothing more.
    ///
    /// ★ THE DISK's TIME IS NOT THE LINE's (F8-17c). The pictures of the same link leave room for a frame that waits for the line
    /// too long ([`Pictures`](super::pictures::Pictures)). So these frames wait since the disk has them, and what the peer
    /// says it took of the older ones counts while the disk works.
    ///
    /// **Example.** The disk of System 7's computer is slow and takes half a second for the word that a ship crosses. The line
    /// is free, and the gateway's picture of System 7 stays whole.
    async fn stage(
        &self,
        lane: &mut ReliableLaneSender,
        up: &mut Option<Up>,
        taken: &mut Vec<Waiting>,
    ) -> bool {
        let needs_a_row =
            |waiting: &Waiting| matches!(waiting.frame.durability, Durability::Retained);
        let disk = self
            .outbox
            .as_ref()
            .filter(|_| taken.iter().any(needs_a_row));
        // The rounds of all lanes together have a bound, so no count of peers fills the store's queue.
        let _place = match disk {
            Some(_) => self.net.disk_rounds.acquire().await.ok(),
            None => None,
        };
        let goes = match self.number(lane, taken, disk) {
            DiskRound::None => true,
            DiskRound::Batch(batch, disk) => {
                let durable = disk.wait_durable_through_async(batch);
                tokio::pin!(durable);
                loop {
                    tokio::select! {
                        biased;
                        () = &mut durable => break true,
                        () = acknowledged(up) => self.takes_back(lane, up),
                    }
                }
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
        };
        if goes {
            lane.waits_for_the_line(Instant::now());
        }
        self.owed.waits(self.class, lane.oldest());
        goes
    }

    /// ★ ONE STAGE, ONE DISK ROUND. The rows of all these frames go into the store under one lock and into one batch.
    /// Under the lock nothing waits for the disk, so one lane never holds up another one.
    fn number(
        &self,
        lane: &mut ReliableLaneSender,
        taken: &mut Vec<Waiting>,
        disk: Option<&SharedOutbox>,
    ) -> DiskRound {
        let mut disk = disk.map(|disk| lock(disk));
        let mut rows = 0u64;
        for Waiting { frame, part, .. } in taken.drain(..) {
            let keep = matches!(frame.durability, Durability::Retained) && disk.is_some();
            let sink = disk.as_deref_mut().filter(|_| keep);
            let sink = sink.map(|disk| &mut **disk as &mut dyn OutboxSink);
            match lane.assign_and_retain(self.net.local, self.class, &frame.bytes, keep, sink) {
                Ok(_) => {
                    rows += u64::from(keep);
                    lane.parts.push_back((part, None));
                    self.owed.owe(self.class, frame.msg_id);
                }
                Err(Unframable) => self.shed(&frame),
            }
        }
        debug_assert_eq!(
            lane.parts.len(),
            lane.retry.len(),
            "one part for each kept frame"
        );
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

    /// What the peer said last over this link, where it is news.
    fn takes_back(&self, lane: &mut ReliableLaneSender, up: &mut Option<Up>) {
        if let Some(ack) = up.as_mut().and_then(|up| up.newest_ack(self.class)) {
            self.retire(lane, ack);
        }
    }

    /// The peer said which frames it has. They leave the lane, so its door has their room again, and their rows leave the
    /// store with its next batch: a crash before that sends them again, and the game of the peer drops the copies.
    fn retire(&self, lane: &mut ReliableLaneSender, ack: AckEntry) {
        if !lane.concerns(ack.incarnation, ack.epoch, ack.ack_through) {
            return;
        }
        let disk = self.outbox.as_ref().filter(|_| lane.rows > 0);
        let mut disk = disk.map(|disk| lock(disk));
        let sink = disk
            .as_deref_mut()
            .map(|disk| &mut **disk as &mut dyn OutboxSink);
        let retired = lane.on_ack(ack.incarnation, ack.epoch, ack.ack_through, sink);
        drop(disk);
        drop(lane.parts.drain(..retired));
        debug_assert_eq!(
            lane.parts.len(),
            lane.retry.len(),
            "one part for each kept frame"
        );
        self.net
            .stats
            .reliable_acked
            .fetch_add(retired as u64, Ordering::Relaxed);
        self.owed.taken(self.class, lane.oldest());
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
        for part in lane.kept_rows().chunks(A_STAGE) {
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
    use super::*;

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
