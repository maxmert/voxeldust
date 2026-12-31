//! THE HONESTY COUNTERS: one field per condition this shard tolerates but must never suffer
//! silently.
//!
//! Owns: the counter surface itself, and nothing else. A drop, a refusal, a stale fence, a
//! degraded conversion — each has a name here, so "it worked" and "it silently did not" are
//! distinguishable from outside the process.
//!
//! Does NOT own: any of the code that increments it. Every lane bumps its own counters from its own
//! module, which is why a new tolerated condition costs one line here and one line there, and why
//! no lane can hide a discard behind a bare `continue`.

use bevy_ecs::prelude::Resource;
use vd_core::collections::DetHashMap;
use vd_core::entity_kind::EntityKind;

/// Counters for conditions that are tolerated but must never be silent.
#[derive(Resource, Clone, Debug, Default, PartialEq, Eq)]
pub struct StubStats {
    /// Attach requests that arrived before the realm lease was granted; the
    /// gateway retries attach until it sees `SessionAttached` (at-least-once).
    pub attaches_deferred: u64,
    /// Inter-shard frames that failed to decode at ingress (a malformed/garbage
    /// gateway→shard or directory-reply payload). Tolerated — the frame is dropped,
    /// never mis-applied — but counted so a decode regression is observable rather
    /// than log-only (ROB-E2E-1; mirrors the gateway's `undecodable`). 0 in any
    /// healthy run.
    pub undecodable: u64,
    /// `OpenInputSlot` arrived before this shard holds its realm lease — BUFFERED + counted
    /// (Stage B2; was a permanent drop, the reproduced fence-7 strand of rehome_one_mechanism
    /// §4v). The gateway emits `OpenInputSlot` exactly once (at `apply_commit`) and the saga is
    /// forward-only past `Committed`, so the buffered slot is drained at the lease affirm
    /// (`drain_pending_input_slots`) — the adopt completes late instead of never. The post-marker
    /// INPUT buffer the gateway take-drained in the same window can still shed (that half stays
    /// DEFERRED D-8/D-29). 0 in a run where the dest realm lease precedes the commit.
    pub input_slots_deferred: u64,
    /// Buffered `OpenInputSlot`s DRAINED at the lease affirm (Stage B2) — each one is an adopt
    /// that the pre-B2 posture would have stranded permanently. Pairs with
    /// `input_slots_deferred`: a deferred count with no matching drain is a lease that never
    /// landed (the realm never came up), which the RLM/SL7 work owns.
    pub input_slots_drained: u64,
    /// `OpenInputSlot` carrying a fence BELOW the dot's session fence — a replay or a
    /// partitioned old gateway; dropped + counted, input never re-armed (the day-one
    /// stale-gateway-drop rule, `wire::session_flow`). 0 in a healthy run.
    pub input_slots_stale: u64,
    /// `OpenInputSlot` carrying a NON-Entity transfer subject (1c.8): the dest only ADOPTS an
    /// `Entity` transfer, so a Realm/Session/Ship subject is a counted no-op (no extraction
    /// panic, no adopt). 0 in a healthy Entity-transfer run.
    pub input_slots_malformed: u64,
    /// ★ `OpenInputSlot`s that took a player that a re-home landed here with no client (F4, ruling PH50; the step 1 plan's
    /// §3.77 item 6, THE JOIN): the body goes under the session's key, so one player has one body.
    pub input_slots_joined: u64,
    /// The `resume_from_seq` of the most recent HONORED `OpenInputSlot` — the watermark this
    /// shard last opened a transfer-dest input slot at. Observability latch (NOT a counter): it
    /// makes the gateway-EMITTED resume value visible to the cross-cut conservation gate (the
    /// emitted value must equal the client's own CUT_MARKER seq, threaded through the real saga —
    /// D-28), and is the operational answer to "what seq did this shard resume a handed-off
    /// session at". `None` until the first honored slot.
    pub last_input_slot_resume: Option<u64>,
    /// 1d.1 entity-state crossings APPLIED (`StubCrossing` pose stored on the adopted dot, first
    /// delivery of a `(transfer, step)`). The headline 1d.1 counter.
    pub crossings_applied: u64,
    /// Crossings BUFFERED because the adopt grant had not flipped yet — drained + applied at the
    /// flip (the crossing, emitted at CAS, races ahead of the dest's adopt under the 1c.8
    /// promote-before-demote model). 0 only if every crossing arrived after adopt.
    pub crossings_buffered: u64,
    /// Crossings DROPPED for a fence below the dot's recorded authority fence (fence rule 1 — a
    /// stale leftover from a superseded transfer). 0 in a healthy single-transfer run.
    /// ★ Slice 2's part 2d (the step 1 plan's §3.68 item 4): also a crossing refused because a newer one waits for the
    /// dot, and a waiting crossing that gave its place to a newer one.
    pub crossings_stale: u64,
    /// ★ Crossings REFUSED because this shard cannot read the occupant's records (S1.9 part 2; the step 1 plan's §3.31
    /// item 4: no kind, over the kind's cap, a blob that does not parse or lacks a record, a required tag this binary
    /// does not know, a figure that is not a finite number of at least nought). The occupant is not adopted and nothing
    /// takes a default (HR2). 0 in a healthy run.
    pub crossing_records_refused: u64,
    /// ★ Durable crossings REFUSED because the thing's kind has no row on the table of kinds (PH33; the step 1 plan's §3.33
    /// item 1; `stub::kinds`): not adopted, not buffered, not acked, its bytes never read. 0 in a healthy run.
    pub crossing_kind_refused: u64,
    /// ★ Durable crossings the SOURCE kept back because the thing's kind has no row on the table of kinds (the step 1 plan's
    /// §3.35; `stub::kinds::crosses`): no request, no latch, no re-drive; the dwell armed, so the source decides again once
    /// per dwell, and each decision counts. 0 in a healthy run: today only players and hulls are durable things.
    pub crossing_kind_held: u64,
    /// ★ Ticks in which the law found an occupant whose own state had not landed and did not step it (PH33; §3.33 item 2):
    /// one count for each such occupant at each tick of the walkers' pass. 0 in a healthy run (a destination's slot is a
    /// ghost until its bytes land, and a ghost is not stepped).
    pub occupants_without_state: u64,
    /// ★ Flushes for an occupant whose own state had not landed (PH33; §3.33 item 2): nothing to hand over, so nothing is
    /// shipped; the saga times out and aborts, and the source keeps the thing. 0 in a healthy run.
    pub flush_without_state: u64,
    /// `Transfer` envelopes whose payload kind 1d.1 does not consume (`InitialSpawn` /
    /// `TransientBatch`) — a counted no-op, never a panic. 0 in a 1d.1 crossing run.
    pub crossings_unhandled: u64,
    /// FAULT (observability): subject evaluations whose pose frame named a realm this shard does not host,
    /// so the DERIVED containment prior resolved to nothing and the stored-only (pre-fix) prior was used.
    /// Nonzero means a rebind upstream safe-degraded and those subjects can still flap at a boundary.
    pub containment_prior_unhosted: u64,
    /// `Transfer` envelopes carrying a `universe_epoch` that does NOT match this shard's current
    /// clock epoch — REFUSED at ingress (never applied, never buffered, never acked). The
    /// transfer_protocol §3.3 fail-safe: "a leg whose epoch_id mismatches the current epoch is
    /// discarded, not resumed — no entity placed at a stale celestial position" (the R6/R7
    /// epoch-reset class the rebuild exists to kill). The source stamps `clock.epoch` on every
    /// envelope; pre-this-gate the field was carried-but-unread at the receiver. Mirrors the
    /// follower clock's `epoch_mismatches` counted-ignore. 0 in any single-epoch run (P3 runs one
    /// persisted orchestrator epoch that never resets mid-run); becomes load-bearing once a clean
    /// re-genesis or a delayed redelivery (the owed redelivering transport) can carry a prior-epoch
    /// envelope across a restart. `schema_version` version-floor validation rides the TLV-blob
    /// handshake owed at D-31 (a distinct, deliberately-deferred concern).
    pub crossings_epoch_mismatch: u64,
    /// SOURCE self-fence redeliveries that found the dot ALREADY demoted to a Ghost — a counted
    /// no-op (the idempotency guard's taken arm). 1d.4b retains the source as a Ghost instead of
    /// `dots.remove`, so a second foreign-owner reply must NOT re-demote; this proves the guard.
    pub self_fence_skipped: u64,
    /// ★ F6-1, THE SHARD'S GUARD (ruling PH55; the step 1 plan's §3.86 item 4): Demotes that met a copy that does not
    /// simulate here at an older fence, so the copy took the Demote's fence (a Promote or a crossing of an older fence
    /// is late after it). `0` in a run where no order to demote comes before a held Promote.
    pub ghosts_fenced_by_demote: u64,
    /// SOURCE saga-pushed `Demote` (1d.5b.1) received for a NON-Entity subject (Realm/Session/Ship)
    /// — there is no local Entity dot to demote, so the flip is skipped (the `DemoteAck` is still
    /// sent). 0 in a healthy Entity-transfer run (the stub's transfer subject is always an Entity).
    pub saga_demote_no_entity: u64,
    /// DEST saga-pushed `Promote` (1d.5b.3b) received and APPLIED for the first time — the headline
    /// ordered-promote counter. 1d.5b.3b RELOCATED the real `Ghost→Owned` flip here (out of
    /// `apply_crossing`), so this handler does the flip + announces the dest sub + registers the
    /// ghost feed + acks `PromoteAck`.
    pub promotes_confirmed: u64,
    /// DEST saga-pushed `Promote` REDELIVERIES (already-journaled `(transfer, PROMOTE_STEP)`) — a
    /// counted re-ack-only no-op (at-least-once delivery). 0 in a healthy single-delivery run.
    pub promotes_redelivered: u64,
    /// DEST `Promote` (1d.5b.3b) that found NO dot for the subject entity — a counted no-op. 0 in a healthy run (the
    /// crossing creates the dest dot before the Promote round-trip). ★ CORRECTED by F7-1 (ruling PH60; the step 1 plan's
    /// §3.90 item 3): it is answered "no copy" ([`StubStats::promotes_no_copy`]); before, it was acknowledged.
    pub promote_no_dot: u64,
    /// DEST `Promote` (1d.5b.3b) whose crossing pose has NOT yet landed (`STUB_CROSSING_STEP` not
    /// journaled): the flip is SKIPPED (pose-before-promote — never a poseless origin frame); the
    /// saga `Promoting`-timeout re-emits. 0 in the happy path (the crossing precedes the Promote). ★ CORRECTED by F7-1:
    /// it is answered "no copy"; before, it was acknowledged.
    pub promote_before_crossing: u64,
    /// ★ F7-1 (ruling PH60; the step 1 plan's §3.90 item 3 (b)): promotes answered "no copy" — the promote's step is not
    /// done here (no copy, a copy that waits for its grant or for its crossing's bytes, a hull that this realm does not
    /// hold at the promote's fence, a key that names no thing). Each answer is the loose lane's proof at the promote's
    /// step (`TransferAck::PromoteProof`, outcome `NoCopy`, adopt 0); nothing is flipped or journaled. 0 in a healthy run.
    /// Example: the galaxy's shard restarted after a player's commit and holds no copy of the player; it answers each
    /// promote "no copy", and the orchestrator brings the player back to System 7.
    pub promotes_no_copy: u64,
    /// DEST `Promote` that arrived while this shard does NOT hold its realm (a realm self-fence raced
    /// the Promote) — DROPPED as a counted no-op (degrade, never panic), the saga re-drives. 0 in P2
    /// (no realm-revoke producer); reachable only at P8/P10 realm mobility (the re-drive is owed). ★ F8-16b: and each promote
    /// of a loose thing's copy that comes while the realm is paused.
    pub promote_without_realm: u64,
    /// ★ F8-16c (ruling PH83; the step 1 plan's §3.126, rule C-4) — DEST: promotes of a loose thing that came before this computer
    /// read its realm's file, while it held nothing of the hand-over. They get no answer, because the thing can lie in the file;
    /// the orchestrator asks again. Example: the planet's new computer hears of a crate in the tick of its first lease.
    pub promotes_before_the_file: u64,
    /// D-37 forward re-home ADOPTS: a `ReHome` landed the subject Owned at the target — a fresh dot
    /// built from `ReHomeState`, or (see `re_home_flipped`) a held same-entity dot flipped in place.
    /// `> 0` proves CELL-2 recovery actually adopted the re-homed entity.
    pub re_home_adopted: u64,
    /// The SUBSET of `re_home_adopted` where the target ALREADY held a dot for the subject entity —
    /// the retained Ghost its own outward demote left behind (the forward re-home resolves its
    /// target from the flushed pose's frame realm, which on an UPWARD hand-off is the SOURCE realm,
    /// so a dead dest re-homes the entity straight back here). The held dot is FLIPPED in place;
    /// minting a second dot under the synthetic key was the batch-review MAJOR (the orphan Ghost's
    /// hold ran to TTL and the expiry fan broadcast `EntityRemoved` for an entity this shard OWNS).
    pub re_home_flipped: u64,
    /// `ReHome` REDELIVERIES (already-journaled `(transfer, RE_HOME_STEP)`) — a counted re-ack-only no-op
    /// (at-least-once). 0 in a healthy single-delivery run.
    pub re_home_redelivered: u64,
    /// `ReHome` for a subject that names no thing here (no entity, no child's key) — a counted no-op, not journaled and
    /// not acknowledged (`re_home_apply` refuses it). ★ CORRECTED with F7-1 (the step 1 plan's §3.90 item 8): this doc
    /// said "still acks", which the code no longer does. 0 in a healthy run.
    pub re_home_no_entity: u64,
    /// ★ `ReHome`s REFUSED because they carried no bytes (`ReHomeState::PoseOnly`) and this target held no landed state for
    /// the thing (PH33; the step 1 plan's §3.33 item 3): no shard builds a thing from a pose alone. Not journaled, not
    /// acked: the saga times out and aborts. 0 in a healthy run.
    pub re_home_without_state: u64,
    /// ★ `ReHome`s REFUSED because their bytes do not restore the thing (PH33; §3.33 item 3): a kind with no occupant row,
    /// or records that do not read (HR2: never a default). Not journaled, not acked. 0 in a healthy run.
    pub re_home_state_refused: u64,
    /// `ReHome` that arrived while this target does NOT hold its realm — DROPPED as a counted no-op
    /// (degrade, never panic; the re-home target normally holds its realm, committed by the orchestrator).
    pub re_home_without_realm: u64,
    /// `ReHome` adopt carrying a `universe_epoch` that does NOT match this shard's current clock epoch —
    /// REFUSED at ingress (never journaled/adopted/acked). The transfer_protocol §3.3 fail-safe applied
    /// UNIFORMLY to the SECOND pose-placing ingress (the first is the crossing →
    /// [`StubStats::crossings_epoch_mismatch`]); mirrors it exactly. 0 in any single-epoch run (P3 runs one
    /// persisted orchestrator epoch that never resets mid-run); load-bearing once a clean re-genesis or a
    /// delayed redelivery (the owed redelivering transport) can carry a prior-epoch `ReHomeCmd` across a
    /// restart — exactly the player/ship re-home + P7 checkpoint-reload paths that must never place an
    /// entity at a stale celestial position.
    pub re_home_epoch_mismatch: u64,
    /// SOURCE `GhostFlow::Despawn` (1d.5b.3c band-exit) received and TORN DOWN — the retained ghost
    /// `Dot` removed (the ghost lifecycle ENDS; the return-crossing target is gone). Its clients were
    /// told to evict at hold closure already (slice F), so nothing visible changes here. The headline
    /// band-exit teardown counter. (The per-Delta feed counters died with the pose feed, slice F.)
    pub ghost_despawns: u64,
    /// SOURCE `GhostFlow::Despawn` that tore down NOTHING (1d.5b.3c) — no mirror entry AND no retained
    /// ghost dot to remove: an at-least-once REDELIVERY after teardown, or a stale Despawn for an entity
    /// the source has since RE-OWNED (the `Owned` dot is structurally refused — only a retained Ghost is
    /// torn down). A counted idempotent no-op, never a panic. 0 in a healthy single-delivery run.
    pub ghost_despawn_no_host: u64,
    /// DEST band-exit (1d.5b.3c): the owned entity left the overlap band, so the dest emitted
    /// `GhostFlow::Despawn` to the ghost-host and DEREGISTERED the feed (`GhostColliderRegistration`).
    /// The headline band-exit DETECTION counter (the dest half of the source's `ghost_despawns`).
    pub ghost_band_exits: u64,
    /// DEST feed pass skipped a registration whose dot does not simulate here (a copy itself) or
    /// departs (a logout in flight) — a counted no-op that keeps the registration. 0 steady-state.
    /// ★ Since S1.9 part 3 a registration with NO dot is not a skip: it is [`Self::ghost_owner_left`].
    pub ghost_feed_skipped: u64,
    /// ★ DEST (S1.9 part 3; the step 1 plan's §3.48 item 4): the dot of a registration is gone (a logout, or the next
    /// destination deleted its copy here), so the sweep deleted the copy on the source with the registration's own fence
    /// and ended the registration.
    pub ghost_owner_left: u64,
    /// ★ DEST (S1.9 part 3; §3.48 item 3): a registration whose dot simulates but states no reach (not stepped by the law
    /// since its arrival: today a player aboard a hull that flies on its stick, the seat's interim). The copy stays;
    /// counted once a sweep.
    pub ghost_band_unstated: u64,
    /// ★ DEST (F8-8, N4; ruling PH78; the step 1 plan's §3.108 item 3 (c)): a copy whose thing stood farther past the line
    /// that it crossed than the reach that it stated, at the first watch. The sweep deleted the copy on the source with
    /// the registration's own fence and ended the registration.
    pub ghost_band_late: u64,
    /// ★ SOURCE (S1.9 part 3; §3.48 item 5): a delete REFUSED because a return crossing landed on the copy and waits for
    /// its promote (the delete's fence is older than the fence the landing recorded on the dot). The copy stays.
    pub ghost_despawn_refused_landed: u64,
    /// SOURCE: `TransientBatch` envelopes EMITTED (D-7) — one per (dest realm, tick) batch regardless
    /// of item count (G-TIER). The headline transient-egress counter.
    pub transients_emitted: u64,
    /// DEST: transient items ADOPTED as `Arriving` on the FIRST delivery of a `TransientBatch` (the
    /// uncounted mid-flight tier). The headline transient-adopt counter.
    pub transients_adopted: u64,
    /// DEST: transient items REFUSED at adopt — the arriving pose could not be placed in the dest
    /// realm's frame ([`place_arriving_pose`], the SAME receiver-side conversion the durable
    /// crossing and the D-37 re-home run; HR2 — one machinery, policy fan-out, audit :105/:374/:384).
    /// The item is NOT adopted: a counted, logged loss within the Transient class budget (the
    /// durable twin refuses the whole crossing instead, so the source keeps authority). 0 in every
    /// lawful hand-off — the source flushes through `flush_pose_for_dest`, so the pose arrives in
    /// the dest realm's own frame or a direct child's.
    pub transient_arrivals_unplaceable: u64,
    /// DEST: `TransientBatch` REDELIVERIES — the batch is here already, by its row (`(transfer,
    /// TRANSIENT_BATCH_STEP)`) or, where its row left, by a copy that waits or the kept batch (★ slice 2's part 2d) —
    /// a counted re-ack-only no-op (at-least-once). 0 in a healthy single-delivery run.
    pub transients_adopt_redelivered: u64,
    /// DEST: `Arriving→Held` PROMOTIONS on a `TransientDrop` (D-7b: the transient twin of Ghost→Owned,
    /// reachable only after the source released). The headline transient-promote counter.
    pub transients_promoted: u64,
    /// SOURCE: `Held{outbound}` items RELEASED to `Departing` on a `TransientRelease` (D-7b: the source
    /// goes uncounted BEFORE the dest promotes — the clean hand-off, NOT a loss). The source half of
    /// the structural drop-before-promote.
    pub transients_handed_off: u64,
    /// `TransientDrop` (promote) REDELIVERIES (already-journaled `(transfer, TRANSIENT_DROP_STEP)`) — a
    /// counted idempotent no-op (at-least-once). 0 in a healthy single-delivery run.
    pub transient_drop_noop: u64,
    /// `TransientRelease` + `ReleaseComplete` REDELIVERIES (already-journaled
    /// `(transfer, TRANSIENT_RELEASE_STEP)`) — a counted idempotent no-op (at-least-once). 0 healthy.
    pub transient_release_noop: u64,
    /// GROSS transients DROPPED on a realm self-fence — EVERY tier (handover + settled-resident). Ops
    /// visibility only; 0 on the happy path. NOT the loss-budget gate (that reads
    /// `transients_lost_in_handover` — a 1000-resident burst eviction would dwarf a tiny budget here).
    pub transients_dropped: u64,
    /// D-3 Slice 5 — PROACTIVE self-fences: the holder dropped its realm authority because the lease
    /// went un-confirmed past `self_fence_grace_ticks` (a detected partition from the orchestrator). Ops
    /// visibility / partition signal; `0` on the happy path and inert (`self_fence_grace_ticks == 0`).
    pub realm_self_fenced_lapsed: u64,
    /// ★ F8-16c (ruling PH83; the step 1 plan's §3.126, rule C-5): the heads that named this shard for its realm and were too old to
    /// hold it on. The realm is renewed and read again. `0` where no answer waits in a line for longer than the grace.
    pub realm_heads_too_old: u64,
    /// ★ F8-3, THE PAUSE (ruling PH62; the step 1 plan's §3.92): each pause of this shard's realm (its lease unconfirmed
    /// past the grace, or a head that names another holder or no record while the realm held its lease).
    pub realm_paused: u64,
    /// ★ F8-3: each resume (the realm's head named this shard again while the realm was paused).
    pub realm_resumed: u64,
    /// ★ F8-3: each release (the realm's head named another holder while the realm was paused: its loose things went).
    pub realm_released: u64,
    /// ★ F8-3: the owned copies of players that a pause stopped.
    pub copies_paused: u64,
    /// ★ F8-3: the paused copies that their own heads made owned again.
    pub paused_copies_resumed: u64,
    /// ★ F8-3: the paused copies that their own heads fenced (another holder at a newer fence: a ghost of it now).
    pub paused_copies_fenced: u64,
    /// ★ F8-3: the heads of a paused copy that left it paused (a fence that is not newer).
    pub paused_copies_kept: u64,
    /// ★ F8-3: the hulls' leases that a pause put into the paused set of the realm's children.
    pub hulls_paused: u64,
    /// ★ F8-3: the paused hulls whose own heads gave this realm the lease again.
    pub paused_hulls_resumed: u64,
    /// ★ F8-3: the paused hulls released (their own heads named another holder at a newer fence).
    pub paused_hulls_released: u64,
    /// ★ F8-3: the flushes that a paused realm did not answer (its hand-over waits, re-drives or ends by its own rules).
    pub flushes_paused: u64,
    /// ★ F8-3 (the step 1 plan's §3.92 item 8): the ticks after a resume whose frames waited for the paused copies' own
    /// answers (no row and no notice left the shard).
    pub frames_held_for_copies: u64,
    /// ★ F8-3 (§3.92 item 8): the picture's waits that ended one cadence after the resume while a copy still waited.
    pub picture_wait_ended_unanswered: u64,
    /// ★ F8-13 (ruling PH83; the step 1 plan's §3.114 part (b)): the ticks after a resume whose window lanes waited for
    /// the paused children's own heads (no placement of a child and no relay left the shard).
    pub windows_held_at_resume: u64,
    /// ★ F7-2 (ruling PH64; the step 1 plan's §3.94 item 3 (a)): the reads of a paused thing's own head that a released
    /// realm sent (at the release, and again at each recheck until the thing's answer came).
    pub release_heads_asked: u64,
    /// ★ F7-2: the heads of a paused thing at a released realm that left it paused (this shard, a fence that is not
    /// newer, or no record of a hull): the only copy that the directory knows.
    pub release_heads_kept: u64,
    /// ★ F7-4 (ruling PH66; the step 1 plan's §3.96 item 3 (c)): the owned copies of players that their own head fenced
    /// (the head named another holder at a newer fence, and no crossing of the thing was in flight here).
    pub stale_copies_fenced: u64,
    /// ★ F8-16a (the step 1 plan's §3.124 item 6): the copies that a word of their new owner fenced, because it came
    /// before the order to demote.
    pub copies_fenced_by_new_owner: u64,
    /// ★ F7-4: the hulls that this realm held by a lease at an older fence than their head's, released at the head.
    pub stale_hulls_released: u64,
    /// ★ F7-4: the heads of a thing at a newer fence on another holder that the rule left to the crossing in flight
    /// here (its own order comes).
    pub stale_heads_in_flight: u64,
    /// HANDOVER-attributable LOSS per kind (D-7b.3): on a realm self-fence, ONLY transients in a
    /// hand-over (`TransientStatus::hand_over` — emitted/Departing/Crossing source items + Arriving dest
    /// items) are an in-flight transfer LOSS bucketed here; a settled `Held{outbound:None}` dropped on
    /// eviction is a resident-eviction event, OUT of transfer-budget scope. The `verify_transient_
    /// loss_budget` gate compares this per-kind count to the kind's `LossBudget` — so a mixed-kind
    /// burst can never spuriously trip a single-kind budget. `DetHashMap` (fixed-seed → deterministic).
    pub transients_lost_in_handover: DetHashMap<EntityKind, u64>,
    /// D-7d — transients dropped by `on_transient_abandon` (the dead-DEST resolution: the dest died
    /// mid-handoff, so the source's retained copy is dropped as an ACCOUNTED loss). 0 on the happy path
    /// and on a dead-SOURCE resolution (which self-promotes, no loss); `> 0` is the DEST-kill cell's
    /// anti-vacuity proof. Each increment ALSO feeds `transients_lost_in_handover` (the SAME budget the
    /// realm self-fence feeds, DRY) — so `verify_transient_loss_budget` sees a deterministic, named loss.
    pub transients_departure_cancelled: u64,
    /// R-6d3c — transients DISCARDED at the DEST by `on_transient_discard` (the source died in
    /// `BatchHandoff::AwaitAdopt` PRE-adopt, so a late-replayed `Arriving` copy is removed as an ACCOUNTED
    /// loss + the adopt is poisoned). 0 on every happy path and on a RESTART recovery (which adopts
    /// normally); `> 0` is the never-restart cell's anti-vacuity proof. Each increment WITH A DECODABLE
    /// kind also feeds `transients_lost_in_handover`; a corrupt-tag item is removed + counted HERE but NOT
    /// attributed (the `from_tag` Err arm — HR2, never decode-to-default).
    pub transients_discarded_source_crash: u64,
    /// CA-1 S3/S4 — DEST: `BatchAdopted` acks RE-DRIVEN by `redrive_pending_adoptions` (one per DISTINCT
    /// `Arriving` batch per tick). The LIVENESS half of the over-discard guarantee: it keeps re-presenting
    /// the adopt evidence to the orchestrator so a transiently-lost single ack never strands the batch. `> 0` whenever a batch sits `Arriving` for more than the initial adopt tick.
    pub batch_adopts_redriven: u64,
    /// CA-1 S3 — SOURCE: `ReSolicitBatch` liveness probes RECEIVED (a counted NO-OP — the probe's signal was
    /// its SEND outcome at the orchestrator, not this handler). ★ A TOMBSTONE since slice 2's part 2f: nothing sends the
    /// probe, so this counts 0 in a cluster of one build. The question that took its place has its own counters
    /// (`transient_re_solicits_*`).
    pub re_solicits_received: u64,
    /// Slice 3e — DURABLE geometric crossings REQUESTED: `evaluate_realm_boundaries` committed a durable
    /// entity across an `Authority` boundary and emitted ONE `CrossingRequest` (latched in
    /// `RequestInFlight`). The headline durable-trigger counter. `0` in prod through P3 (empty registry).
    pub crossings_requested: u64,
    /// Slice 3e — durable crossings SUPPRESSED because the subject was already latched in-flight (a second
    /// `should_commit` edge before the saga terminal cleared the latch). Proves exactly-one-request. `0`
    /// steady-state.
    pub crossings_suppressed_in_flight: u64,
    /// Slice 3f-D4 — a STRANDED durable latch RE-DRIVEN by `redrive_stranded_crossings`: a
    /// delivered-but-unresolved dest (`head(Realm(to))` absent — e.g. an UNHOSTED realm on a static
    /// cluster, D-WORLD-2) left the `RequestInFlight` latch standing with no rising edge to re-emit
    /// it, so the per-tick latch-scan re-emitted the SAME `CrossingRequest` once `local_tick -
    /// last_commit_tick >= request_ttl_ticks`. ARMED in every launcher/fixture since the D-WORLD-2
    /// cure (`0` only in disarmed unit rigs); `0` on every happy path (the saga terminal clears the
    /// latch before the ttl elapses).
    pub crossings_redriven: u64,
    /// D-WORLD-2 cure — stranded latches ABORTED LOCALLY on re-drive EXHAUSTION: the latch stood
    /// through `crossing_redrive_budget` re-drives with no saga terminal (the dest never resolved),
    /// so the source took the pre-CAS abort itself ([`abort_crossing_latch`]): latch cleared, attempt
    /// bumped, containment cooldown armed — the entity stays simulated at the source and its NEXT
    /// crossing fires. `0` on every happy path and while `request_ttl_ticks == 0`; a non-zero value
    /// is a realm the cluster genuinely could not resolve for a whole `(budget+1)·ttl` window.
    pub crossings_exhausted: u64,
    /// ★ F4 (ruling PH50; the step 1 plan's §3.79, G-TRUE-REQUEST) — crossing requests TAKEN BACK at their expiry, because
    /// they are not true any more: the shard's own scan finds the thing in another realm than the one that the request
    /// names. Example: a player flies out toward a galaxy whose shard is dead, turns round and stands in System 7 again.
    /// `0` where nothing turns back while it waits for an answer.
    pub crossings_taken_back: u64,
    /// Slice 3e (robustness, goal-audit L4) — a Durable-TAGGED subject reached the durable crossing arm with no
    /// session: DEGRADED (counted, emitted nothing) instead of panicking. Two senders: the held-transient loop (a
    /// kind/loop mismatch — e.g. a mis-tagged batch item from a peer), ★ and a body with no client that stands
    /// outside its realm, once a tick until its input slot joins it (F4; the step 1 plan's §3.78). `0` in a
    /// well-formed mesh with no re-home.
    pub crossing_durable_no_session: u64,
    /// Slice 3e — TRANSIENT geometric crossings REQUESTED: a transient committed across an `Authority`
    /// boundary and emitted a `TransientCrossingRequest` (the batched-grant path). `0` in prod through P3.
    pub transient_crossings_requested: u64,
    /// Slice 3e — `RequestInFlight` latches CLEARED by a saga terminal at the SOURCE: `on_saga_demote` on a
    /// durable COMMIT, or a `CrossingAborted` demux on a pre-CAS abort. Proves the POSITIVE (never-TTL)
    /// clear. `0` until a triggered crossing resolves.
    pub crossing_latches_cleared: u64,
    /// Slice 3e — SOURCE `TransientCrossingGrant`s APPLIED: a granted transient flipped `Held → Crossing`
    /// so `emit_transient_batch` ships it. `0` in prod through P3 (no transient crossings triggered).
    pub transient_grants_applied: u64,
    /// Slice 3e — `TransientCrossingGrant` counted NO-OPS: an unknown transient OR one already flipped (a
    /// redelivery after the flip). `0` in a healthy single-delivery run.
    pub transient_grant_noop: u64,
    /// Slice 3e — `TransientCrossingGrant` for a NON-Entity subject (Realm/Session/Ship) — a counted no-op.
    /// `0` in a healthy run (a transient crossing subject is always an Entity).
    pub transient_grant_no_entity: u64,
    /// ★ D-PHYS-1 (jjj)'s cure (ruling PH46): a `TransientCrossingGrant` whose batch is not the id of the thing's
    /// own stay (`transient_batch_id` of the thing, this realm, its fence and the copy's stay) — a late grant of an
    /// earlier hand-over, or one minted at another fence. It never moves the thing (C3): a counted no-op.
    pub transient_grant_other_stay: u64,
    /// ★ (jjj)'s cure: a `TransientCrossingGrant` reached a shard with no realm lease, so it cannot derive its
    /// stay's id (a self-fenced shard dropped its loose things anyway) — a counted no-op. `0` in a healthy run.
    pub transient_grant_no_lease: u64,
    /// ★ (jjj)'s cure: a Transient-TAGGED subject reached the transient crossing arm from the dot lane, which
    /// carries no stay (the twin of `crossing_durable_no_session`): DEGRADED — counted, nothing emitted. `0` in a
    /// well-formed shard.
    pub crossing_transient_no_stay: u64,
    /// ★ (jjj)'s end, rule E-2 (ruling PH46; the step 1 plan's §3.58): a `TransientCrossingGrant` whose id the stay of
    /// a thing AT REST gives (the thing rested between its request and its grant). The thing takes the id as its stay
    /// and stays at rest, and a batch with no item ships at the next emit, so the saga that waits for it ends.
    pub transient_grant_at_rest: u64,
    /// ★ (jjj)'s end, rules E-1 and E-2: `TransientBatch` envelopes that carry NO item (the emit refused the thing, or
    /// a resting thing's own grant). Each is also counted in `transients_emitted`.
    pub transient_batches_with_no_thing: u64,
    /// ★ (jjj)'s end, rule E-3 — DEST: batches applied for the first time from which no item was adopted (the batch had
    /// none, or each item was refused). Each is kept and acknowledged at each tick until its promote, its discard or
    /// the realm's self-fence (its re-acknowledgements are counted in `batch_adopts_redriven`).
    pub transient_batches_kept: u64,
    /// Slice 3e — `CrossingAborted` for a NON-Entity subject — a counted no-op. `0` in a healthy run.
    pub crossing_abort_no_entity: u64,
    /// Slice 3e — `CrossingAborted` whose transfer id did NOT match the subject's current latch (a stale
    /// abort for a superseded / re-latched crossing) — a counted no-op, the latch is preserved. `0` healthy.
    pub crossing_abort_stale: u64,
    /// Step 5 slice A — `ChildLive` bits RECEIVED and upserted (fresh by `(fence, at)`).
    pub child_live_received: u64,
    /// Step 5 slice A — `ChildLive` bits DROPPED as mis-routed (the sender's parent link does not
    /// lower to this realm). Never normal.
    pub child_live_misrouted: u64,
    /// Step 5 slice A — `ChildLive` bits DROPPED as stale by `(fence, at)` (a reorder or a deposed
    /// incarnation). Expected under datagram reorder; a flood means a zombie.
    pub child_live_stale: u64,
    /// Lane cure (findings 0/43, up half) — `ChildLive` bits DROPPED because the sender does not match
    /// the directory's record for that child in [`ChildRealmNodes`] (fail closed; each refusal arms a
    /// head re-read). Expected transiently across a child's spin-up or re-home (up to one cadence);
    /// a flood means a zombie incarnation still beating from its old node.
    pub child_live_unattested: u64,
    /// Lane cure (finding 37) — demands REFUSED by [`push_demand`]'s structural gate: a demand this
    /// shard emits names its OWN realm (the Empty self-report) or a DIRECT CHILD (the AoI union) —
    /// SL7's two allowed shapes — and anything else is refused here, counted, one place (HR3).
    /// Non-zero exactly while an OUTWARD crossing's keep-alive window stands (the dest is the parent,
    /// which stays alive through arm B + `ancestor_close` instead — measured by the return-crossing
    /// gate).
    pub demand_refused_not_own_or_child: u64,
    /// A pose ARRIVED here in a frame this shard cannot measure — neither its own nor one of its DIRECT
    /// CHILDREN — so the crossing / re-home was REFUSED and the entity was NOT placed
    /// (`place_arriving_pose`). The commonest cause is a mis-routed hand-off: a sibling handing an
    /// occupant straight to a sibling, which no parent authored and which therefore has no meaning here.
    /// It used to be silent — the old ingress swallowed the error and kept the number under a new label,
    /// so the entity landed at whatever that number happened to mean in the wrong space. `0` healthy.
    pub arrivals_unplaceable: u64,
    /// ★ AN ARRIVAL PLACED ONCE MORE (F8-16a; the step 1 plan's §3.124 item 4): the word that gives a waiting thing to
    /// this realm came later than the realm's window after its record, so the record was placed again with the seam's
    /// place of the window's oldest tick. `0` in a run where no hand-over takes longer than the window.
    pub arrivals_placed_again: u64,
    /// ★ THE TICKS THAT THINGS DID NOT LIVE (F8-16b; [`crate::stub::beside`]): their realm paused, or its computer hung for
    /// longer than the window, and each of them went on beside the body that holds it. The sum over the things that a body
    /// held. `0` in a run with neither.
    pub ticks_beside: u64,
    /// The region roster says the hand-off destination is one of MY DIRECT CHILDREN, but the ephemeris
    /// could not express the outgoing pose in it — a genuine internal contradiction (typically a dot
    /// carrying a stale frame that is neither mine nor a child's). The hand-off is REFUSED, so this shard
    /// keeps authority and the saga aborts. Distinct from the ordinary upward case, which is not an error
    /// at all and never reaches the conversion. `0` healthy.
    pub flush_unplaceable_child: u64,
    /// A LOGIN offered a spawn pose measured in a frame that is not this realm's, so the avatar was born at
    /// the origin instead of somewhere arbitrary. Two ways to earn this, both real: a login routed to a
    /// shard that is not the realm the account's stored position is in (a static cluster attaches every
    /// login to one fixed shard, so this is expected there and harmless), or a stored pose left over from
    /// when poses were universe-absolute. It used to be neither refused nor counted — the pose was
    /// relabelled into this shard's frame and the player appeared wherever that number happened to fall.
    pub spawn_poses_refused: u64,
    /// Hand-offs whose occupant pose named a realm this shard does not author. Never normal: it means a
    /// stale frame label reached the crossing path, where it would otherwise have chosen the frame the
    /// arithmetic happens in.
    pub flush_anchor_not_own: u64,
    /// Hand-offs REFUSED at the flush because the re-read pose is no longer inside the DESTINATION
    /// region (the entry decision went stale between the scan and the flush drain — a fast occupant
    /// left before the pose shipped). The saga aborts pre-commit and this shard keeps authority; a
    /// pass-through costs one aborted saga instead of a committed mislanding (Stage B1, §4v cure 1).
    /// ★ F6-3: a hull's flush asks it on the hull's led point, and each refusal is answered at once.
    pub flush_stale_entry: u64,
    /// Hand-offs REFUSED at the flush because this shard's OWN region would still hold the re-read
    /// pose (the departure decision went stale — the occupant came back inside before the pose
    /// shipped). The same shape as `flush_stale_entry`, for the flap's mirrored half. ★ F6-3: a hull's
    /// flush asks it on the hull's led point, and each refusal is answered at once (the kept flushes of
    /// D-TERRAIN-5 item 15, with their three counters, are gone).
    pub flush_stale_exit: u64,
    /// ★ F6-3 (the step 1 plan's §3.86 item 6): flushes that this shard ANSWERED at once with a refusal, because the
    /// scan's own question about the thing — its place, or a hull's led point — no longer says that it leaves for the
    /// flush's realm. The orchestrator aborts the hand-over; nothing is kept here. `0` in a run with no turn-back.
    /// ★ F8-16c (rule B-10): and the flushes of `flushes_late`.
    pub flush_not_true_answered: u64,
    /// Placement-book selections that MISSED: a consumer asked the ledger for an instant outside the
    /// retained window (or an anchor with no books). Every miss is a degrade the lane handles loudly —
    /// a skipped subject, a refused arrival, a dropped relay batch — never a silently substituted
    /// nearby instant. 0 in any healthy run (the placement arc's S2 gate).
    pub placement_book_miss: u64,
    /// ★ The boarding's diagnosis (2026-11-22): every refused containment verdict, a ship region asked, a ship holding.
    pub containment_verdict_refused: u64,
    pub containment_ship_asked: u64,
    pub containment_ship_member: u64,
    /// ★ F8-16c (rule B-13): the indexes of the moving children that the scan made, one for each different pair of ticks at which
    /// its things were read. A healthy realm makes one to three in a tick.
    pub containment_mover_indexes: u64,
    /// Containment questions refused because the two frames do not count in the same unit — the ladder's
    /// own refusal, arriving at the scan (slice S8).
    ///
    /// ★ WHY THIS EXISTS AT ALL. The scan safe-degrades EVERY frame refusal to "not a member", which is
    /// right for the refusals it was written for: a frame the book cannot place is genuinely not a
    /// container. A CROSS-UNIT refusal is a different thing — it means "I cannot say" — and degrading it
    /// to a definite "no" would hand an occupant to the wrong realm silently, which is the one failure
    /// this whole coordinate mechanism exists to prevent. The degrade is UNCHANGED, because a wrong
    /// answer is not improved by a panic; what changes is that the reason is now countable instead of
    /// invisible. 0 on every path today, and it stays 0 until the galaxy and universe frames light up.
    pub cross_tier_refused: u64,
    /// Cross-shard clock skew CLAMPED to the head: a message-carried instant fell outside this shard's
    /// retained window — AHEAD (two followers observe the same ClockSync broadcasts at different
    /// arrival phases) on any lane, or EITHER direction on the ARRIVING hand-off lane (a retained,
    /// retried envelope's stamp never changes, so its age grows with every redelivery). The receiving
    /// lane read its world of NOW — the head book, the pose re-stamped to the head's instant, the same
    /// one-instant rule the flush follows and the same "an occupant rides its realm" answer the
    /// up-observation ride measurement pinned. MEASURED at process tier (2026-08-14): the demand
    /// round-trip's fly-out wedged on exactly this before the clamp (refused at `head−345` ticks, once
    /// per redelivery, forever). Counted, never silent; the widest skew rides the per-direction
    /// gauges below. A stale RELAY datagram still drops loudly (`placement_book_miss`).
    pub placement_skew_clamped: u64,
    /// The widest FORWARD (ahead-of-the-head) skew clamped, in ticks — the `span_ahead` measurement
    /// the placement arc owed: how far a sender's ClockSync arrival phase has led this receiver's.
    /// One direction per gauge (batch review: one two-directional magnitude destroyed exactly this
    /// measurement — the arrival lane's redelivery staleness dominated it).
    pub placement_skew_ahead_max_ticks: u64,
    /// The widest BACKWARD (behind-the-window) staleness clamped, in ticks — the ARRIVING hand-off
    /// lane only (a retained, retried envelope's stamp never changes, so its age grows per
    /// redelivery; the relay lane drops stale datagrams loudly instead of clamping them).
    pub placement_skew_behind_max_ticks: u64,
    /// The WIDEST latch→flush staleness observed on this shard, in ticks: at each pose flush, the gap
    /// between this shard's clock and the flushed pose's stamp. A latched dot's stamp is FROZEN at the
    /// latch (`readvance_dots` deliberately skips it), so this gap is exactly how far the world's moving
    /// placements have swept under the departure/entry decisions the flush re-validates — the error is
    /// `gap × tick_dt × v(fastest mover)` against the containment inset. (The mover speed was quoted
    /// here as 7.68 m/s, an inner-planet figure from the retired compressed geometry; THE world's
    /// planets now orbit at true Keplerian speeds, four orders larger, and the speed is `f(seed)`
    /// besides — `crossing_e2e` derives it at the point of failure instead.) The S0 measurement of the frozen-flush-instant defect; the crossing e2e pins
    /// it to 0 once the flush re-reads the world at the CURRENT placement book (the S2 fix).
    pub flush_stamp_gap_ticks_max: u64,
    /// ★ THE LONGEST GAP STEPPED AT AN ARRIVAL (S1.9 part 1; the step 1 plan's §3.29 item 5), in ticks: the ordinary steps
    /// this realm took to carry an arriving walker or hull from its record's tick to its own tick, by its own law. A
    /// reading: the gap the cluster's crossings leave. (A loose thing that waited for its ground catches up by the same
    /// steps, so its wait is in this reading too: F8-15d, rule W.)
    pub arrival_gap_ticks_max: u64,
    /// ★ AN ARRIVAL WHOSE RECORD IS AHEAD (§3.29 items 3 and 4): its record's tick after this realm's tick, so no step of
    /// the gap was taken (the shards' clocks apart).
    pub arrival_ahead: u64,
    /// ★ AN ARRIVAL'S GAP REFUSED (§3.29 items 3 and 4): a gap longer than the ledger's window, not stepped. `0` healthy.
    /// (Or a loose thing's wait for its ground that was longer than the window.)
    pub arrival_gap_refused: u64,
    /// ★ THE STEPS THAT WAITED FOR THEIR GROUND (F8-15d, rule W; the step 1 plan's §3.122): each tick of each body
    /// whose step read a coarser ground while the finer one was on its way from the realm's own store.
    pub ground_waits: u64,
    /// ★ THE HAND-OVERS THAT WAITED FOR A STEP (F8-15d, rule W): each tick in which the record of a thing did not
    /// leave, because the thing waits for its ground and its record speaks at an older tick. ★ F8-16a: and each question
    /// for a loose thing's batch that has not left yet (the emit ships it after the tick's steps).
    pub hand_overs_waited: u64,
    /// A row in this shard's OWN client-edge emit whose pose label could not be restated into this
    /// shard's own frame — a FOREIGN-LABELLED pose inside a locally-emitted row, i.e. the §4u ghost-feed
    /// corruption made countable. (The entity RELAY lane died in Step 5 slice E; this counter outlives
    /// it because it measures the emit path, not the relay.) EXPECTED non-zero only while the ghost
    /// feed's foreign write survives; slice F deletes that writer and pins this to `0` forever.
    pub entity_rows_foreign_labelled: u64,
    /// A remove message SUPPRESSED because this shard held no realm lease at the permanent stop
    /// (a self-fenced shard tearing down a ghost, a lease race at a detach) — the emit discipline
    /// says an unowned shard is silent, so the removal is withheld, but NEVER silently: each
    /// suppression is a bystander who may keep a frozen figure until the realm's sub teardown or
    /// take-over re-stream reaches them. `0` healthy; non-zero next to a self-fence is the
    /// partition surfacing.
    pub entity_removals_suppressed_no_lease: u64,
    /// THE WINDOW LANE (Slice A, docs/design/window_lane.md §2.3/§2.9) — a window REGISTERED
    /// (a fresh open, or a live id re-used under a new scope). THROUGHPUT.
    pub windows_opened: u64,
    /// THE WINDOW LANE (Slice A, docs/design/window_lane.md §2.3/§2.9) — GAUGE, not a counter:
    /// how many windows this shard currently holds open (refreshed each tick, right behind the
    /// close of the silent ones). The diagnosis surface's "windows_open"; `0` at zero subscribers is the
    /// structural teardown truth (zero sessions ⇒ zero windows).
    pub windows_open: u64,
    /// EGRESS — `WindowFramePart` messages shipped (each tick: one per part to each gateway, and one to each window of lookers whose
    /// realm is a child of this one; the per-realm egress meter the owner-approved design names in §4.5 Topic 1).
    pub window_frames_sent: u64,
    /// EGRESS — authored child rows shipped inside `WindowFramePart`s (the row-volume meter beside
    /// the message meter: each child that moves once a tick to each gateway — §2.13).
    pub window_frame_rows_sent: u64,
    /// EGRESS — `WindowBody` statements shipped (send-on-change + on-open, NEVER per-tick; a
    /// steady non-zero rate here means a look/marker source is flapping).
    pub window_bodies_sent: u64,
    /// THE STAR CATALOGUE's parts stated (S11). Expected to reach a small number per subscriber and
    /// STOP: a sky that does not change is stated once. A counter that keeps climbing on a static world
    /// means the generation is not holding, and the client is re-downloading the galaxy for nothing.
    pub star_catalogue_parts_sent: u64,
    /// THE SKY'S LIVENESS BEATS stated (S11). Unlike every counter around it, this one is EXPECTED to
    /// climb forever on a perfectly static world — a beat that stops climbing is the failure it exists
    /// to expose. Reads as gateways-with-a-window per cadence period.
    pub sky_alive_beats_sent: u64,
    /// REQUESTS FOR THE SKY taken from gateways (S11). A gateway asks at most once per beat, and only
    /// while some client behind it lacks the sky, so this settles once every client is served. A
    /// counter that keeps climbing means a client is never confirming what it holds.
    pub sky_requests_taken: u64,
    /// THE VOXEL WIRE PLANT (slice 4): a session's reliable world action (`GatewayToShard::SessionAction`,
    /// R-5) arrived at a shard that has no placement path yet (the first consumer is slice 10). COUNTED,
    /// never silently dropped, so a client that edits before the path exists is visible in the counters
    /// and not in a mystery. Expected to stay 0 until slice 10 lands; then this counter is retired.
    pub session_actions_unrouted: u64,
    /// THE VOXEL WIRE PLANT (slice 4): bytes on the bulk class (`MsgClass::Bulk`, R-3) reached a shard.
    /// A shard produces bulk for the gateway and never receives it, so a non-zero count is a mis-route
    /// or a peer ahead of this build. Expected to stay 0 forever.
    pub bulk_unrouted: u64,
    /// THE STATIC ROSTER's sends (slice S10; F8-17b, stage S4t): how often a gateway was told of who stands still, the whole list or a change of it. A realm whose
    /// children do not move states them once per subscriber, and then who comes into its range and who leaves it. A
    /// counter that keeps climbing on a quiet world means that a change is told which is none.
    pub window_static_rows_sent: u64,
    /// ★ THE WHOLE LISTS THAT ENDED (F8-17b, rule (n) and stage S4t): the windows of lookers that heard everything that belongs to their whole list, and with the first one
    /// their opening ended. It follows the openings of such windows; a window that stays open and never hears an end has lookers who never came here.
    pub window_openings_ended: u64,
    /// ★ How many whole lists were said again, because a gateway held a list that this realm did not tell it (stage S4t;
    /// [`crate::stub::open_windows::PutRight`]). A few behind each cut of the line; one that climbs without a cut means that the two ends count differently.
    pub window_lists_again: u64,
    /// ★ How many windows got a word only because the truth was read again. `0` on a healthy cluster: each one shows a change of this realm that told nobody.
    pub window_changes_untold: u64,
    /// ★ GAUGE: how many children are in the levels though they stand, because their gateway did not say yet that it holds their row (F8-17b, stage S5;
    /// [`crate::stub::OpenWindows`]). `0` in the steady state, and half a second behind each landing.
    pub window_rows_settling: u64,
    /// EGRESS — `WindowMembership` verdicts shipped (diffs of the parent's SL7 fold, on the
    /// fold's own change rhythm).
    pub window_memberships_sent: u64,
    /// A duplicate `WindowOpen` re-asserting a live window (the derived keep-alive) — refreshed
    /// its TTL, idempotent, THROUGHPUT (this beats once per keep-alive cadence per subscriber).
    pub window_reasserted: u64,
    /// A window dropped by the DERIVED keep-alive TTL (one window of time, 2 beats and 1 — owner law 3(a)): its
    /// subscriber stopped re-asserting (a dead gateway). The crash backstop working as designed;
    /// steady growth WITHOUT a gateway death means the subscriber's cadence stopped clearing
    /// the TTL.
    pub window_ttl_expired: u64,
    /// A `WindowClose` naming a window this shard does not hold — a counted no-op (the polite
    /// fast path racing the TTL backstop, or a malformed/unknown id). BENIGN in small numbers.
    pub window_close_unknown: u64,
    /// A `Child(c)` window whose `c` is not one of this shard's DIRECT children (counted per
    /// emission pass, like the ship exclusion): the subscriber's routing state and this roster
    /// disagree — nothing is emitted for it, never guessed at. FAULT if it persists; a hull that flew out of this realm
    /// leaves some of them, because its gateway keeps the window until the new realm shows the hull (F8-16a, rule 15).
    pub window_child_unrostered: u64,
    /// ★ GAUGE (owner ruling 2026-09-02 R8 item 1; SL9; F8-17b, rule (l)): the children whose place the interest read this
    /// tick: the ones that move, the ones on a ramp, and each looker that nobody can have in range by a band of its own. On the
    /// galaxy with one occupant this must read a handful, not 279,380.
    pub aoi_rows_read: u64,
    /// ★ GAUGES (F8-17b, rule (l)): the pairs of a looker and a child that the interest judged this tick, and the lookers that wait
    /// for their next turn.
    pub aoi_pairs_judged: u64,
    pub aoi_lookers_waiting: u64,
    /// GAUGES for the pace line (measured, never argued — the fifth flight's galaxy at 61 ms): the
    /// fold's own table sizes this tick — the pairs of a looker and a child in its range, the liveness rows, the interest
    /// latch, the open windows and the observers folded.
    pub aoi_membership_rows: u64,
    pub aoi_liveness_rows: u64,
    pub aoi_latch_rows: u64,
    pub aoi_windows_open: u64,
    pub aoi_observers: u64,
    /// A `Child(c)` window whose hop child had NO row in the book this tick authored — the frame
    /// is withheld, counted and said. Pinned zero on every fixture: a rostered direct child always
    /// has a row (2026-09-02).
    pub window_hop_missing: u64,
    /// A fold that walked the WHOLE roster because the store holds no range index for this realm
    /// (`with_own_realm` never named it). Zero on every booted shard; the fixtures that build a
    /// store without naming a realm take this arm, counted.
    pub aoi_full_walks: u64,
    /// THE Q2 RELAY (Slice C1, mesh minor 17; owner-approved 2026-08-16 —
    /// docs/design/owner_decisions_2026-08-15.md addendum + window_lane.md §5 RULINGS) — EGRESS UP:
    /// sealed statement batches this realm shipped one hop up (send-on-change on the look/marker
    /// set + parent resolve, re-asserted on the AoI cadence — a restarted parent holds relays
    /// only in RAM).
    pub window_relays_sent: u64,
    /// Q2 relay — batches RECEIVED from a live direct child and HELD, unopened (forward-or-drop:
    /// the parent never decodes the seal).
    pub window_relays_received: u64,
    /// Q2 relay — EGRESS OUT: a child's batches FORWARDED verbatim to a gateway that hears of the child, each once
    /// (F8-17b, rule (n); a fresh window is served everything held of the children that it hears of).
    pub window_relays_forwarded: u64,
    /// Q2 relay — batches DROPPED as mis-routed (the sender's parent link does not lower to this
    /// realm). Never normal.
    pub window_relay_misrouted: u64,
    /// Q2 relay — batches DROPPED as unattested (sender ≠ the directory's record for that child in
    /// [`ChildRealmNodes`]; fail closed). Expected transiently across a child's spin-up/re-home.
    pub window_relay_unattested: u64,
    /// Q2 relay — batches DROPPED as stale by the child's own fence (a deposed incarnation still
    /// shipping). Never normal past a re-home window.
    pub window_relay_stale: u64,
    /// Look horizon slice 4 — `RealmInterest` bytes SHIPPED to direct children (both values; the
    /// rising edge + every AoI beat while a child's interior band holds, one explicit `0` on the
    /// falling edge).
    pub realm_interest_sent: u64,
    /// Look horizon slice 4 — interest bytes lawfully ADMITTED (either value; the down-proxy
    /// reads the held entry, never this counter).
    /// D-MOVE-2: a statement of what this realm IS, sent to its parent on a change.
    pub child_facts_sent: u64,
    /// D-MOVE-2: a per-tick drive this realm SENT to its parent.
    pub child_drive_sent: u64,
    /// D-MOVE-2: a child's per-tick drive, admitted and held.
    pub child_drive_received: u64,
    /// A drive whose sender is not one of MY children — the misroute guard every up-lane carries.
    pub child_drive_misrouted: u64,
    /// A drive from a node the directory does not place at that child — the zombie guard.
    pub child_drive_unattested: u64,
    /// A drive older than the one already held. This lane is latest-wins, so an out-of-order datagram
    /// is stale news, never a correction.
    pub child_drive_stale: u64,
    /// A drive arriving at a realm that does not do physics for what is inside it. The capability is
    /// checked at RUNTIME rather than by installing different systems, because the same systems are
    /// installed everywhere and the profile decides what they DO (HR3).
    pub child_drive_uncapable: u64,
    /// The reach (2026-09-04): this realm stated its reach to its parent, on a change.
    pub reach_sent: u64,
    /// A child's reach, admitted and re-banded.
    pub reach_received: u64,
    /// A reach whose sender is not one of MY children.
    pub reach_misrouted: u64,
    /// A reach from a node the directory does not place at that child.
    pub reach_unattested: u64,
    /// A reach older than the one already held.
    pub reach_stale: u64,
    /// D-MOVE-2: a child's declared facts, admitted and held.
    pub child_facts_received: u64,
    /// Facts whose sender is not one of MY children.
    pub child_facts_misrouted: u64,
    /// Facts from a node the directory does not place at that child.
    pub child_facts_unattested: u64,
    /// Facts older than those already held.
    pub child_facts_stale: u64,
    /// Facts that cannot describe a body — a mass of zero would divide by zero in the drag term, and a
    /// negative area is not an area. Refused whole rather than clamped: a made-up hull flies wrong
    /// forever and silently.
    pub child_facts_unlawful: u64,
    pub realm_interest_received: u64,
    /// Look horizon slice 4 — an interest byte whose routing coord does not lower to THIS realm:
    /// dropped + counted (fail-closed, the mirror of every up-lane's mis-route guard). 0 in a
    /// healthy run.
    pub realm_interest_misrouted: u64,
    /// Look horizon slice 4 — an interest byte from a sender that is not the resolved PARENT
    /// head: dropped fail-closed + counted, and a lazy parent head re-read armed (the re-home
    /// backstop, mirroring `retain_child_live`). 0 in a healthy run.
    pub realm_interest_unattested: u64,
    /// Look horizon slice 4 — a deposed parent incarnation's byte (fence/tick below the held
    /// entry): refused + counted. 0 outside a re-home window.
    pub realm_interest_stale: u64,
    /// Look horizon slice 4 — a byte that is neither `0` nor `1` ("nothing else is lawful" —
    /// §2 ASK B): refused + counted. 0 always; nonzero is a hostile or corrupted sender.
    pub realm_interest_unlawful: u64,
    /// The ruler switch, slice 1 — the parent's swept verdict decided that one of its DRIVEN CHILDREN
    /// (a hull) left it or entered a sibling: the exterior crossing. Counted per decision; the request
    /// arm follows the owner's word.
    pub exterior_crossings_decided: u64,
    /// The ruler switch, slice 1 — a driven child was scanned while its exterior lease is not affirmed
    /// for this realm: skipped (no verdict from a parent that does not author the placement).
    pub exterior_scan_unleased: u64,
    /// The ruler switch, slice 1 — an `ExteriorCrossingRequest` left this realm (latched, once per
    /// crossing; the re-drive counts under `crossings_redriven` like every latch).
    pub exterior_crossings_requested: u64,
    /// The ruler switch, slice 1 — a latched crossing's destination is not a realm this shard's forest
    /// can name (a built realm it does not host), so the keep-alive demand is skipped and counted
    /// rather than assumed (was an `expect`).
    pub crossing_keepalive_unnamed: u64,
    /// The ruler switch, slice 2 — exteriors this realm flushed to a new parent (and froze).
    pub exterior_flushed: u64,
    /// The ruler switch, slice 2 — a `FlushSource` for an exterior this realm does not author: no pose.
    pub exterior_flush_unheld: u64,
    /// The ruler switch, slice 2 — an exterior's destination this realm could not place: no pose.
    pub exterior_flush_unplaceable: u64,
    /// The ruler switch, slice 2 — exteriors this realm adopted (now on its roster, authored by it).
    pub exterior_adopted: u64,
    /// The ruler switch, slice 2 — an arriving exterior refused: not this realm, or an unreadable blob.
    pub exterior_arrival_refused: u64,
    /// The ruler switch, slice 2 — exteriors this realm released at the demote.
    pub exterior_released: u64,
    /// ★ F1b (the step 1 plan's §3.40) — a re-planted hull that this realm released at a `Ship` head: the directory
    /// names another node, past the fence that this realm's own berth row holds, so the realm's copy is stale.
    pub exterior_stale_released: u64,
    /// ★ F1b (CORRECTED by the step 1 plan's §3.43) — a berth row whose fence this realm wrote again at a lease that it
    /// did not hold before the reply, when the release's test would read the new fence differently (the write is
    /// staged; the drain commits once). Example: a lease granted again at fence 1 after a revoke, over a row at fence
    /// 9. The first lease of a hull built in place (a row at fence 0, a lease at fence 1) writes nothing. ★ F8-13 (the
    /// step 1 plan's §3.114 item 9 (h)): or a row that an adoption still owed, written whole at the child's next lease.
    pub berth_restamped: u64,
    /// The ruler switch, slice 2 — promotes acked for an exterior (adopted at its envelope). ★ CORRECTED by F7-1 (ruling
    /// PH60): counted only where this realm holds the hull as its child at the promote's fence or a newer one.
    pub exterior_promotes: u64,
    /// The ruler switch, slice 3 — lineage statements this parent sent to adopted children.
    pub lineage_stated: u64,
    /// The ruler switch, slice 3 — lineage statements this child applied (it moved house).
    pub lineage_applied: u64,
    /// The ruler switch, slice 3 — a statement about a realm that is not this one: refused.
    pub lineage_misrouted: u64,
    /// The ruler switch, slice 3 — a statement held because its sender is not (yet) the exterior holder.
    pub lineage_held_unattested: u64,
    /// The ruler switch, slice 3 — a held statement discarded: the directory named another node.
    pub lineage_discarded: u64,
    /// ★ F8-13 (the step 1 plan's §3.114 item 9 (j)) — a statement from a node that the directory does not name as this
    /// realm's parent, older than the one that this realm applied last or holds: dropped.
    pub lineage_late: u64,
    /// ★ F8-5, part (a) (ruling PH69; the step 1 plan's §3.99 item 4): leases that a child's `Ship` head gave newly, each
    /// of which owes the child its lineage and reads the child's realm head. Example: a new life's first head of a ship
    /// that it planted again from its file.
    pub lineage_owed_at_lease: u64,
    /// ★ F8-16c, rule B-4 (i) (ruling PH83; the step 1 plan's §3.125): heads that named a child's computer which was new to
    /// this realm, each of which owes the child its lineage. Example: System 7's computer starts again and learns the
    /// computers of two planets and a ship: 3.
    pub lineage_owed_at_computer: u64,
    /// ★ F8-16c, rule B-4 (iii): how often this realm said its facts and its reach again, because words to its parent were
    /// thrown away. Example: a cable is out for ten minutes: 1, behind the last loss.
    pub said_again_behind_a_loss: u64,
    /// ★ F8-5, part (a2): lineage statements sent at the realm's own lease, to owed children whose node it knew.
    pub lineage_stated_at_affirm: u64,
    /// ★ F8-14a (the step 1 plan's §3.115 item 3 (f)): children that this realm owed their lineage because its own
    /// ancestry changed. Example: a carrier with two ships in its bay crosses once: 2.
    pub lineage_owed_at_ancestry: u64,
    /// ★ F8-5, part (c): reads of an owed child's realm head at a misrouted live bit of that child.
    pub lineage_misroute_reads: u64,
    /// ★ F8-13, part (e) (ruling PH83; the step 1 plan's §3.114): statements of an owed lineage that waited, because
    /// the same node was told within the wait of the last statement.
    pub lineage_held_back: u64,
    /// ★ F8-6 (ruling PH70; the step 1 plan's §3.100 item 4 (d); D-PHYS-1 (jjjjjj), N12): the reads of a stale stick as
    /// released — one for each walker stepped and each hull's drive stated at a tick past its stick's life (SL1 clause 6:
    /// "past its derived bound a consumer degrades and says so"). Example: a player holds `W` and the gateway's link to
    /// the planet's shard stops for 3 s; the count grows by about one a tick from 0.15 s after the last input.
    pub stale_stick_ticks: u64,
    /// ★ F7-6 (ruling PH71; the step 1 plan's §3.101 item 3 (a); D-PHYS-1 (rrrrr)): the reads of a session's head that a
    /// copy whose input stopped sent at a renewal beat. `0` while each client states its input. Example: a player's
    /// gateway dies; its copy asks about three times before its body leaves.
    pub session_heads_asked: u64,
    /// ★ F7-6 (§3.101 item 3 (a)): the copies that a session's head with no record ended as a log-out ends a copy (each
    /// became departing). Example: the reaper revoked the session of a gateway that died, and the shard's copy of its
    /// player leaves.
    pub sessions_ended_at_head: u64,
    /// ★ F8-11 (ruling PH80; the step 1 plan's §3.110 part B (f); D-PHYS-1 (zzzzzz)): the words of a session (an
    /// attach, an input slot) that met a copy of that session with another account. Each one answered nothing; where
    /// its fence was not older than the copy's, it ended that copy as a log-out ends it. `0` while each session id
    /// names one login. Example: a gateway's computer starts again and by chance gives a new login the session id of a
    /// player of its earlier life; the new account's attach ends that player's body here.
    pub session_words_other_account: u64,
    /// ★ The logins that ended before the directory's answer and heard their record then (F8-16c, rule B-16): each one gives
    /// that record back. **Example.** A player clicked Play and closed the window in the same second.
    pub ended_logins_heard: u64,
    /// THE INTEREST (D-9, slice 2) — snapshot bodies shipped this run: one per cube with rows, per
    /// MTU chunk (a body for every observer rides the whole-realm arm and counts here too).
    pub interest_bodies: u64,
    /// THE INTEREST — rows shipped, summed over recipients: the bytes proxy the gate reads. Grows
    /// with each observer's neighbours, never with the realm's population.
    pub interest_rows_shipped: u64,
    /// THE INTEREST — rows that could not be placed in this shard's own frame and shipped to every
    /// observer instead (the same counted degrade as `entity_rows_foreign_labelled`).
    pub interest_rows_unplaced: u64,
    /// THE INTEREST — the cube side changed (an occupant with a bigger look arrived), so every
    /// observer's hold was re-keyed from empty.
    pub interest_rule_reset: u64,
    /// ★ THE ARTIFACT SHIP (slice 8c stage C4c) — heads sent to occupants, once each.
    pub artifact_heads_sent: u64,
    /// THE ARTIFACT SHIP — pyramid parts sent, summed over occupants.
    pub artifact_pyramid_parts_sent: u64,
    /// THE ARTIFACT SHIP — tiles sent, summed over occupants, each once per session.
    pub artifact_tiles_sent: u64,
    /// ★ THE FAR-VIEW SHIP — wants for this realm's artifact received from gateways.
    pub artifact_wants_received: u64,
    /// THE FAR-VIEW SHIP — wants for another realm's artifact (the gateway asked the wrong shard).
    pub artifact_wants_foreign: u64,
    /// THE FAR-VIEW SHIP — wants at a digest this realm does not hold, dropped: a want of the head, a view, or a
    /// gateway's statement of its copy.
    pub artifact_wants_stale: u64,
    /// ★ THE FINE SHIP (B2) — parts of finished fine tiles sent, summed over occupants.
    pub fine_parts_sent: u64,
    /// THE FINE SHIP — finished fine tiles whose every part went out, each once per session.
    pub fine_tiles_sent: u64,
    /// ★ THE FINE SHIP — of the views that something is due for: for how many ticks the one that waits longest has had nothing (F8-17a, rule (v); the step 1 plan's §3.127). A gauge: in a crowd
    /// it is a round of the line, some ticks. Where it grows and grows, somebody's ground stands still.
    pub fine_longest_wait: u64,
    /// ★ THE TOLD CHARTER (ruling B140) — charters this parent told its children, one per head read of a bodied child.
    pub told_sent: u64,
    /// THE TOLD CHARTER — charters this child held from its parent.
    pub told_applied: u64,
    /// THE TOLD CHARTER — a statement about a realm that is not this one: refused.
    pub told_misrouted: u64,
    /// THE TOLD CHARTER — a statement from a node the directory does not name as the parent's: refused, re-told later.
    pub told_unattested: u64,
    /// THE TOLD CHARTER — a statement of another world: refused.
    pub told_other_world: u64,
    /// THE TOLD CHARTER — a statement under an older parent fence than the one held: refused.
    pub told_stale: u64,
    /// THE TOLD CHARTER — a statement whose bag carries no readable charter: refused.
    pub told_undecodable: u64,
    /// ★ THE TOLD ROW (ruling B137 Q3) — rows this parent told its running children, one a child a tick.
    pub told_rows_sent: u64,
    /// THE TOLD ROW — rows this child held from its parent.
    pub told_row_applied: u64,
    /// THE TOLD ROW — a row no newer (by parent fence, then instant) than the one held: refused.
    pub told_row_stale: u64,
    /// THE TOLD ROW — ticks on which the held row fell past its bound and the turning terms stopped.
    pub told_row_lapsed: u64,
    /// ★ THE LIVE WEATHER (B147) — weather steps taken: the storms asked of the source.
    pub weather_steps: u64,
    /// THE LIVE WEATHER — due steps that waited: no fresh almanac, no told tilt or no told turn (SL1 clause 6).
    pub weather_waits: u64,
    /// THE WEATHER'S LANE (WA1) — wants received for this realm.
    pub weather_wants_received: u64,
    /// THE WEATHER'S LANE — wants for another realm: refused.
    pub weather_wants_foreign: u64,
    /// THE WEATHER'S LANE — statements sent to a gateway (each newer than what it held).
    pub weather_statements_sent: u64,
    /// THE WEATHER'S LANE — systems outside their body's grids, left out of a statement (a defect, never clipped).
    pub weather_rows_refused: u64,
    /// ★ SLICE 2's D1, THE STATE GUARDS (ruling PH48; the step 1 plan's §3.59 item 3 and §3.61): a player's crossing
    /// (step 8) with no row here whose dot this shard owns at the crossing's fence or a newer one, or holds at a newer
    /// fence (the player left again). It is acknowledged only, and the dot is never moved back. `0` in a run with no
    /// late copy.
    pub crossings_late: u64,
    /// ★ D1: a Promote (step 10) with no row here whose dot is owned at the Promote's fence or a newer one, or held at
    /// a newer fence: acknowledged only (no flip and no panic).
    pub promotes_late: u64,
    /// ★ D1: a Demote (step 9) whose thing this shard owns at the Demote's fence or a newer one (it came back), or holds
    /// at a newer fence: acknowledged only (no demote and no panic; the crossing latch and the hold stay as they are).
    pub demotes_late: u64,
    /// ★ D1: a re-home (step 16) with no row here whose thing this shard holds at the re-home's fence or a newer one:
    /// acknowledged only.
    pub re_homes_late: u64,
    /// ★ D1: a hull's envelope with no row here whose hull this realm holds as its child at the envelope's fence or a
    /// newer one: acknowledged only, and the hull is never moved back.
    pub exterior_envelopes_late: u64,
    /// ★ A LATE FLUSH (slice 2's part 2d; the step 1 plan's §3.68 item 12): a flush whose hand-over is not the one in flight
    /// here: a late copy, a request that this shard gave up or took back and that arrived late, or a source that started
    /// again. ★ F8-16c (ruling PH83; §3.125, rule B-10): it is answered at once with a refusal, no place goes out, and the
    /// thing's own push still moves it. `0` in a run with no late copy and no cut line.
    pub flushes_late: u64,
    /// ★ D1: items of a loose batch that this shard holds already — in a counted tier, at rest, in an `Arriving` copy
    /// of another hand-over, or in the stay that this batch began. They are never adopted again; the batch is still
    /// acknowledged.
    pub transient_items_already_here: u64,
    /// ★ D10 (ruling PH48; wire minor 54): the loose hand-over's old promote (`TransientDrop`, no adopt id) received.
    /// This build no longer sends it, so it does nothing here: counted only (a shard of an older build in the
    /// cluster, D-31).
    pub transient_old_promotes: u64,
    /// ★ D10 (the step 1 plan's §3.62 item 9): `Arriving` copies removed by the discard of one copy — a late copy of a
    /// batch that no live hand-over can promote. Never a loss: the thing is held where its hand-over put it.
    pub transient_late_copies_discarded: u64,
    /// ★ D10 (§3.62 item 2): a promote that found only a copy of its batch with another adopt id here (an `Arriving`
    /// copy or a kept batch). It sends no proof; the re-drive gives the newer id to the saga.
    pub transient_promote_other_copy: u64,
    /// ★ D5 (ruling PH47; wire minor 53; §3.62 item 7): re-solicits that shipped the batch again with the thing.
    pub transient_re_solicits_reshipped: u64,
    /// ★ D5: re-solicits that shipped the batch with no item — this source does not hold the thing in that hand-over.
    /// ★ RULE R2 (slice 2's part 2f; §3.73 item 3): such a batch spends its id — a free thing whose own stay gives that id
    /// takes it as its stay, so its next hand-over has its own id.
    pub transient_re_solicits_empty: u64,
    /// ★ D5: re-solicits received while this shard holds no lease on its realm: nothing ships (registered: the saga
    /// waits until the lease returns or the source dies).
    pub transient_re_solicits_no_lease: u64,
    /// ★ RULE R1 (the track's decision under PH30; the step 1 plan's §3.64): re-solicits for a thing that the hand-over
    /// shipped (`Held` with the batch as its outbound, or `Departing` of the batch) and whose record for that realm is not
    /// here (F8-16a; §3.124 item 9: a batch that is asked for again carries its first record). Nothing ships, and the copy
    /// stays as it is: a copy of the thing can wait at the destination, so taking the thing back here could make two
    /// holders. `0` healthy: the emit keeps each record.
    pub transient_re_solicits_refused: u64,
    /// ★ SLICE 2's PART 2d, THE HEAD DECIDES A STEP THAT PLACES A THING (ruling PH49; the step 1 plan's §3.65 item 2): a
    /// hull's envelope or a re-home with no row here and no state guard, refused by its subject's head — a head at a
    /// newer fence, a head that names another node at the step's fence, or no record. No row and no acknowledgement:
    /// the thing moved on, and a copy of its step came late. Example: a copy of a hull's envelope into System 7 at
    /// fence 7 comes after the hull left for the galaxy at fence 9; the head names the galaxy, and System 7 refuses it.
    pub placing_steps_refused: u64,
    /// ★ 2d (§3.65 item 2): placing steps that waited W ticks for their subject's head and left. A live saga sends its
    /// step again.
    pub placing_steps_waited_out: u64,
    /// ★ 2d, LIMIT 11.1 (§3.65 item 3): loose batches not applied because an item met an `Arriving` copy of its thing
    /// in another hand-over. No row, no copy and no acknowledgement: the late copy's discard comes, and the batch's
    /// next delivery lands.
    pub transient_items_waited: u64,
    /// ★ 2d, D3 (§3.68 item 4): crossings that waited W ticks for their dot's adopt (`PendingCrossings`) and left. A live
    /// saga sends its crossing again.
    pub crossings_waited_out: u64,
    /// ★ PH52 (the step 1 plan's §3.83 item 3): rows of things at rest put into the realm's own store (a rest or a
    /// change of stay).
    pub rest_rows_put: u64,
    /// ★ PH52 (item 3): rows of things at rest deleted (a wake).
    pub rest_rows_deleted: u64,
    /// ★ PH52 (item 4): the commits that `stub::rest_rows` made, at most one a tick.
    pub rest_rows_commits: u64,
    /// ★ PH52 (item 2): things at rest that went dormant (their dwell ended and their row was proven).
    pub things_gone_dormant: u64,
    /// ★ PH52 (item 6): things at rest planted from the realm's own store, at its boot or at a lease after a
    /// self-fence.
    pub rest_rows_restored: u64,
    /// ★ PH52 (item 6): rows not planted because the book holds their thing already.
    pub rest_rows_restore_skipped: u64,
    /// ★ F8-16c (ruling PH83; the step 1 plan's §3.126, rule C-4): rows planted in the place of a moving copy, which the very
    /// hand-over behind which the thing came to rest had brought once more before the file was read.
    pub rest_rows_over_a_late_copy: u64,
    /// ★ PH52 (item 6): rows that do not decode: kept in the store, never planted, never defaulted.
    pub rest_rows_unreadable: u64,
    /// ★ PH52 (item 5): moving copies that the containment did not read at a tick, because the delete of their row is
    /// not proven yet (the pin).
    pub crossing_pinned: u64,
    /// ★ F7-9 (ruling PH75; the step 1 plan's §3.105 part (b)): tombstones that left the book at the end of their life
    /// (a copy that held nothing of its thing, whose thing's holder is elsewhere).
    pub tombstones_ended: u64,
    /// ★ F8-7 (ruling PH77; the step 1 plan's §3.107 item 3 (a); D-PHYS-1 (yyyyy), N2): the reads of a thing's head that
    /// its picture copies sent at a renewal beat. Example: a player stands still near a seam after a crossing; the copy
    /// that its source keeps asks once in each period of the max grace while it stays.
    pub picture_heads_asked: u64,
    /// ★ F8-7 (§3.107 item 3 (b1)): the picture copies that a head of a newer holder made tombstones. Example: a re-home
    /// took a player to the planet's spare shard at fence 8; the source's copy at fence 7 starts its life as a tombstone.
    pub stale_pictures_newer: u64,
    /// ★ F8-7 (§3.107 item 3 (b2)): the picture copies that a head at their own fence, past its reassign deadline, made
    /// tombstones. Example: the galaxy's shard lost a player in a crash; System 7's copy of the player starts its life as
    /// a tombstone once the galaxy's record ran past its deadline.
    pub stale_pictures_lapsed: u64,
    /// ★ F8-7 (§3.107 item 3 (c)): the tombstones whose life ended because a crossing landed on them. Example: a player
    /// walks back into the planet while the planet's old copy of the player is a tombstone; the copy stays, and the
    /// return's promote finds it.
    pub tombstones_ended_by_crossing: u64,
    /// ★ F8-10 (ruling PH79; the step 1 plan's §3.109 part (a); D-PHYS-1 (hhhhhhh)) — DEST: batches refused whole: a
    /// batch with no row here, with at least one item, each of which this shard cannot place, of which this shard holds
    /// nothing. No row is written and nothing is kept; the refusal goes to the orchestrator (one at each delivery).
    /// Example: a crate floats out of a hull just after the hull flew into the galaxy, and its hand-over comes to
    /// System 7, which holds no row of the hull any more: System 7 refuses the batch, and the crate stays in the hull.
    pub transient_batches_refused: u64,
    /// ★ F8-10 (§3.109 part (c)) — SOURCE: copies kept at the orchestrator's keep: a copy that held its thing in the
    /// refused hand-over before its release (`Crossing` of the batch, or `Held` with the batch as its outbound) is
    /// `Held` again with no outbound and the batch as its stay. Example: the ship's shard keeps the crate after System
    /// 7 refused it, and the crate floats on in the hull's realm. ★ F8-16c (the step 1 plan's §3.125, rule B-9): a released
    /// copy too (`Departing`), where the destination lost its own copy while this source was silent.
    pub transient_kept_at_refusal: u64,
    /// ★ F8-16c (ruling PH83; the step 1 plan's §3.125, rule B-9) — DEST: batches that came again for a thing that this shard
    /// holds by that very hand-over: nothing lands, and the shard answers with the promote's proof. Example: a late
    /// request started a crate's hand-over out of System 7 a second time; the galaxy says that it holds the crate, and the
    /// hand-over ends.
    pub transient_batches_proven: u64,
}
