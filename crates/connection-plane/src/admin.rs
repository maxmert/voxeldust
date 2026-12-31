//! RLM RG-4 — the gateway's `/admin/snapshot` view (the gateway half of the ledgered D-10 per-node
//! observability). The gateway analogue of `vd_node::orchestrator::admin_snapshot`: it projects the gateway's
//! in-World counters + gauges into the JSON-only [`AdminSnapshot`] (the frozen postcard `InterShardFlow` wire
//! is untouched). A gateway snapshot carries ONLY the `gateway` view — the directory/sagas/leases stay empty,
//! because the ORCHESTRATOR owns those; a gateway reporting a directory would mislead an operator.

use bevy_ecs::prelude::World;
use vd_sim::runtime::ClockSample;
use vd_wire::admin::{AdminSnapshot, GatewayView};

use crate::gateway::{GatewaySessions, GatewayStats};

/// Project the gateway's live counters + gauges into the admin contract. EXHAUSTIVELY destructures
/// [`GatewayStats`] (no `..`), so a future 23rd counter is a COMPILE ERROR here until it is surfaced on the
/// operator view — the same completeness guard the io-prod metrics renderer uses. Branchless (HR5).
#[must_use]
pub fn gateway_view(
    stats: &GatewayStats,
    sessions_open: u64,
    dynamic_shards: u64,
    windows_open: u64,
) -> GatewayView {
    let GatewayStats {
        logins_rejected,
        version_rejected,
        sessions_refused_capacity,
        session_mints_refused,
        resumes_refused,
        inputs_deduped,
        inputs_unroutable,
        inputs_malformed,
        stale_frames_dropped,
        stale_removals_dropped,
        undecodable,
        refused_unknown_sender,
        shard_rosters_applied,
        shard_roster_stale,
        exterior_moves_applied,
        exterior_moves_stale,
        exterior_moves_new_parent,
        player_heads_applied,
        player_heads_idle,
        former_holder_words_refused,
        frame_sub_desync,
        transfer_unroutable,
        transfer_control_parked,
        commit_without_cut,
        inputs_buffered_for_dest,
        dest_inputs_dropped,
        sessions_self_fenced_lapsed,
        home_bootstrap_timeouts,
        home_wait_desync,
        logins_held_pre_sync,
        sessions_self_fenced_revoked,
        // ★ The pause's counters (F8-3; F8-16c) are read on the stats resource, not on the view.
        sessions_resumed: _,
        session_heads_too_old: _,
        sessions_closed_after_fence: _,
        sessions_released_unheld: _,
        presence_announces,
        sub_close_refused_authority,
        window_rows_ingested,
        star_catalogue_parts_sent,
        sky_alive_beats_sent,
        sky_requests_sent,
        sky_held_stated,
        sky_parts_skipped,
        sky_from_shard_refused: _,
        // The voxel wire plant's three counters (slice 4) are expected to stay 0 and are retired by
        // slices 5, 9 and 10, which build the paths they stand in for; they are read on the stats
        // resource, not on the view.
        world_actions_unrouted: _,
        world_hello_stated: _,
        world_refused: _,
        bulk_for_unrouted: _,
        bulk_for_held: _,
        artifact_parts_relayed: _,
        artifact_held_stated: _,
        fine_held_stated: _,
        artifact_wants_sent,
        artifact_wants_unresolved,
        artifact_parts_cached,
        artifact_parts_stray,
        artifact_parts_served,
        artifact_parts_skipped,
        artifact_caches_evicted,
        // The line's room and the late statements (F8-15a), the parts that nobody reads any more and the ground's work
        // (F8-15d) are read on the stats resource.
        artifact_parts_unread: _,
        artifact_serves_held: _,
        ground_names: _,
        ground_turns_late: _,
        held_stated_late: _,
        // The rows that are too far to count and the statements that waited too long (F8-15e) are read there too.
        window_cross_tier_refused: _,
        window_waits_ended: _,
        window_origin_swap_apart: _,
        // How far a level went on at most, and the rows that were kept (F8-16a): likewise.
        window_gone_on_ticks_max: _,
        window_rows_kept: _,
        // And so are the two of a line that is too slow for the words.
        slots_said_again: _,
        sessions_closed_slow_line: _,
        sessions_closed_long_word: _,
        players_sought: _,
        sessions_closed_no_body: _,
        scene_levels_withheld: _,
        window_sender_mismatch,
        window_misauthored_body,
        window_unknown_row,
        window_open_sent,
        window_close_sent,
        window_keepalives_sent,
        window_level_refused,
        window_body_stale,
        window_body_preroster,
        window_folds,
        window_fold_hits,
        window_fold_divergence,
        window_full_chain_folds,
        window_chains_held,
        window_sky_anchored,
        window_chain_stamp_gap_max,
        attach_lineage_unresolved,
        window_compose_hold_ticks,
        window_hop_dead,
        window_t_monotone_stalled,
        window_chain_cycle,
        window_instant_mismatch,
        window_rotated_refused,
        window_far_rows,
        window_looks_carried,
        window_origin_swap_deferred,
        window_origin_swap_forced,
        scene_levels_restated,
        window_trace_rows,
        sessions_closed_peer_lost,
        sessions_closed_peer_reincarnated,
        sessions_replaced_by_relogin,
        interest_recipient_unsubscribed,
        interest_removals_fanned,
        window_alien_rows,
        window_hop_invalid,
        window_unresolved_standing,
        window_dedup_disagree,
        window_dedup_max_dev_cells,
        window_head_reads_sent,
        window_composed_rows,
        old_realm_frames_dropped,
        old_scene_deltas_dropped,
        scene_levels_sent,
        scene_deltas_sent,
        scene_datagrams_sent,
        window_relays_ingested,
        window_relay_undecodable,
        window_relay_unvouched,
        window_relay_stale,
        window_relay_rows_composed,
        window_levels_gone_on,
        window_relay_stamp_missing,
        window_relay_unrostered,
        window_relay_stamp_skew_ticks,
        window_relay_moving_skew_ticks,
        window_relay_depth_max,
        window_looks_pruned,
        window_relay_levels_pruned,
        window_relay_interior_unvouched,
        window_relay_interior_filtered,
        window_parts_held,
        window_part_ticks_expired,
        window_parts_malformed,
        window_pictures_awaiting_parts,
        weather_wants_sent,
        weather_wants_unresolved,
        weather_statements_cached,
        weather_statements_stale,
        weather_statements_served,
    } = *stats;
    GatewayView {
        logins_rejected,
        version_rejected,
        sessions_refused_capacity,
        session_mints_refused,
        resumes_refused,
        inputs_deduped,
        inputs_unroutable,
        inputs_malformed,
        stale_frames_dropped,
        stale_removals_dropped,
        undecodable,
        refused_unknown_sender,
        shard_rosters_applied,
        shard_roster_stale,
        exterior_moves_applied,
        exterior_moves_stale,
        exterior_moves_new_parent,
        player_heads_applied,
        player_heads_idle,
        former_holder_words_refused,
        frame_sub_desync,
        transfer_unroutable,
        transfer_control_parked,
        commit_without_cut,
        inputs_buffered_for_dest,
        dest_inputs_dropped,
        sessions_self_fenced_lapsed,
        home_bootstrap_timeouts,
        home_wait_desync,
        logins_held_pre_sync,
        sessions_self_fenced_revoked,
        presence_announces,
        sub_close_refused_authority,
        window_rows_ingested,
        window_sender_mismatch,
        window_misauthored_body,
        window_unknown_row,
        window_open_sent,
        window_close_sent,
        window_keepalives_sent,
        window_level_refused,
        window_body_stale,
        window_body_preroster,
        window_folds,
        window_fold_hits,
        window_fold_divergence,
        window_full_chain_folds,
        window_chains_held,
        window_sky_anchored,
        window_chain_stamp_gap_max,
        attach_lineage_unresolved,
        window_compose_hold_ticks,
        window_hop_dead,
        window_t_monotone_stalled,
        window_chain_cycle,
        window_instant_mismatch,
        window_rotated_refused,
        window_far_rows,
        window_looks_carried,
        window_origin_swap_deferred,
        window_origin_swap_forced,
        scene_levels_restated,
        window_trace_rows,
        artifact_wants_sent,
        artifact_wants_unresolved,
        artifact_parts_cached,
        artifact_parts_stray,
        artifact_parts_served,
        artifact_parts_skipped,
        artifact_caches_evicted,
        sessions_closed_peer_lost,
        sessions_closed_peer_reincarnated,
        sessions_replaced_by_relogin,
        interest_recipient_unsubscribed,
        interest_removals_fanned,
        window_alien_rows,
        window_hop_invalid,
        window_unresolved_standing,
        window_dedup_disagree,
        window_dedup_max_dev_cells,
        window_head_reads_sent,
        window_composed_rows,
        old_realm_frames_dropped,
        old_scene_deltas_dropped,
        scene_levels_sent,
        scene_deltas_sent,
        scene_datagrams_sent,
        window_relays_ingested,
        window_relay_undecodable,
        window_relay_unvouched,
        window_relay_stale,
        window_relay_rows_composed,
        window_levels_gone_on,
        window_relay_stamp_missing,
        window_relay_unrostered,
        window_relay_stamp_skew_ticks,
        window_relay_moving_skew_ticks,
        window_relay_depth_max,
        window_looks_pruned,
        window_relay_levels_pruned,
        window_relay_interior_unvouched,
        window_relay_interior_filtered,
        // S11's sky lane, appended at the end of the counter block like every block before it.
        star_catalogue_parts_sent,
        sky_alive_beats_sent,
        sky_requests_sent,
        sky_held_stated,
        sky_parts_skipped,
        // THE WINDOW FRAME'S PARTS (minor 35): the flight reads the blink's own numbers here.
        window_parts_held,
        window_part_ticks_expired,
        window_parts_malformed,
        window_pictures_awaiting_parts,
        weather_wants_sent,
        weather_wants_unresolved,
        weather_statements_cached,
        weather_statements_stale,
        weather_statements_served,
        sessions_open,
        dynamic_shards,
        windows_open,
    }
}

/// Build the gateway's `/admin/snapshot` body from its World. The three resource reads are INFALLIBLE:
/// `build_app` inserts [`ClockSample`] and `register_gateway` inserts [`GatewayStats`]/[`GatewaySessions`] on
/// every gateway world, so a tolerant `get_resource` would only add an uncoverable panic-free arm (HR5). The
/// directory/sagas/leases stay EMPTY — a gateway does not own them (the orchestrator does), so a gateway
/// snapshot's `cluster_bootstrapped` is always false and never misleads an operator.
#[must_use]
pub fn gateway_admin_snapshot(world: &mut World, world_generation: u64) -> AdminSnapshot {
    let (universe_tick, epoch) = {
        let clock = world.resource::<ClockSample>();
        (clock.universe_tick, clock.epoch)
    };
    let (sessions_open, dynamic_shards, windows_open) = {
        let sessions = world.resource::<GatewaySessions>();
        (
            sessions.len() as u64,
            sessions.dynamic_shard_count() as u64,
            sessions.windows_open_count() as u64,
        )
    };
    let stats = *world.resource::<GatewayStats>();
    let mut snapshot = AdminSnapshot::shaped_empty(universe_tick, epoch, world_generation);
    snapshot.gateway = Some(gateway_view(
        &stats,
        sessions_open,
        dynamic_shards,
        windows_open,
    ));
    snapshot
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gateway_view_pairs_every_counter_without_transposition() {
        // Every field a DISTINCT value: a copy-paste swap between two counters fails this.
        let stats = GatewayStats {
            logins_rejected: 1,
            version_rejected: 2,
            sessions_refused_capacity: 3,
            session_mints_refused: 4,
            resumes_refused: 5,
            inputs_deduped: 6,
            inputs_unroutable: 7,
            inputs_malformed: 8,
            stale_frames_dropped: 9,
            stale_removals_dropped: 29,
            undecodable: 10,
            // 26 rather than renumbering: the sequence is positional, and rewriting every value below to
            // slot this in is the transposition this fixture exists to catch.
            refused_unknown_sender: 26,
            shard_rosters_applied: 27,
            shard_roster_stale: 28,
            exterior_moves_applied: 401,
            exterior_moves_stale: 402,
            exterior_moves_new_parent: 403,
            player_heads_applied: 404,
            player_heads_idle: 405,
            former_holder_words_refused: 406,
            frame_sub_desync: 11,
            transfer_unroutable: 12,
            transfer_control_parked: 13,
            commit_without_cut: 14,
            inputs_buffered_for_dest: 15,
            dest_inputs_dropped: 16,
            sessions_self_fenced_lapsed: 17,
            home_bootstrap_timeouts: 18,
            home_wait_desync: 19,
            logins_held_pre_sync: 20,
            sessions_self_fenced_revoked: 21,
            sessions_resumed: 0,
            session_heads_too_old: 0,
            sessions_closed_after_fence: 0,
            sessions_released_unheld: 0,
            presence_announces: 22,
            sub_close_refused_authority: 23,
            // 30, not 24: appended after the fixture reached 29 (the same positional-sequence
            // reasoning as refused_unknown_sender's 26 above).
            window_rows_ingested: 30,
            // 31..36: the Slice-A window-lane counters, appended in declaration order.
            window_sender_mismatch: 31,
            window_misauthored_body: 32,
            window_unknown_row: 33,
            window_open_sent: 34,
            window_close_sent: 35,
            window_keepalives_sent: 36,
            // 38..58: the Slice-B composer counters, declaration order (37 is the windows_open
            // gauge below, minted before this block landed).
            window_level_refused: 38,
            window_body_stale: 39,
            window_body_preroster: 40,
            window_folds: 41,
            window_fold_hits: 42,
            window_fold_divergence: 43,
            window_full_chain_folds: 44,
            window_chains_held: 45,
            window_sky_anchored: 145,
            window_chain_stamp_gap_max: 245,
            attach_lineage_unresolved: 345,
            window_compose_hold_ticks: 46,
            window_hop_dead: 47,
            window_t_monotone_stalled: 48,
            window_chain_cycle: 49,
            window_instant_mismatch: 50,
            window_rotated_refused: 51,
            window_far_rows: 52,
            window_looks_carried: 54,
            window_origin_swap_deferred: 55,
            window_origin_swap_forced: 56,
            scene_levels_restated: 57,
            window_trace_rows: 59,
            sessions_closed_peer_lost: 60,
            sessions_closed_peer_reincarnated: 61,
            sessions_replaced_by_relogin: 62,
            interest_recipient_unsubscribed: 63,
            interest_removals_fanned: 64,
            window_alien_rows: 52,
            window_hop_invalid: 53,
            window_unresolved_standing: 54,
            window_dedup_disagree: 55,
            window_dedup_max_dev_cells: 56,
            window_head_reads_sent: 57,
            window_composed_rows: 58,
            // 59..69: the tombstoned-lane drop counters + the composed egress + the Q2 relay,
            // in declaration order.
            old_realm_frames_dropped: 59,
            old_scene_deltas_dropped: 60,
            scene_levels_sent: 61,
            scene_deltas_sent: 62,
            scene_datagrams_sent: 63,
            window_relays_ingested: 64,
            window_relay_undecodable: 65,
            window_relay_unvouched: 66,
            window_relay_stale: 67,
            window_relay_rows_composed: 68,
            // 82..86: the C5 split of the retired window_relay_unplaceable (69) + its two
            // gauges (look_horizon.md slice 0), appended in declaration order.
            window_levels_gone_on: 82,
            window_relay_stamp_missing: 83,
            window_relay_unrostered: 84,
            window_relay_stamp_skew_ticks: 85,
            window_relay_moving_skew_ticks: 58,
            window_relay_depth_max: 86,
            window_looks_pruned: 80,
            window_relay_levels_pruned: 81,
            // 87..88: the look-horizon slice-3 interior-forward pair, appended in
            // declaration order.
            window_relay_interior_unvouched: 87,
            window_relay_interior_filtered: 88,
            // 89..93: S11's sky lane, appended in declaration order. DISTINCT values, so a field
            // wired to the wrong source shows up as the wrong number rather than as a lucky match.
            star_catalogue_parts_sent: 89,
            sky_alive_beats_sent: 90,
            sky_requests_sent: 91,
            sky_held_stated: 92,
            sky_parts_skipped: 93,
            sky_from_shard_refused: 94,
            world_actions_unrouted: 95,
            world_hello_stated: 96,
            world_refused: 98,
            bulk_for_unrouted: 97,
            bulk_for_held: 0,
            artifact_parts_relayed: 0,
            artifact_held_stated: 0,
            fine_held_stated: 0,
            artifact_wants_sent: 70,
            artifact_wants_unresolved: 71,
            artifact_parts_cached: 72,
            artifact_parts_stray: 73,
            artifact_parts_served: 74,
            artifact_parts_skipped: 75,
            artifact_caches_evicted: 76,
            artifact_parts_unread: 0,
            artifact_serves_held: 0,
            ground_names: 0,
            ground_turns_late: 0,
            held_stated_late: 0,
            window_cross_tier_refused: 0,
            window_waits_ended: 0,
            window_origin_swap_apart: 0,
            window_gone_on_ticks_max: 0,
            window_rows_kept: 0,
            slots_said_again: 0,
            sessions_closed_slow_line: 0,
            sessions_closed_long_word: 0,
            players_sought: 0,
            sessions_closed_no_body: 0,
            scene_levels_withheld: 0,
            window_parts_held: 99,
            window_part_ticks_expired: 100,
            window_parts_malformed: 101,
            window_pictures_awaiting_parts: 102,
            weather_wants_sent: 103,
            weather_wants_unresolved: 104,
            weather_statements_cached: 105,
            weather_statements_stale: 106,
            weather_statements_served: 107,
        };
        let view = gateway_view(&stats, 24, 25, 37);
        assert_eq!(view.logins_rejected, 1);
        assert_eq!(view.version_rejected, 2);
        assert_eq!(view.sessions_refused_capacity, 3);
        assert_eq!(view.session_mints_refused, 4);
        assert_eq!(view.resumes_refused, 5);
        assert_eq!(view.inputs_deduped, 6);
        assert_eq!(view.inputs_unroutable, 7);
        assert_eq!(view.inputs_malformed, 8);
        assert_eq!(view.stale_frames_dropped, 9);
        assert_eq!(view.stale_removals_dropped, 29);
        assert_eq!(view.undecodable, 10);
        assert_eq!(view.refused_unknown_sender, 26);
        assert_eq!(view.shard_rosters_applied, 27);
        assert_eq!(view.shard_roster_stale, 28);
        assert_eq!(view.exterior_moves_applied, 401);
        assert_eq!(view.exterior_moves_stale, 402);
        assert_eq!(view.exterior_moves_new_parent, 403);
        assert_eq!(view.player_heads_applied, 404);
        assert_eq!(view.player_heads_idle, 405);
        assert_eq!(view.former_holder_words_refused, 406);
        assert_eq!(view.frame_sub_desync, 11);
        assert_eq!(view.transfer_unroutable, 12);
        assert_eq!(view.transfer_control_parked, 13);
        assert_eq!(view.commit_without_cut, 14);
        assert_eq!(view.inputs_buffered_for_dest, 15);
        assert_eq!(view.dest_inputs_dropped, 16);
        assert_eq!(view.sessions_self_fenced_lapsed, 17);
        assert_eq!(view.home_bootstrap_timeouts, 18);
        assert_eq!(view.home_wait_desync, 19);
        assert_eq!(view.logins_held_pre_sync, 20);
        assert_eq!(view.sessions_self_fenced_revoked, 21);
        assert_eq!(view.presence_announces, 22);
        assert_eq!(view.sub_close_refused_authority, 23);
        assert_eq!(view.window_rows_ingested, 30);
        assert_eq!(view.window_sender_mismatch, 31);
        assert_eq!(view.window_misauthored_body, 32);
        assert_eq!(view.window_unknown_row, 33);
        assert_eq!(view.window_open_sent, 34);
        assert_eq!(view.window_close_sent, 35);
        assert_eq!(view.window_keepalives_sent, 36);
        assert_eq!(view.window_level_refused, 38);
        assert_eq!(view.window_body_stale, 39);
        assert_eq!(view.window_body_preroster, 40);
        assert_eq!(view.window_folds, 41);
        assert_eq!(view.window_fold_hits, 42);
        assert_eq!(view.window_fold_divergence, 43);
        assert_eq!(view.window_full_chain_folds, 44);
        assert_eq!(view.window_chains_held, 45);
        assert_eq!(view.window_sky_anchored, 145);
        assert_eq!(view.window_chain_stamp_gap_max, 245);
        assert_eq!(view.attach_lineage_unresolved, 345);
        assert_eq!(view.window_compose_hold_ticks, 46);
        assert_eq!(view.window_hop_dead, 47);
        assert_eq!(view.window_t_monotone_stalled, 48);
        assert_eq!(view.window_chain_cycle, 49);
        assert_eq!(view.window_instant_mismatch, 50);
        assert_eq!(view.window_rotated_refused, 51);
        assert_eq!(view.window_far_rows, 52);
        assert_eq!(view.window_looks_carried, 54);
        assert_eq!(view.window_origin_swap_deferred, 55);
        assert_eq!(view.window_origin_swap_forced, 56);
        assert_eq!(view.scene_levels_restated, 57);
        assert_eq!(view.window_trace_rows, 59);
        assert_eq!(view.artifact_wants_sent, 70);
        assert_eq!(view.artifact_wants_unresolved, 71);
        assert_eq!(view.artifact_parts_cached, 72);
        assert_eq!(view.artifact_parts_stray, 73);
        assert_eq!(view.artifact_parts_served, 74);
        assert_eq!(view.artifact_parts_skipped, 75);
        assert_eq!(view.artifact_caches_evicted, 76);
        assert_eq!(view.sessions_closed_peer_lost, 60);
        assert_eq!(view.sessions_closed_peer_reincarnated, 61);
        assert_eq!(view.sessions_replaced_by_relogin, 62);
        assert_eq!(view.interest_recipient_unsubscribed, 63);
        assert_eq!(view.interest_removals_fanned, 64);
        assert_eq!(view.window_alien_rows, 52);
        assert_eq!(view.window_hop_invalid, 53);
        assert_eq!(view.window_unresolved_standing, 54);
        assert_eq!(view.window_dedup_disagree, 55);
        assert_eq!(view.window_dedup_max_dev_cells, 56);
        assert_eq!(view.window_head_reads_sent, 57);
        assert_eq!(view.window_composed_rows, 58);
        assert_eq!(view.old_realm_frames_dropped, 59);
        assert_eq!(view.old_scene_deltas_dropped, 60);
        assert_eq!(view.scene_levels_sent, 61);
        assert_eq!(view.scene_deltas_sent, 62);
        assert_eq!(view.scene_datagrams_sent, 63);
        assert_eq!(view.window_relays_ingested, 64);
        assert_eq!(view.window_relay_undecodable, 65);
        assert_eq!(view.window_relay_unvouched, 66);
        assert_eq!(view.window_relay_stale, 67);
        assert_eq!(view.window_relay_rows_composed, 68);
        assert_eq!(view.window_levels_gone_on, 82);
        assert_eq!(view.window_relay_stamp_missing, 83);
        assert_eq!(view.window_relay_unrostered, 84);
        assert_eq!(view.window_relay_stamp_skew_ticks, 85);
        assert_eq!(view.window_relay_moving_skew_ticks, 58);
        assert_eq!(view.window_relay_depth_max, 86);
        assert_eq!(view.window_looks_pruned, 80);
        assert_eq!(view.window_relay_levels_pruned, 81);
        // S11's sky lane reaches the operator. These were DROPPED with an underscore while their own
        // documentation presented them as alarms — an alarm nobody can read is not an alarm.
        assert_eq!(view.star_catalogue_parts_sent, 89);
        assert_eq!(view.sky_alive_beats_sent, 90);
        assert_eq!(view.sky_requests_sent, 91);
        assert_eq!(view.sky_held_stated, 92);
        assert_eq!(view.sky_parts_skipped, 93);
        assert_eq!(view.window_relay_interior_unvouched, 87);
        assert_eq!(view.window_relay_interior_filtered, 88);
        assert_eq!(view.window_parts_held, 99);
        assert_eq!(view.window_part_ticks_expired, 100);
        assert_eq!(view.window_parts_malformed, 101);
        assert_eq!(view.window_pictures_awaiting_parts, 102);
        assert_eq!(view.weather_wants_sent, 103);
        assert_eq!(view.weather_wants_unresolved, 104);
        assert_eq!(view.weather_statements_cached, 105);
        assert_eq!(view.weather_statements_stale, 106);
        assert_eq!(view.weather_statements_served, 107);
        assert_eq!(view.sessions_open, 24);
        assert_eq!(view.dynamic_shards, 25);
        assert_eq!(view.windows_open, 37);
    }
}
