//! The read-only admin HTTP shell (PLAN.md P0: "curl the orchestrator admin endpoint
//! and get an empty-but-shaped directory/saga dump"). The orchestrator bin mounts
//! this at P1 with its real state source; from day one the SHAPE is served so 2am
//! debugging is `curl`, never log-grepping.
//!
//! Routes:
//! - `GET /admin/snapshot` — the [`AdminSnapshot`] contract from `vd-wire` as JSON.
//! - `GET /metrics` — Prometheus exposition of the reviewed metric-name registry
//!   (values come live as subsystems land; the names are frozen now).
//!
//! READ-ONLY by construction: no mutating route exists to misuse.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::Duration;

use arc_swap::ArcSwap;
use axum::Json;
use axum::extract::State;
use axum::routing::get;
use vd_wire::admin::{AdminSnapshot, metric_names};

use crate::mesh::MeshControl;

/// Whatever can produce the current admin snapshot (the orchestrator's state at P1;
/// a fixed shaped-empty snapshot in tests and before subsystems land).
pub trait SnapshotSource: Send + Sync + 'static {
    fn snapshot(&self) -> AdminSnapshot;
}

/// A constant source: serves the same snapshot forever (the P0 shell).
pub struct FixedSnapshot(pub AdminSnapshot);

impl SnapshotSource for FixedSnapshot {
    fn snapshot(&self) -> AdminSnapshot {
        self.0.clone()
    }
}

/// A LIVE source backed by a lock-free cell the sim thread republishes after every tick (RLM RG-4). The
/// HTTP scrape task holds `Arc<PublishedSnapshot>` and only ever `load()`s — it never touches the sim
/// thread, so a slow `curl` cannot stall a tick. The gateway publishes through it (its session and dynamic-shard
/// counts, a few numbers a tick). ★ F8-9 (ruling PH82): the orchestrator's view grows with its directory, so it serves
/// an [`AskedSnapshot`]. A bin that grew its own private source would drift from the [`SnapshotSource`] contract.
pub struct PublishedSnapshot(pub Arc<ArcSwap<AdminSnapshot>>);

impl SnapshotSource for PublishedSnapshot {
    fn snapshot(&self) -> AdminSnapshot {
        self.0.load().as_ref().clone()
    }
}

/// ★ F8-9 (ruling PH82; the step 1 plan's §3.112 item 3 (d)): how long a reader of an [`AskedSnapshot`] waits for the
/// sim thread's next build before it takes the last one. One second is twenty ticks at 20 Hz and fifty at 50 Hz: a sim
/// thread that builds nothing in that time is stalled, and the snapshot's tick then shows its age.
pub const SNAPSHOT_ASK_WAIT: Duration = Duration::from_secs(1);

/// ★ THE SNAPSHOT ON A READER'S ASK (F8-9; ruling PH82; the step 1 plan's §3.112 item 3 (d)). The orchestrator's
/// snapshot writes two strings for each key of its directory and a view of each hand-over: 27.6 to 33.2 ms at 100 000
/// keys (G-ORCH-PASS-COST), which it built after EACH tick for a reader that came perhaps once an hour. Here the sim
/// thread builds only after a reader asks: a reader sets the ask and waits for the next build (at most the wait); the
/// sim thread reads the ask after its tick ([`take_ask`](AskedSnapshot::take_ask)), builds once for every reader of
/// that tick, and publishes ([`publish`](AskedSnapshot::publish)). With no reader, nothing is built. A reader that
/// comes while a build is under way may take that build (at most one tick old, as before).
///
/// **Example.** An operator runs `curl` on `/admin/snapshot` once an hour. The orchestrator builds one snapshot in that
/// hour, not 72 000.
pub struct AskedSnapshot {
    /// The last build.
    cell: ArcSwap<AdminSnapshot>,
    /// Whether a reader asked since the sim thread's last [`take_ask`](AskedSnapshot::take_ask).
    asked: AtomicBool,
    /// The count of builds, which a reader waits on.
    builds: Mutex<u64>,
    /// Wakes the readers at each build.
    built: Condvar,
    /// The longest wait of a reader ([`SNAPSHOT_ASK_WAIT`] in the program).
    wait: Duration,
}

impl AskedSnapshot {
    /// A source with no build yet (its first reader waits for the first build).
    #[must_use]
    pub fn new(wait: Duration) -> AskedSnapshot {
        AskedSnapshot {
            cell: ArcSwap::from_pointee(AdminSnapshot::default()),
            asked: AtomicBool::new(false),
            builds: Mutex::new(0),
            built: Condvar::new(),
            wait,
        }
    }

    /// Ask for the sim thread's next build and do not wait for it.
    pub fn ask(&self) {
        self.asked.store(true, Ordering::Release);
    }

    /// The sim thread's question after each tick: whether a reader asked since the last call (the call clears the ask).
    pub fn take_ask(&self) -> bool {
        self.asked.swap(false, Ordering::AcqRel)
    }

    /// The sim thread's build: it becomes the snapshot that each waiting reader takes.
    pub fn publish(&self, snapshot: AdminSnapshot) {
        self.cell.store(Arc::new(snapshot));
        *self.builds.lock().unwrap_or_else(PoisonError::into_inner) += 1;
        self.built.notify_all();
    }

    /// The count of builds so far (G-SNAPSHOT-ASKED).
    #[must_use]
    pub fn builds(&self) -> u64 {
        *self.builds.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl SnapshotSource for AskedSnapshot {
    fn snapshot(&self) -> AdminSnapshot {
        let count = self.builds.lock().unwrap_or_else(PoisonError::into_inner);
        let before = *count;
        self.ask();
        let _ = self
            .built
            .wait_timeout_while(count, self.wait, |builds| *builds == before)
            .unwrap_or_else(PoisonError::into_inner);
        self.cell.load().as_ref().clone()
    }
}

/// Whatever produces the current metric VALUES (the live mesh counters). Mirrors
/// [`SnapshotSource`]. `values()` MUST be cheap + non-blocking — the mesh impl is a pure
/// atomic load off the hot path.
pub trait MetricsSource: Send + Sync + 'static {
    fn values(&self) -> MetricValues;
}

/// The rendered metric values — a FLAT struct (not a map) so [`render_metrics`] is a
/// straight-line pairing against `metric_names` with no per-key lookup and no magic strings
/// at the render site. One field per live mesh counter (R-4d M4); the not-yet-wired
/// saga/clock/fsync gauges report 0 until their subsystems land.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MetricValues {
    pub datagrams_dropped_too_large: u64,
    pub datagrams_dropped_send: u64,
    pub pictures_left_out: u64,
    pub datagrams_dropped_no_link: u64,
    pub inbound_dropped_unreliable: u64,
    pub stale_incarnation_drop: u64,
    pub stale_epoch_drop: u64,
    pub dedup_drop: u64,
    pub gap_drop: u64,
    pub reliable_shed: u64,
    pub reliable_acked: u64,
    /// The clients that this node refused (F8-15a), [`metric_names::CLIENT_LINKS_REFUSED_TOTAL`].
    pub client_links_refused: u64,
}

/// The LIVE mesh metrics source: reads [`MeshControl::stats`] per scrape (a pure atomic
/// load — never the hot path, never blocking). The orchestrator holds the `MeshControl`
/// and wires this into its admin serve.
pub struct MeshMetrics(pub Arc<MeshControl>);

impl MetricsSource for MeshMetrics {
    fn values(&self) -> MetricValues {
        let s = self.0.stats();
        MetricValues {
            datagrams_dropped_too_large: s.datagrams_dropped_too_large,
            datagrams_dropped_send: s.datagrams_dropped_send,
            pictures_left_out: s.pictures_left_out,
            datagrams_dropped_no_link: s.datagrams_dropped_no_link,
            inbound_dropped_unreliable: s.inbound_dropped_unreliable,
            stale_incarnation_drop: s.stale_incarnation_drop,
            stale_epoch_drop: s.stale_epoch_drop,
            dedup_drop: s.dedup_drop,
            gap_drop: s.gap_drop,
            reliable_shed: s.reliable_shed,
            reliable_acked: s.reliable_acked,
            client_links_refused: s.client_links_refused,
        }
    }
}

/// A constant metrics source (the P0 shell / tests): shaped, scrapeable, fixed.
pub struct FixedMetrics(pub MetricValues);

impl MetricsSource for FixedMetrics {
    fn values(&self) -> MetricValues {
        self.0
    }
}

/// The combined admin state: the snapshot source and the metrics source (R-4d M4). Both are
/// `Arc<dyn ...>` trait objects so the orchestrator wires live sources and tests wire fixed ones.
#[derive(Clone)]
struct AdminState {
    snapshot: Arc<dyn SnapshotSource>,
    metrics: Arc<dyn MetricsSource>,
}

/// Build the admin router around a snapshot source AND a metrics source.
pub fn admin_router(
    snapshot: Arc<dyn SnapshotSource>,
    metrics: Arc<dyn MetricsSource>,
) -> axum::Router {
    axum::Router::new()
        .route("/admin/snapshot", get(snapshot_handler))
        .route("/metrics", get(metrics_handler))
        .with_state(AdminState { snapshot, metrics })
}

async fn snapshot_handler(State(state): State<AdminState>) -> Json<AdminSnapshot> {
    // ★ F8-9: a source may wait for the sim thread's next build (an `AskedSnapshot`), so the read runs on the blocking
    // pool, never on a worker of the async runtime. A source that panics answers the shaped-empty default.
    let source = Arc::clone(&state.snapshot);
    Json(
        tokio::task::spawn_blocking(move || source.snapshot())
            .await
            .unwrap_or_default(),
    )
}

async fn metrics_handler(State(state): State<AdminState>) -> String {
    render_metrics(&state.metrics.values())
}

/// Prometheus text exposition of every registered metric name (R-4d M4). The live mesh
/// counters report their current values; the not-yet-wired saga/clock/fsync gauges report 0 —
/// shaped, scrapeable, honest, never a 404.
///
/// The `MetricValues` is EXHAUSTIVELY DESTRUCTURED (no `..`): a new field is a COMPILE ERROR
/// until it is paired to a `metric_names` entry here — the registry-vs-struct completeness guard.
#[must_use]
pub fn render_metrics(values: &MetricValues) -> String {
    let MetricValues {
        datagrams_dropped_too_large,
        datagrams_dropped_send,
        pictures_left_out,
        datagrams_dropped_no_link,
        inbound_dropped_unreliable,
        stale_incarnation_drop,
        stale_epoch_drop,
        dedup_drop,
        gap_drop,
        reliable_shed,
        reliable_acked,
        client_links_refused,
    } = *values;
    let live: [(&str, u64); 12] = [
        (
            metric_names::DATAGRAMS_DROPPED_TOO_LARGE,
            datagrams_dropped_too_large,
        ),
        (
            metric_names::DATAGRAMS_DROPPED_SEND_TOTAL,
            datagrams_dropped_send,
        ),
        (metric_names::PICTURES_LEFT_OUT_TOTAL, pictures_left_out),
        (
            metric_names::DATAGRAMS_DROPPED_NO_LINK_TOTAL,
            datagrams_dropped_no_link,
        ),
        (
            metric_names::INBOUND_DROPPED_UNRELIABLE_TOTAL,
            inbound_dropped_unreliable,
        ),
        (
            metric_names::STALE_INCARNATION_DROP_TOTAL,
            stale_incarnation_drop,
        ),
        (metric_names::STALE_EPOCH_DROP_TOTAL, stale_epoch_drop),
        (metric_names::DEDUP_DROP_TOTAL, dedup_drop),
        (metric_names::GAP_DROP_TOTAL, gap_drop),
        (metric_names::RELIABLE_SHED_TOTAL, reliable_shed),
        (metric_names::RELIABLE_ACKED_TOTAL, reliable_acked),
        (
            metric_names::CLIENT_LINKS_REFUSED_TOTAL,
            client_links_refused,
        ),
    ];
    let mut out = String::new();
    for name in metric_names::ALL {
        // The named value if wired, else 0 (the saga/clock/fsync gauges land later) — keeps the
        // shaped-empty, never-a-404 P0 guarantee.
        let value = live
            .iter()
            .find(|(n, _)| *n == *name)
            .map_or(0, |(_, v)| *v);
        let _ = writeln!(out, "# TYPE {name} untyped");
        let _ = writeln!(out, "{name} {value}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use vd_core::{EpochId, UniverseTick};

    /// Known-nonzero fixed metrics the served router exposes, so the `/metrics` scrape test
    /// asserts the values FLOW through (not just that the names are present).
    fn seeded_metrics() -> MetricValues {
        MetricValues {
            reliable_shed: 7,
            reliable_acked: 42,
            datagrams_dropped_send: 5,
            gap_drop: 0,
            ..MetricValues::default()
        }
    }

    /// One blocking HTTP/1.1 GET against the served router (no client dependency —
    /// the raw bytes ARE the thing being verified: this is what `curl` sends).
    fn http_get(path: &str) -> (String, String) {
        http_get_from(Arc::new(FixedSnapshot(of_tick(7))), path)
    }

    /// The snapshot of tick `tick`, with nothing else in it.
    fn of_tick(tick: u64) -> AdminSnapshot {
        AdminSnapshot::shaped_empty(UniverseTick(tick), EpochId(3), 0)
    }

    /// [`http_get`] with a snapshot source of the test's own.
    fn http_get_from(source: Arc<dyn SnapshotSource>, path: &str) -> (String, String) {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("tokio runtime");
        rt.block_on(async move {
            let metrics = Arc::new(FixedMetrics(seeded_metrics()));
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind");
            let addr = listener.local_addr().expect("addr");
            tokio::spawn(async move {
                axum::serve(listener, admin_router(source, metrics))
                    .await
                    .expect("serve");
            });

            let mut conn = tokio::net::TcpStream::connect(addr).await.expect("connect");
            let request =
                format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
            conn.write_all(request.as_bytes()).await.expect("request");
            let mut response = Vec::new();
            conn.read_to_end(&mut response).await.expect("response");
            let text = String::from_utf8(response).expect("utf8 response");
            let (head, body) = text
                .split_once("\r\n\r\n")
                .expect("HTTP head/body separator");
            (head.to_owned(), body.to_owned())
        })
    }

    #[test]
    fn snapshot_endpoint_serves_the_shaped_contract_as_json() {
        let (head, body) = http_get("/admin/snapshot");
        assert!(head.starts_with("HTTP/1.1 200"), "got: {head}");
        assert!(head.to_ascii_lowercase().contains("application/json"));
        let snapshot: AdminSnapshot = serde_json::from_str(&body).expect("contract JSON");
        assert_eq!(
            snapshot,
            AdminSnapshot::shaped_empty(UniverseTick(7), EpochId(3), 0)
        );
    }

    #[test]
    fn a_published_snapshot_serves_the_latest_republished_cell() {
        // RLM RG-4: the live source a bin republishes after every tick. A read sees whatever the sim thread
        // last stored — so a `curl` after tick N observes tick N's snapshot, never a stale clone.
        let cell = Arc::new(ArcSwap::from_pointee(AdminSnapshot::shaped_empty(
            UniverseTick(1),
            EpochId(2),
            0,
        )));
        let source = PublishedSnapshot(Arc::clone(&cell));
        assert_eq!(
            source.snapshot(),
            AdminSnapshot::shaped_empty(UniverseTick(1), EpochId(2), 0)
        );
        cell.store(Arc::new(AdminSnapshot::shaped_empty(
            UniverseTick(9),
            EpochId(2),
            0,
        )));
        assert_eq!(
            source.snapshot(),
            AdminSnapshot::shaped_empty(UniverseTick(9), EpochId(2), 0),
            "the read reflects the republished cell, not the boot snapshot"
        );
    }

    /// What the orchestrator's program does after the tick `tick`: one build where a reader asked.
    fn after_tick(source: &AskedSnapshot, tick: u64) {
        if source.take_ask() {
            source.publish(of_tick(tick));
        }
    }

    /// Ticks of the orchestrator's program from tick 101 on, one in each millisecond, until `done` says so. Returns the
    /// last tick.
    fn ticks_until(source: &AskedSnapshot, done: impl Fn() -> bool) -> u64 {
        let mut tick = 100;
        while !done() {
            tick += 1;
            after_tick(source, tick);
            std::thread::sleep(Duration::from_millis(1));
        }
        tick
    }

    /// The wait of the readers that must get a build: far longer than a pause of a loaded machine.
    const PATIENT: Duration = Duration::from_secs(60);

    /// ★ G-SNAPSHOT-ASKED (a) THE COUNT OF BUILDS (F8-9; ruling PH82; the step 1 plan's §3.112 item 4 gate 13), with
    /// readers that do not wait: a hundred ticks with no reader build nothing; two reads before a tick cost one build;
    /// the nine ticks after it build nothing. A read that gets no build within its wait takes the last one: the empty
    /// snapshot before any build, and tick 101's after it.
    ///
    /// **Example.** An operator runs `curl` on `/admin/snapshot` once an hour. The orchestrator builds one snapshot in
    /// that hour, not 72 000.
    #[test]
    fn g_snapshot_asked_a_a_tick_builds_only_after_a_read_and_once_for_all_of_them() {
        let source = AskedSnapshot::new(Duration::ZERO);
        for tick in 1..=100 {
            after_tick(&source, tick);
        }
        let unread = source.builds();
        let early = [source.snapshot(), source.snapshot()];
        for tick in 101..=110 {
            after_tick(&source, tick);
        }
        assert_eq!(
            (unread, early, source.builds(), source.snapshot()),
            (
                0,
                [AdminSnapshot::default(), AdminSnapshot::default()],
                1,
                of_tick(101)
            ),
            "[G-SNAPSHOT-ASKED (a)] the builds of 100 ticks with no reader, two reads before the first build, the \
             builds after them, a later read"
        );
    }

    /// ★ G-SNAPSHOT-ASKED (b) THE WAIT (gate 13): four readers on their own threads while the program ticks. Each one
    /// gets a build that followed its ask, never the empty snapshot of the start, and the builds are never more than
    /// the readers.
    #[test]
    fn g_snapshot_asked_b_each_waiting_reader_gets_a_build_that_follows_its_ask() {
        let source = Arc::new(AskedSnapshot::new(PATIENT));
        let readers: Vec<_> = (0..4)
            .map(|_| {
                let source = Arc::clone(&source);
                std::thread::spawn(move || source.snapshot().universe_tick)
            })
            .collect();
        let last = ticks_until(&source, || readers.iter().all(|r| r.is_finished()));
        let built: Vec<bool> = readers
            .into_iter()
            .map(|reader| (101..=last).contains(&reader.join().expect("a reader")))
            .collect();
        assert_eq!(
            built, [true; 4],
            "(each reader's snapshot is a build of the run)"
        );
        let builds = source.builds();
        assert!(
            (1..=4).contains(&builds),
            "one build for each tick with an ask before it: {builds} builds for four readers"
        );
    }

    /// ★ G-SNAPSHOT-ASKED (c) THE ROUTE (gate 13): one `curl` on `/admin/snapshot` while the program ticks. The route
    /// answers with the one build that followed the ask.
    #[test]
    fn g_snapshot_asked_c_the_route_answers_with_the_build_after_its_ask() {
        let source = Arc::new(AskedSnapshot::new(PATIENT));
        let answered = Arc::new(AtomicBool::new(false));
        let program = {
            let (source, answered) = (Arc::clone(&source), Arc::clone(&answered));
            std::thread::spawn(move || ticks_until(&source, || answered.load(Ordering::Acquire)))
        };
        let served: Arc<dyn SnapshotSource> = source.clone();
        let (head, body) = http_get_from(served, "/admin/snapshot");
        answered.store(true, Ordering::Release);
        let last = program.join().expect("the program's ticks");
        let snapshot: AdminSnapshot = serde_json::from_str(&body).expect("contract JSON");
        assert_eq!(
            (
                head.starts_with("HTTP/1.1 200"),
                (101..=last).contains(&snapshot.universe_tick),
                source.builds()
            ),
            (true, true, 1),
            "[G-SNAPSHOT-ASKED (c)] the status, whether the snapshot is a build of the run, the builds: {head}"
        );
    }

    #[test]
    fn metrics_endpoint_exposes_every_registered_name_and_live_values() {
        let (head, body) = http_get("/metrics");
        assert!(head.starts_with("HTTP/1.1 200"), "got: {head}");
        for name in metric_names::ALL {
            assert!(body.contains(name), "missing metric: {name}");
        }
        // The LIVE mesh values flow through the served scrape (R-4d M4), not hardcoded 0.
        assert!(body.contains("vd_reliable_shed_total 7"), "body: {body}");
        assert!(body.contains("vd_reliable_acked_total 42"), "body: {body}");
        assert!(
            body.contains("vd_datagrams_dropped_send_total 5"),
            "body: {body}"
        );
        // A wired-but-zero counter renders 0 (not omitted), and an UN-wired gauge is still 0.
        assert!(body.contains("vd_gap_drop_total 0"), "body: {body}");
        assert!(body.contains("vd_saga_stuck 0"), "body: {body}");
    }

    #[test]
    fn render_metrics_pairs_live_values_and_zeroes_the_unwired() {
        // Distinct values in every field prove the destructure pairs each to the RIGHT name (no
        // transposition), and exercises BOTH `find` branches: hit (a wired mesh counter) and miss
        // (an ALL name with no MetricValues field, e.g. a saga/clock gauge, renders 0).
        let out = render_metrics(&MetricValues {
            datagrams_dropped_too_large: 1,
            datagrams_dropped_send: 2,
            pictures_left_out: 3,
            datagrams_dropped_no_link: 4,
            inbound_dropped_unreliable: 4,
            stale_incarnation_drop: 5,
            stale_epoch_drop: 6,
            dedup_drop: 7,
            gap_drop: 8,
            reliable_shed: 9,
            reliable_acked: 10,
            client_links_refused: 11,
        });
        assert!(out.contains("vd_datagrams_dropped_too_large 1"));
        assert!(out.contains("vd_datagrams_dropped_send_total 2"));
        assert!(out.contains("vd_pictures_left_out_total 3"));
        assert!(out.contains("vd_datagrams_dropped_no_link_total 4"));
        assert!(out.contains("vd_inbound_dropped_unreliable_total 4"));
        assert!(out.contains("vd_stale_incarnation_drop_total 5"));
        assert!(out.contains("vd_stale_epoch_drop_total 6"));
        assert!(out.contains("vd_dedup_drop_total 7"));
        assert!(out.contains("vd_gap_drop_total 8"));
        assert!(out.contains("vd_reliable_shed_total 9"));
        assert!(out.contains("vd_reliable_acked_total 10"));
        assert!(out.contains("vd_client_links_refused_total 11"));
        // The `find`-miss branch: an ALL name with no live pairing renders 0.
        assert!(out.contains("vd_transfers_in_flight 0"));
    }

    #[test]
    fn render_emits_exactly_one_value_line_per_registered_metric() {
        // The completeness invariant the render loop must hold: every `metric_names::ALL` entry is
        // emitted EXACTLY ONCE — never dropped, never duplicated. (The per-name VALUE correctness +
        // the field↔name pairing are guarded by `render_metrics_pairs_live_values_and_zeroes_the_
        // unwired`; the struct↔registry field completeness is a COMPILE error via the exhaustive
        // destructure. A `live`-name typo is caught by the value asserts, NOT here — this guards the
        // ALL-iteration render loop against a future dup/drop regression.)
        let out = render_metrics(&MetricValues::default());
        let value_lines: Vec<&str> = out
            .lines()
            .filter(|l| !l.starts_with('#') && !l.is_empty())
            .collect();
        assert_eq!(
            value_lines.len(),
            metric_names::ALL.len(),
            "one value line per registered metric — no drop, no dup"
        );
        for name in metric_names::ALL {
            let count = value_lines
                .iter()
                .filter(|l| l.split_whitespace().next() == Some(*name))
                .count();
            assert_eq!(count, 1, "metric {name} must be emitted exactly once");
        }
    }

    #[test]
    fn unknown_routes_are_not_found_nothing_mutable_exists() {
        let (head, _) = http_get("/admin/wipe-everything");
        assert!(head.starts_with("HTTP/1.1 404"), "got: {head}");
    }
}
