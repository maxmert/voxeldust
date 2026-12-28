//! Bin-shell support: typed environment configuration and the real-time tick
//! pacer. Lives HERE (not in the 4-line bins) so every line is testable — bins
//! stay thin shells excluded from coverage, this module does not.

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::time::{Duration, Instant};

use vd_core::NodeId;

/// Configuration errors are operator errors: typed, loud, at boot.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ConfigError {
    #[error("missing required variable {0}")]
    Missing(String),
    #[error("variable {key} has unparseable value {value:?}")]
    Unparseable { key: String, value: String },
}

/// A typed view over environment-style key/value config.
pub struct EnvConfig {
    vars: BTreeMap<String, String>,
}

impl EnvConfig {
    #[must_use]
    pub fn new(vars: BTreeMap<String, String>) -> EnvConfig {
        EnvConfig { vars }
    }

    /// Snapshot the real process environment.
    #[must_use]
    pub fn from_process_env() -> EnvConfig {
        EnvConfig {
            vars: std::env::vars().collect(),
        }
    }

    fn raw(&self, key: &str) -> Result<&str, ConfigError> {
        self.vars
            .get(key)
            .map(String::as_str)
            .ok_or_else(|| ConfigError::Missing(key.to_owned()))
    }

    /// A required string value.
    ///
    /// # Errors
    /// [`ConfigError::Missing`].
    pub fn string(&self, key: &str) -> Result<String, ConfigError> {
        self.raw(key).map(str::to_owned)
    }

    /// A required parseable value (u64, f64, SocketAddr, …).
    ///
    /// # Errors
    /// [`ConfigError`] on absence or parse failure.
    pub fn parse<T: std::str::FromStr>(&self, key: &str) -> Result<T, ConfigError> {
        let value = self.raw(key)?;
        value.parse().map_err(|_| ConfigError::Unparseable {
            key: key.to_owned(),
            value: value.to_owned(),
        })
    }

    /// A parseable value that DEFAULTS on absence but still ERRORS on a present-but-unparseable value
    /// (a typo is never silently defaulted). For operational params with a sane built-in default
    /// (Slice 2a saga deadlines) so a deployment works out-of-the-box yet a bad override fails loud.
    ///
    /// # Errors
    /// [`ConfigError::Unparseable`] when the key is present but does not parse.
    pub fn parse_or<T: std::str::FromStr>(&self, key: &str, default: T) -> Result<T, ConfigError> {
        match self.raw(key) {
            Ok(value) => value.parse().map_err(|_| ConfigError::Unparseable {
                key: key.to_owned(),
                value: value.to_owned(),
            }),
            Err(_) => Ok(default),
        }
    }

    /// A `NodeId` (plain u64).
    ///
    /// # Errors
    /// [`ConfigError`] on absence or parse failure.
    pub fn node_id(&self, key: &str) -> Result<NodeId, ConfigError> {
        self.parse::<u64>(key).map(NodeId)
    }

    /// A boolean env flag: absent ⇒ `false`; `1`/`true`/`yes` ⇒ true; `0`/`false`/`no`/empty ⇒ false;
    /// anything else is a LOUD [`ConfigError::Unparseable`] (a typo like `VD_FOO=treu` is never silently
    /// treated as false). The ONE bool-parsing home (cloud-ready k3d Slice 2 — `vd_bins::parse_bool_env`
    /// delegates here, and the cloud footgun preflight reads the ephemeral escapes through it).
    ///
    /// # Errors
    /// [`ConfigError::Unparseable`] on a present-but-non-boolean value.
    pub fn bool(&self, key: &str) -> Result<bool, ConfigError> {
        match self.raw(key) {
            Err(_) => Ok(false),
            Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
                "1" | "true" | "yes" => Ok(true),
                "0" | "false" | "no" | "" => Ok(false),
                _ => Err(ConfigError::Unparseable {
                    key: key.to_owned(),
                    value: v.to_owned(),
                }),
            },
        }
    }

    /// The peer address book: `"1=127.0.0.1:5001,2=127.0.0.1:5002"`.
    ///
    /// # Errors
    /// [`ConfigError`] on absence or any malformed entry.
    pub fn peer_book(&self, key: &str) -> Result<BTreeMap<NodeId, SocketAddr>, ConfigError> {
        let value = self.raw(key)?;
        let mut book = BTreeMap::new();
        for entry in value.split(',').filter(|e| !e.is_empty()) {
            let Some((id, addr)) = entry.split_once('=') else {
                return Err(ConfigError::Unparseable {
                    key: key.to_owned(),
                    value: entry.to_owned(),
                });
            };
            let id: u64 = id.parse().map_err(|_| ConfigError::Unparseable {
                key: key.to_owned(),
                value: entry.to_owned(),
            })?;
            let addr: SocketAddr = addr.parse().map_err(|_| ConfigError::Unparseable {
                key: key.to_owned(),
                value: entry.to_owned(),
            })?;
            book.insert(NodeId(id), addr);
        }
        Ok(book)
    }

    /// The peer DNS-name book for the auto-resolver: `"1=vd-orch-0.vd-orch...:9000,2=..."`. Identical to
    /// [`peer_book`](Self::peer_book) EXCEPT the `host:port` is kept UN-resolved (a `String`) — the peer
    /// auto-resolver re-resolves it periodically. Absent ⇒ no auto-resolver is spawned (byte-identical to today).
    ///
    /// # Errors
    /// [`ConfigError`] on absence or any malformed entry (a missing `=` or an unparseable NodeId).
    pub fn peer_hosts(&self, key: &str) -> Result<BTreeMap<NodeId, String>, ConfigError> {
        let value = self.raw(key)?;
        let mut hosts = BTreeMap::new();
        for entry in value.split(',').filter(|e| !e.is_empty()) {
            let Some((id, host)) = entry.split_once('=') else {
                return Err(ConfigError::Unparseable {
                    key: key.to_owned(),
                    value: entry.to_owned(),
                });
            };
            let id: u64 = id.parse().map_err(|_| ConfigError::Unparseable {
                key: key.to_owned(),
                value: entry.to_owned(),
            })?;
            hosts.insert(NodeId(id), host.to_owned());
        }
        Ok(hosts)
    }

    /// A comma-separated NodeId list: `"2,3,4"`.
    ///
    /// # Errors
    /// [`ConfigError`] on absence or any malformed entry.
    pub fn node_list(&self, key: &str) -> Result<Vec<NodeId>, ConfigError> {
        let value = self.raw(key)?;
        let mut out = Vec::new();
        for entry in value.split(',').filter(|e| !e.is_empty()) {
            let id: u64 = entry.parse().map_err(|_| ConfigError::Unparseable {
                key: key.to_owned(),
                value: entry.to_owned(),
            })?;
            out.push(NodeId(id));
        }
        Ok(out)
    }

    /// A 32-byte hex key (auth verifying keys, seeds).
    ///
    /// # Errors
    /// [`ConfigError`] on absence, non-hex content, or wrong length.
    pub fn hex32(&self, key: &str) -> Result<[u8; 32], ConfigError> {
        let value = self.raw(key)?;
        let err = || ConfigError::Unparseable {
            key: key.to_owned(),
            value: value.to_owned(),
        };
        if value.len() != 64 {
            return Err(err());
        }
        let mut out = [0u8; 32];
        for (i, byte) in out.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&value[2 * i..2 * i + 2], 16).map_err(|_| err())?;
        }
        Ok(out)
    }
}

/// Lowercase-hex-encode bytes — the exact inverse of [`EnvConfig::hex32`]. ONE
/// encoder for every site that renders a key/seed to env or the wire (the launcher
/// and the parity test both need it). Allocation-free over the byte slice.
#[must_use]
pub fn hex32_encode(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        // Writing to a String is infallible.
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// A drift-free fixed-rate tick pacer: deadlines advance by exact periods from
/// genesis (`next += period`), so a slow tick is followed by catch-up rather than
/// permanent phase drift. Production pacing lives HERE, behind the io seam — the
/// sim thread only ever calls a blocking `wait`.
pub struct TickPacer {
    period: Duration,
    next_deadline: Instant,
}

impl TickPacer {
    #[must_use]
    pub fn new(tick_hz: u32) -> TickPacer {
        let period = Duration::from_secs(1) / tick_hz.max(1);
        TickPacer {
            period,
            next_deadline: Instant::now() + period,
        }
    }

    /// Block until the next tick deadline; returns how many periods PASSED since the last one: one on schedule, and one more
    /// for each deadline that the tick ran over. ★ No time is lost (F8-16b, ruling PH83; the step 1 plan's §3.124 part A2):
    /// the caller goes on by as many ticks. (Before, it gave back one less than it had passed over, and nobody read it.)
    ///
    /// **Example.** A planet's computer writes its store for 70 ms at 20 ticks a second. The tick ran over one deadline, the
    /// next one comes 100 ms behind the last, and two periods passed.
    ///
    /// ★ F8-16c (ruling PH83; the step 1 plan's §3.126, rule C-5 (c); a reader's finding): the deadlines that passed while it slept count
    /// too, because the machine can stop a program there as well. **Example.** The planet's computer waits for its next tick, and its
    /// machine takes the processor away for eight seconds. The next tick hears of the eight seconds, so it does not run the planet on a
    /// lease that is over. Before, the tick behind it heard of them.
    pub fn wait(&mut self) -> u32 {
        self.wait_on(&mut Instant::now, &mut std::thread::sleep)
    }

    /// [`wait`](Self::wait) by the clock `now`, which goes on while `sleep` sleeps.
    fn wait_on(
        &mut self,
        now: &mut dyn FnMut() -> Instant,
        sleep: &mut dyn FnMut(Duration),
    ) -> u32 {
        let ran_over = self.deadlines_until(now());
        sleep(self.next_deadline.saturating_duration_since(now()));
        self.next_deadline += self.period;
        1 + ran_over + self.deadlines_until(now())
    }

    /// How many deadlines passed until `now`. Behind them the next one is ahead.
    fn deadlines_until(&mut self, now: Instant) -> u32 {
        let mut passed = 0;
        while now >= self.next_deadline {
            self.next_deadline += self.period;
            passed += 1;
        }
        passed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(pairs: &[(&str, &str)]) -> EnvConfig {
        EnvConfig::new(
            pairs
                .iter()
                .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                .collect(),
        )
    }

    #[test]
    fn typed_accessors_parse_and_reject() {
        let env = cfg(&[
            ("VD_NODE_ID", "7"),
            ("VD_BIND", "127.0.0.1:5000"),
            ("VD_TICK_HZ", "20"),
            ("VD_SPEED", "2.5"),
            ("BAD", "xyz"),
        ]);
        assert_eq!(env.node_id("VD_NODE_ID"), Ok(NodeId(7)));
        assert_eq!(
            env.parse::<SocketAddr>("VD_BIND"),
            Ok("127.0.0.1:5000".parse().expect("addr"))
        );
        assert_eq!(env.parse::<u32>("VD_TICK_HZ"), Ok(20));
        assert_eq!(env.parse::<f64>("VD_SPEED"), Ok(2.5));
        assert_eq!(env.string("VD_BIND").as_deref(), Ok("127.0.0.1:5000"));
        assert_eq!(
            env.parse::<u64>("MISSING"),
            Err(ConfigError::Missing("MISSING".to_owned()))
        );
        assert_eq!(
            env.parse::<u64>("BAD"),
            Err(ConfigError::Unparseable {
                key: "BAD".to_owned(),
                value: "xyz".to_owned(),
            })
        );
        // The process-env constructor exists and snapshots SOMETHING.
        let _ = EnvConfig::from_process_env();
    }

    #[test]
    fn parse_or_defaults_on_absence_but_errors_on_a_bad_value() {
        // Slice 2a: the saga deadlines default on absence (the orchestrator works out-of-the-box)
        // but a present-but-unparseable override fails LOUD (never silently defaulted).
        let env = cfg(&[("GOOD", "42"), ("BAD", "xyz")]);
        assert_eq!(
            env.parse_or::<u64>("GOOD", 7),
            Ok(42),
            "present + parseable → the value"
        );
        assert_eq!(
            env.parse_or::<u64>("MISSING", 7),
            Ok(7),
            "absent → the default"
        );
        assert_eq!(
            env.parse_or::<u64>("BAD", 7),
            Err(ConfigError::Unparseable {
                key: "BAD".to_owned(),
                value: "xyz".to_owned(),
            }),
            "present but unparseable → a loud error, not the default"
        );
    }

    #[test]
    fn peer_books_and_node_lists_parse_and_reject() {
        let env = cfg(&[
            ("PEERS", "1=127.0.0.1:5001,2=127.0.0.1:5002"),
            ("EMPTY", ""),
            ("NO_EQ", "1:127.0.0.1:5001"),
            ("BAD_ID", "x=127.0.0.1:5001"),
            ("BAD_ADDR", "1=nowhere"),
            ("LIST", "2,3,4"),
            ("BAD_LIST", "2,x"),
        ]);
        let book = env.peer_book("PEERS").expect("parses");
        assert_eq!(book.len(), 2);
        assert_eq!(
            book[&NodeId(1)],
            "127.0.0.1:5001".parse::<SocketAddr>().expect("addr")
        );
        assert_eq!(env.peer_book("EMPTY"), Ok(BTreeMap::new()));
        for bad in ["NO_EQ", "BAD_ID", "BAD_ADDR"] {
            let err = env.peer_book(bad).expect_err("rejected");
            assert!(
                matches!(err, ConfigError::Unparseable { .. }),
                "{bad}: {err}"
            );
        }
        assert_eq!(
            env.node_list("LIST"),
            Ok(vec![NodeId(2), NodeId(3), NodeId(4)])
        );
        assert!(env.node_list("BAD_LIST").is_err());
        assert_eq!(
            env.peer_book("MISSING"),
            Err(ConfigError::Missing("MISSING".to_owned()))
        );
    }

    #[test]
    fn peer_hosts_keeps_the_host_string_unresolved() {
        let env = cfg(&[
            (
                "HOSTS",
                "1=vd-orch-0.vd-orch.ns.svc:9000,2=vd-gateway-0.vd-gateway.ns.svc:9000",
            ),
            ("EMPTY", ""),
            ("NO_EQ", "1:vd-orch-0:9000"),
            ("BAD_ID", "x=vd-orch-0:9000"),
        ]);
        let hosts = env.peer_hosts("HOSTS").expect("parses");
        assert_eq!(hosts.len(), 2);
        // The DNS NAME stays UN-resolved (unlike peer_book, which SocketAddr-parses) — the auto-resolver
        // resolves it periodically. A `host:port` that is NOT a literal addr is VALID here.
        assert_eq!(hosts[&NodeId(1)], "vd-orch-0.vd-orch.ns.svc:9000");
        assert_eq!(env.peer_hosts("EMPTY"), Ok(BTreeMap::new()));
        for bad in ["NO_EQ", "BAD_ID"] {
            let err = env.peer_hosts(bad).expect_err("rejected");
            assert!(
                matches!(err, ConfigError::Unparseable { .. }),
                "{bad}: {err}"
            );
        }
        assert_eq!(
            env.peer_hosts("MISSING"),
            Err(ConfigError::Missing("MISSING".to_owned()))
        );
    }

    #[test]
    fn hex32_parses_and_rejects() {
        let hex = "42".repeat(32);
        let env = cfg(&[
            ("KEY", hex.as_str()),
            ("SHORT", "abcd"),
            ("NOT_HEX", &"zz".repeat(32)),
        ]);
        assert_eq!(env.hex32("KEY"), Ok([0x42; 32]));
        assert!(env.hex32("SHORT").is_err());
        assert!(env.hex32("NOT_HEX").is_err());
    }

    #[test]
    fn hex32_encode_is_the_inverse_of_hex32() {
        let bytes = [0x42; 32];
        let hex = hex32_encode(&bytes);
        assert_eq!(hex, "42".repeat(32));
        let env = cfg(&[("KEY", hex.as_str())]);
        assert_eq!(env.hex32("KEY"), Ok(bytes));
        // A mixed payload round-trips byte-for-byte and is zero-padded per byte.
        let mixed = [0x00u8, 0x0f, 0xa0, 0xff];
        assert_eq!(hex32_encode(&mixed), "000fa0ff");
    }

    #[test]
    fn errors_display() {
        assert_eq!(
            ConfigError::Missing("X".to_owned()).to_string(),
            "missing required variable X"
        );
        assert_eq!(
            ConfigError::Unparseable {
                key: "K".to_owned(),
                value: "v".to_owned(),
            }
            .to_string(),
            "variable K has unparseable value \"v\""
        );
    }

    #[test]
    fn pacer_holds_the_rate_and_says_how_many_periods_passed() {
        // 200 Hz: 10 ticks should take ~50ms (generous bounds; property not speed).
        const TICKS: u32 = 10;
        let mut pacer = TickPacer::new(200);
        let period = pacer.period;
        let started = Instant::now();
        let mut passed = 0;
        for _ in 0..TICKS {
            passed += pacer.wait();
        }
        let elapsed = started.elapsed();
        assert!(elapsed >= Duration::from_millis(45), "paced: {elapsed:?}");
        assert!(
            elapsed < Duration::from_millis(500),
            "not stuck: {elapsed:?}"
        );
        // ★ THIS WAS `assert_eq!(overruns, 0, "no overruns on an idle loop")`, and that asserted the
        // MACHINE was idle, not that the pacer was right. The loop is only idle if nothing else on the
        // host is running — which a test suite cannot promise, and a full-workspace run does not: at
        // 200 Hz a tick is 5 ms, and the scheduler alone can push a thread past that. OBSERVED going
        // red in a full-workspace run on 2026-08-27 while passing 5/5 in isolation, for a pacer that
        // had done exactly the right thing. A gate that fails on load rather than on defect teaches
        // people to re-run it, which is worse than not having it.
        //
        // The property that IS the pacer's own, and holds on any machine at any load: **every period
        // it reports must be backed by real time actually spent, and no period that passed is lost.** It may
        // not invent one, and it may not absorb one silently (★ F8-16b: the universe goes on by them). One period
        // of slack because the clock is read just after the pacer is built, so the test's own baseline starts
        // fractionally late.
        assert!(
            passed >= TICKS,
            "each tick is a period at least: {passed} of {TICKS}"
        );
        assert!(
            elapsed + period >= period * passed,
            "a period must be real time, not a miscount: {passed} reported over {elapsed:?}"
        );
        assert!(
            elapsed <= pacer.next_deadline - started,
            "no period is lost: the next deadline is {passed} periods and one behind the start"
        );
        // A deliberately slow tick is reported with all its periods, then recovered. This arm is where the
        // consistency rule above earns its keep: on an idle machine that rule collapses into the
        // pacing bound, so the count must also be driven where an overrun REALLY exists.
        const STALL: Duration = Duration::from_millis(30);
        let stalled_at = pacer.next_deadline;
        std::thread::sleep(STALL);
        let reported = pacer.wait();
        // A stall of 30 ms at a 5 ms period is six periods, and the deadline that comes next ends one more. The
        // count is the arithmetic of the deadlines themselves, which owe the scheduler nothing.
        let skipped = (STALL.as_nanos() / period.as_nanos()) as u32;
        assert!(reported >= skipped, "the stall was counted: {reported}");
        assert_eq!(
            pacer.next_deadline - stalled_at,
            period * reported,
            "each period that passed is counted once"
        );
        // NO "and the next tick reports 0" ASSERTION HERE, deliberately. That is the same wall-clock
        // claim about an idle machine that this test was just repaired for — it would pass alone and
        // go red in a loaded suite, for a pacer doing the right thing. Recovery is instead read from
        // the deadline itself, which is arithmetic and owes the scheduler nothing: after a stall the
        // pacer must be scheduled AHEAD, never carrying the lost periods forward as a standing debt.
        assert!(
            pacer.next_deadline > stalled_at,
            "the stall did not become a permanent deficit"
        );
    }

    /// ★ G-PACER, THE TIME THAT PASSED IS TOLD TO THE NEXT TICK (F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-5 (c); written
    /// before its run; a reader found the gap). The pacer waits on a clock that the test holds, with 50 ms in a period. Each turn is a
    /// tick that works for some time, and a wait that ends some time later than it was to end. Required, exact: how many periods passed
    /// since the turn before, for how long the wait was to be, and when it ends. No period is lost, and none is told a turn later:
    /// - a wait that ends half a second late tells ten periods more at once;
    /// - one that ends 49 ms late tells one period, and one that ends 50 ms late tells one more.
    ///
    /// **Example.** The machine of the planet's computer stops all its programs for ten seconds. The planet's computer waits for its next
    /// tick for most of its time, so the stop falls into a wait. Its first tick behind it knows that ten seconds passed, and it holds
    /// nothing until it has asked. Before, that first tick ran as if nothing had happened: 50 ms of a planet that another computer has.
    ///
    /// PREDICTED before the rule: FAILS at the third turn: one period, and the ten others in the turn behind it.
    #[test]
    fn g_pacer_a_stop_inside_the_wait_is_told_to_the_next_tick() {
        let ms = Duration::from_millis;
        let started = Instant::now();
        let at = std::cell::Cell::new(ms(0));
        let mut pacer = TickPacer {
            period: ms(50),
            next_deadline: started + ms(50),
        };
        let mut turn = |works: u64, late: u64| {
            at.set(at.get() + ms(works));
            let mut waits = ms(0);
            let passed = pacer.wait_on(&mut || started + at.get(), &mut |long| {
                waits = long;
                at.set(at.get() + long + ms(late));
            });
            (passed, waits.as_millis(), at.get().as_millis())
        };
        let turns = [
            turn(10, 0),
            turn(10, 1),
            turn(10, 500),
            turn(10, 0),
            turn(120, 0),
            turn(10, 49),
            turn(10, 50),
        ];
        assert_eq!(
            turns,
            [
                (1, 40, 50),
                (1, 40, 101),
                (11, 39, 650),
                (1, 40, 700),
                (3, 30, 850),
                (1, 40, 949),
                (3, 41, 1_050),
            ],
            "[G-PACER] (periods that passed, how long it was to wait, when the wait ended) of each turn"
        );
    }
}
