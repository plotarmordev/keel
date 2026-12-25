//! `--node auto`: a lease runs on the freest node that satisfies it right now, never on a fenced
//! one, and waits across every qualifying node when all are busy.

use keel::config::{KeelConfig, Priority};
use keel::jobs::{JobState, JobStore};
use keel::queue::{
    daemon_tick, enqueue_lease, ensure_target_layout, explain_lease, list_queue, run_lease,
    EnqueueOptions, GpuMode, LeaseState, QueueViewEntry, RunOptions, EXIT_TIMEOUT,
};
use keel::telemetry::{KeelState, NodeSnapshot};
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const WAIT: Duration = Duration::from_secs(20);

struct Rig {
    tmp: tempfile::TempDir,
    cfg: KeelConfig,
    cfg_path: PathBuf,
}

/// Three GPU nodes plus a Mac. `node-b` serves a resident model whose pause window is closed.
fn rig() -> Rig {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    fs::write(root.join("b-window.json"), r#"{"state":"closed"}"#).unwrap();
    let cfg_path = root.join("keel.toml");
    fs::write(
        &cfg_path,
        format!(
            r#"state_dir = "{0}/state"
lock_dir = "{0}/locks"
[[nodes]]
name = "mac"
kind = "macos"
[[nodes]]
name = "node-a"
kind = "linux-nvidia"
ssh_host = "host-a"
[[nodes]]
name = "node-b"
kind = "linux-nvidia"
ssh_host = "host-b"
pause_window_file = "{0}/b-window.json"
[[nodes]]
name = "node-c"
kind = "linux-nvidia"
ssh_host = "host-c"
[[services]]
name = "resident-llm"
node = "node-b"
resident_process_match = ["resident-llm"]
pause_window_file = "{0}/b-window.json"
"#,
            root.display()
        ),
    )
    .unwrap();
    let cfg = KeelConfig::load_or_default(Some(&cfg_path)).unwrap();
    Rig { tmp, cfg, cfg_path }
}

impl Rig {
    fn candidates(&self) -> Vec<String> {
        let (targets, auto) = self
            .cfg
            .resolve_placement(Some("auto"), None, Some("linux-nvidia"), false, false)
            .unwrap();
        assert!(auto);
        targets
    }

    /// Fresh telemetry: `(target, free RAM GB, unattributed GPU use)`.
    fn telemetry(&self, nodes: &[(&str, f64, bool)]) {
        let now = chrono::Utc::now();
        let state = KeelState {
            timestamp_utc: now.to_rfc3339(),
            timestamp_epoch: now.timestamp(),
            pause_windows: HashMap::new(),
            pause_window_until: HashMap::new(),
            thermal: HashMap::new(),
            nodes: nodes
                .iter()
                .map(|&(t, free, external)| NodeSnapshot {
                    name: t.into(),
                    lock_target: t.into(),
                    reachable: true,
                    ram_total_gb: Some(128.0),
                    ram_available_gb: Some(free),
                    external_manual_busy: external,
                    external_manual_reason: external
                        .then(|| format!("external/manual GPU VRAM in use on {t}")),
                    ..NodeSnapshot::default()
                })
                .collect(),
            services: vec![],
            queue_total: 0,
            worth_it_24h: Default::default(),
        };
        fs::create_dir_all(&self.cfg.state_dir).unwrap();
        fs::write(
            self.cfg.state_json_path(),
            serde_json::to_string(&state).unwrap(),
        )
        .unwrap();
        self.memory_telemetry(nodes, now.timestamp());
    }

    fn memory_telemetry(&self, nodes: &[(&str, f64, bool)], at: i64) {
        for &(target, free, _) in nodes {
            let guard = serde_json::json!({"samples": [{"at": at, "total_gb": 128.0,
                "available_gb": free, "pressure": "normal"}], "reported": false});
            fs::write(
                self.cfg.state_dir.join(format!("memory-{target}.json")),
                guard.to_string(),
            )
            .unwrap();
        }
    }

    /// Hold `target`'s GPU lock the way a running exclusive lease does.
    fn hold(&self, target: &str) -> File {
        let layout = ensure_target_layout(self.cfg.effective_lock_dir(), None, target).unwrap();
        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(layout.active_lock)
            .unwrap();
        assert_eq!(
            unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) },
            0
        );
        f
    }

    fn out(&self, name: &str) -> PathBuf {
        self.tmp.path().join(name)
    }

    fn run_opts(&self, out: &Path, then: &str, timeout_secs: u64) -> RunOptions {
        RunOptions {
            targets: self.candidates(),
            auto_place: true,
            ram_gb: 0.0,
            cpu: Default::default(),
            gpu_mode: GpuMode::Exclusive,
            priority: Priority::P1,
            max_secs: 60,
            timeout_secs,
            yield_grace_secs: 1,
            owner: "tester".into(),
            job_key: None,
            lease_id: None,
            notify: None,
            remote: false,
            interruptible: false,
            no_preflight: false,
            cmd: report_selection(out, then),
        }
    }

    fn entry(&self, pred: impl Fn(&QueueViewEntry) -> bool) -> Option<QueueViewEntry> {
        list_queue(&self.cfg).unwrap().into_iter().find(pred)
    }
}

/// A command that writes where it was placed, then optionally keeps running.
fn report_selection(out: &Path, then: &str) -> Vec<String> {
    vec![
        "/bin/sh".into(),
        "-c".into(),
        format!(
            "printf '%s %s' \"$KEEL_SELECTED_NODE\" \"$KEEL_SELECTED_SSH_HOST\" > '{}'; {then}",
            out.display()
        ),
    ]
}

fn wait_for<T>(what: &str, mut probe: impl FnMut() -> Option<T>) -> T {
    let deadline = Instant::now() + WAIT;
    loop {
        if let Some(found) = probe() {
            return found;
        }
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(25));
    }
}

#[test]
fn placement_resolution_filters_by_kind_and_remote_and_keeps_explicit_targets_unchanged() {
    let rig = rig();
    let cfg = &rig.cfg;
    let all = cfg
        .resolve_placement(Some("any"), None, None, false, false)
        .unwrap();
    assert_eq!(
        all,
        (
            vec![
                "mac".into(),
                "node-a".into(),
                "node-b".into(),
                "node-c".into()
            ],
            true
        )
    );
    let remote = cfg
        .resolve_placement(Some("AUTO"), None, None, true, false)
        .unwrap();
    assert_eq!(remote.0, vec!["node-a", "node-b", "node-c"]);
    let mac = cfg
        .resolve_placement(Some("auto"), None, Some("macos"), false, false)
        .unwrap();
    assert_eq!(mac.0, vec!["mac"]);
    assert!(cfg
        .resolve_placement(Some("auto"), None, Some("macos"), true, false)
        .is_err());
    assert!(cfg
        .resolve_placement(Some("auto"), None, Some("tpu"), false, false)
        .is_err());
    assert!(cfg
        .resolve_placement(Some("auto"), Some("node-a"), None, false, false)
        .is_err());
    // Explicit targets keep their old meaning; `--kind` is only for auto placement.
    assert_eq!(
        cfg.resolve_placement(Some("node-c,node-a"), None, None, false, false)
            .unwrap(),
        (vec!["node-a".into(), "node-c".into()], false)
    );
    assert!(cfg
        .resolve_placement(Some("node-a"), None, Some("linux-nvidia"), false, false)
        .is_err());
    // A restarted waiter replays its candidate list as an explicit any-of set.
    assert_eq!(
        cfg.resolve_placement(Some("node-a,node-c"), None, None, false, true)
            .unwrap(),
        (vec!["node-a".into(), "node-c".into()], true)
    );
    // A configured group (or node) named `any` keeps its explicit meaning.
    let mut named = cfg.clone();
    named.groups.insert("any".into(), vec!["node-a".into()]);
    assert_eq!(
        named
            .resolve_placement(Some("any"), None, None, false, false)
            .unwrap(),
        (vec!["node-a".into()], false)
    );
}

#[test]
fn replay_uses_only_remaining_canonical_candidates() {
    let mut rig = rig();
    rig.cfg.nodes[0].aliases.push("node-c".into());
    rig.cfg
        .groups
        .insert("node-c".into(), vec!["node-a".into()]);
    let placed = rig
        .cfg
        .resolve_placement(Some("removed,node-c"), None, None, true, true)
        .unwrap();
    assert_eq!(placed.0, ["node-c"]);
    assert_eq!(
        rig.cfg
            .node_by_lock_target(&placed.0[0])
            .unwrap()
            .ssh_host
            .as_deref(),
        Some("host-c")
    );
    assert!(rig
        .cfg
        .resolve_placement(Some("removed"), None, None, false, true)
        .is_err());
}

#[test]
fn auto_skips_broken_lock_tree_and_impossible_remote_without_losing_alignment() {
    let mut rig = rig();
    rig.telemetry(&[
        ("node-a", 120.0, false),
        ("node-b", 100.0, false),
        ("node-c", 80.0, false),
    ]);
    let root = rig.cfg.effective_lock_dir();
    fs::create_dir_all(root).unwrap();
    fs::write(root.join("node-a"), "not a directory").unwrap();
    rig.cfg.nodes[2].ram_total_gb = Some(8.0);
    let out = rig.out("placed");
    let mut opts = rig.run_opts(&out, "", 3);
    opts.ram_gb = 10.0;
    assert_eq!(run_lease(&rig.cfg, &opts).unwrap(), 0);
    assert_eq!(fs::read_to_string(&out).unwrap(), "node-c host-c");
    opts.targets = vec!["node-b".into()];
    assert!(run_lease(&rig.cfg, &opts)
        .unwrap_err()
        .contains("can never fit"));
    assert!(list_queue(&rig.cfg).unwrap().is_empty());
}

#[test]
fn preflight_requires_the_configured_window_and_its_own_deadline() {
    let rig = rig();
    rig.telemetry(&[("node-b", 90.0, false)]);
    let mut state = keel::telemetry::load_fresh_state(&rig.cfg, 30).unwrap();
    let window = rig.cfg.nodes[2].pause_window_file.clone().unwrap();
    let check = |s: &KeelState| {
        keel::queue::preflight_check(
            &rig.cfg,
            &["node-b".into()],
            0.0,
            GpuMode::Exclusive,
            Some(s),
        )
    };
    state.pause_windows.insert("other".into(), "open".into());
    state
        .pause_window_until
        .insert("other".into(), state.timestamp_epoch + 600);
    assert!(check(&state).is_err());
    state.pause_windows.insert(window.clone(), "none".into());
    assert!(check(&state).is_err());
    state.pause_windows.insert(window.clone(), "open".into());
    assert!(check(&state).is_err());
    state
        .pause_window_until
        .insert(window, state.timestamp_epoch + 600);
    assert!(check(&state).is_ok());
    state.timestamp_epoch += 20;
    fs::write(
        rig.cfg.state_json_path(),
        serde_json::to_vec(&state).unwrap(),
    )
    .unwrap();
    assert!(keel::telemetry::load_fresh_state(&rig.cfg, 30).is_none());
}

#[test]
fn picks_the_free_node_when_the_roomiest_is_leased_and_another_serves_a_resident_model() {
    let rig = rig();
    // node-a has the most free RAM but is leased; node-b's resident model window is closed.
    rig.telemetry(&[
        ("node-a", 100.0, false),
        ("node-b", 90.0, false),
        ("node-c", 10.0, false),
    ]);
    let _a = rig.hold("node-a");
    let out = rig.out("placed");
    assert_eq!(run_lease(&rig.cfg, &rig.run_opts(&out, "", 10)).unwrap(), 0);
    assert_eq!(fs::read_to_string(&out).unwrap(), "node-c host-c");
    assert!(
        list_queue(&rig.cfg).unwrap().is_empty(),
        "the lease and every candidate ticket must be gone after the run"
    );
}

#[test]
fn closed_resident_window_and_unattributed_gpu_use_fail_closed() {
    let rig = rig();
    rig.telemetry(&[
        ("node-a", 100.0, false),
        ("node-b", 90.0, false),
        ("node-c", 80.0, true),
    ]);
    let _a = rig.hold("node-a");
    let out = rig.out("never");
    assert_eq!(
        run_lease(&rig.cfg, &rig.run_opts(&out, "", 2)).unwrap(),
        EXIT_TIMEOUT
    );
    assert!(!out.exists(), "the job must not start on a fenced node");
    assert!(list_queue(&rig.cfg).unwrap().is_empty());
}

#[test]
fn remote_nodes_short_of_ram_or_without_fresh_telemetry_are_skipped() {
    let rig = rig();
    // node-a has no telemetry, node-b's window is closed, node-c has 5 GB free.
    rig.telemetry(&[("node-b", 90.0, false), ("node-c", 5.0, false)]);
    let out = rig.out("placed");
    let mut opts = rig.run_opts(&out, "", 2);
    opts.ram_gb = 10.0;
    assert_eq!(run_lease(&rig.cfg, &opts).unwrap(), EXIT_TIMEOUT);
    assert!(!out.exists());

    rig.telemetry(&[("node-b", 90.0, false), ("node-c", 50.0, false)]);
    opts.timeout_secs = 10;
    assert_eq!(run_lease(&rig.cfg, &opts).unwrap(), 0);
    assert_eq!(fs::read_to_string(&out).unwrap(), "node-c host-c");
}

#[test]
fn two_concurrent_auto_leases_land_on_two_distinct_free_nodes() {
    let rig = rig();
    rig.telemetry(&[
        ("node-a", 100.0, false),
        ("node-b", 90.0, false),
        ("node-c", 50.0, false),
    ]);
    let started = Instant::now();
    let (one, two) = (rig.out("one"), rig.out("two"));
    std::thread::scope(|s| {
        let jobs: Vec<_> = [&one, &two]
            .into_iter()
            .map(|out| {
                let opts = rig.run_opts(out, "sleep 1.5", 10);
                let cfg = &rig.cfg;
                s.spawn(move || run_lease(cfg, &opts).unwrap())
            })
            .collect();
        for job in jobs {
            assert_eq!(job.join().unwrap(), 0);
        }
    });
    let mut placed = vec![
        fs::read_to_string(&one).unwrap(),
        fs::read_to_string(&two).unwrap(),
    ];
    placed.sort();
    assert_eq!(placed, vec!["node-a host-a", "node-c host-c"]);
    assert!(
        started.elapsed() < Duration::from_millis(2800),
        "both leases must run side by side, not one after the other ({:?})",
        started.elapsed()
    );
}

#[test]
fn queued_auto_lease_shows_its_candidates_and_runs_on_whichever_frees_first() {
    let rig = rig();
    rig.telemetry(&[
        ("node-a", 100.0, false),
        ("node-b", 90.0, false),
        ("node-c", 50.0, false),
    ]);
    let a = rig.hold("node-a");
    let c = rig.hold("node-c");
    let out = rig.out("placed");
    std::thread::scope(|s| {
        let opts = rig.run_opts(&out, "sleep 1", 20);
        let cfg = &rig.cfg;
        let job = s.spawn(move || run_lease(cfg, &opts).unwrap());

        let queued = wait_for("auto lease queued on every candidate", || {
            rig.entry(|e| e.auto_place && e.targets.len() == 3)
        });
        assert_eq!(queued.state, LeaseState::Queued);
        assert_eq!(queued.targets_label(), "auto:node-a,node-b,node-c");
        let why = explain_lease(&rig.cfg, &queued.id).unwrap();
        assert!(why.contains("targets=[auto:node-a,node-b,node-c]"), "{why}");
        assert!(why.contains("Blocked: node-a GPU lock is held"), "{why}");
        assert!(why.contains("Blocked: node-c GPU lock is held"), "{why}");
        let b_line = why.lines().find(|l| l.starts_with("  - node-b:")).unwrap();
        assert!(b_line.contains("pause window"), "{why}");

        drop(c);
        let placed = wait_for("job to start on the freed node", || {
            fs::read_to_string(&out).ok().filter(|s| !s.is_empty())
        });
        assert_eq!(placed, "node-c host-c");
        let active = rig.entry(|e| e.id == queued.id).unwrap();
        assert_eq!(active.state, LeaseState::Active);
        assert_eq!(active.targets, vec!["node-c"]);
        assert_eq!(active.targets_label(), "node-c");
        let json = serde_json::to_value(&active).unwrap();
        assert_eq!(json["auto_place"], true);
        assert_eq!(json["targets"], serde_json::json!(["node-c"]));

        assert_eq!(job.join().unwrap(), 0);
    });
    drop(a);
    assert!(list_queue(&rig.cfg).unwrap().is_empty());
}

#[test]
fn restarted_durable_auto_job_still_waits_on_every_candidate_and_takes_the_first_free() {
    let rig = rig();
    let held: Vec<File> = ["node-a", "node-b", "node-c"]
        .iter()
        .map(|t| rig.hold(t))
        .collect();
    let out = rig.out("placed");
    let id = enqueue_lease(
        &rig.cfg,
        &EnqueueOptions {
            targets: rig.candidates(),
            auto_place: true,
            ram_gb: 0.0,
            cpu: Default::default(),
            gpu_mode: GpuMode::Exclusive,
            priority: Priority::P2,
            max_secs: 60,
            timeout_secs: 0,
            owner: "tester".into(),
            job_key: None,
            notify: None,
            remote: false,
            interruptible: false,
            no_preflight: true,
            config_path: Some(rig.cfg_path.clone()),
            keel_bin: Some(PathBuf::from(env!("CARGO_BIN_EXE_keel"))),
            cmd: report_selection(&out, ""),
        },
    )
    .unwrap();
    let store = JobStore::at(&rig.cfg);
    let wait_queued = || {
        wait_for("waiter queued on every candidate", || {
            let pid = store.load(&id)?.record.waiter_pid;
            let entry = rig.entry(|e| e.id == id && e.source == "flock")?;
            (pid > 1 && entry.targets.len() == 3).then_some(pid as i32)
        })
    };
    let first_pid = wait_queued();
    assert!(store.load(&id).unwrap().record.auto_place);

    unsafe { libc::kill(first_pid, libc::SIGKILL) };
    wait_for("killed waiter to exit", || {
        (unsafe { libc::kill(first_pid, 0) } != 0).then_some(())
    });
    let tick = daemon_tick(&rig.cfg, chrono::Utc::now().timestamp()).unwrap();
    assert_eq!(tick.requeued_jobs, vec![id.clone()]);
    assert_ne!(wait_queued(), first_pid);

    // Free the middle candidate only: the restarted waiter must still take any free one.
    let mut held = held;
    drop(held.remove(1));
    let done = wait_for("job to finish", || {
        let rec = store.load(&id)?.record;
        (rec.state == JobState::Completed).then_some(rec)
    });
    assert_eq!(done.exit_code, Some(0));
    assert_eq!(done.targets, vec!["node-b"]);
    assert_eq!(fs::read_to_string(&out).unwrap(), "node-b host-b");
}
