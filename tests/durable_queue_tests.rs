//! Durable `keel enqueue`: a queued job survives the loss of its waiter, and every way a job can
//! leave the queue is logged, recorded, and notified. Notices go to a local script, never to a
//! real recipient.

use keel::config::{KeelConfig, Priority};
use keel::jobs::{JobRecord, JobState, JobStore, RECORD_VERSION, SPAWN_GRACE_SECS};
use keel::queue::{
    daemon_tick, enqueue_lease, ensure_target_layout, explain_lease, list_job_history, list_queue,
    release_lease, EnqueueOptions, GpuMode, LeaseState,
};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::os::unix::io::AsRawFd;
use std::path::PathBuf;
use std::time::{Duration, Instant};

const WAIT: Duration = Duration::from_secs(20);

struct Rig {
    _tmp: tempfile::TempDir,
    cfg: KeelConfig,
    cfg_path: PathBuf,
    notice: PathBuf,
    refuse_flag: PathBuf,
    held: Option<File>,
}

impl Rig {
    /// A one-GPU cluster whose notifier is a local script. `hold_gpu` keeps the GPU lock busy
    /// so enqueued jobs stay queued until `free_gpu`.
    fn new(hold_gpu: bool) -> Rig {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let notice = root.join("notice.log");
        let refuse_flag = root.join("refuse-notices");
        let script = root.join("notice.sh");
        fs::write(
            &script,
            format!(
                "#!/bin/sh\nif [ -e '{}' ]; then echo 'refused: sender is the recipient' >&2; exit 3; fi\nprintf '%s|%s|%s|%s|%s\\n' \"$1\" \"$2\" \"$3\" \"${{AGENT_SESSION_ID:-unset}}\" \"${{AGENT_SESSION_TOKEN:-unset}}\" >> '{}'\n",
                refuse_flag.display(),
                notice.display()
            ),
        )
        .unwrap();
        let cfg_path = root.join("keel.toml");
        fs::write(
            &cfg_path,
            format!(
                r#"state_dir = "{0}/state"
lock_dir = "{0}/locks"
notify_targets = ["worker:a"]
notify_clear_env = ["AGENT_SESSION_ID", "AGENT_SESSION_TOKEN"]
notify_command = ["/bin/sh", "{1}", "{{target}}", "{{subject}}", "{{body}}"]
[[nodes]]
name = "gpu-1"
lock_target = "gpu-1"
kind = "linux-nvidia"
ssh_host = "gpu-1"
"#,
                root.display(),
                script.display()
            ),
        )
        .unwrap();
        let cfg = KeelConfig::load_or_default(Some(&cfg_path)).unwrap();
        let layout = ensure_target_layout(cfg.effective_lock_dir(), None, "gpu-1").unwrap();
        let held = hold_gpu.then(|| {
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
        });
        // A submitting agent's session must never leak into the notifier's environment.
        std::env::set_var("AGENT_SESSION_ID", "self-session");
        std::env::set_var("AGENT_SESSION_TOKEN", "self-token");
        // These tests assert real (scripted) delivery; a developer's dry-run switch would mute it.
        std::env::remove_var(keel::notify::DRY_RUN_ENV);
        Rig {
            _tmp: tmp,
            cfg,
            cfg_path,
            notice,
            refuse_flag,
            held,
        }
    }

    fn free_gpu(&mut self) {
        self.held = None;
    }

    fn enqueue(&self, cmd: &[&str], notify: bool, timeout_secs: u64) -> String {
        enqueue_lease(
            &self.cfg,
            &EnqueueOptions {
                targets: vec!["gpu-1".into()],
                auto_place: false,
                ram_gb: 0.0,
                cpu: Default::default(),
                gpu_mode: GpuMode::Exclusive,
                priority: Priority::P2,
                max_secs: 120,
                timeout_secs,
                owner: "worker".into(),
                job_key: None,
                notify: notify.then(|| "worker:a".to_string()),
                remote: false,
                interruptible: false,
                no_preflight: true,
                config_path: Some(self.cfg_path.clone()),
                keel_bin: Some(PathBuf::from(env!("CARGO_BIN_EXE_keel"))),
                cmd: cmd.iter().map(|s| s.to_string()).collect(),
            },
        )
        .unwrap()
    }

    fn record(&self, id: &str) -> JobRecord {
        JobStore::at(&self.cfg)
            .load(id)
            .unwrap_or_else(|| panic!("no durable record for {id}"))
            .record
    }

    /// Wait until the job's waiter has claimed its record and holds a live queue ticket.
    fn wait_queued(&self, id: &str) -> i32 {
        wait_for("waiter queued with a live ticket", || {
            let pid = self.record(id).waiter_pid;
            let ticketed = list_queue(&self.cfg)
                .unwrap()
                .iter()
                .any(|e| e.id == id && e.source == "flock");
            (pid > 1 && ticketed).then_some(pid as i32)
        })
    }

    fn wait_state(&self, id: &str, want: JobState) -> JobRecord {
        wait_for(&format!("job {id} to become {}", want.as_str()), || {
            let rec = self.record(id);
            (rec.state == want).then_some(rec)
        })
    }

    fn notices(&self) -> String {
        fs::read_to_string(&self.notice).unwrap_or_default()
    }

    fn wait_notice(&self, needle: &str) -> String {
        wait_for(&format!("notice containing '{needle}'"), || {
            let sent = self.notices();
            sent.contains(needle).then_some(sent)
        })
    }

    fn job_log(&self, id: &str) -> String {
        fs::read_to_string(self.cfg.state_dir.join("jobs").join(format!("{id}.log")))
            .unwrap_or_default()
    }

    fn queue_state(&self, id: &str) -> Option<LeaseState> {
        list_queue(&self.cfg)
            .unwrap()
            .into_iter()
            .find(|e| e.id == id)
            .map(|e| e.state)
    }

    fn tick(&self) -> keel::queue::DaemonTickReport {
        daemon_tick(&self.cfg, chrono::Utc::now().timestamp()).unwrap()
    }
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

fn process_gone(pid: i32) -> bool {
    let probe = unsafe { libc::kill(pid, 0) };
    probe != 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH)
}

/// Detached waiters are not children of the test process, so wait for the kernel to drop them.
fn kill_and_wait(pid: i32, signal: i32) {
    assert_eq!(unsafe { libc::kill(pid, signal) }, 0);
    wait_for("signalled waiter to exit", || {
        process_gone(pid).then_some(())
    });
}

#[test]
fn killed_queued_waiter_is_restarted_keeps_its_place_and_still_runs() {
    let mut rig = Rig::new(true);
    let first = rig.enqueue(&["/usr/bin/true"], true, 0);
    let first_pid = rig.wait_queued(&first);
    let second = rig.enqueue(&["/usr/bin/true"], false, 0);
    rig.wait_queued(&second);

    kill_and_wait(first_pid, libc::SIGKILL);
    assert_eq!(
        rig.queue_state(&first),
        Some(LeaseState::Orphaned),
        "a queued job whose waiter died must stay visible in the queue"
    );
    assert!(explain_lease(&rig.cfg, &first)
        .unwrap()
        .contains("keel daemon restarts it"));

    let tick = rig.tick();
    assert_eq!(tick.requeued_jobs, vec![first.clone()]);
    assert!(tick.closed_jobs.is_empty());
    let new_pid = rig.wait_queued(&first);
    assert_ne!(new_pid, first_pid);
    let order: Vec<String> = list_queue(&rig.cfg)
        .unwrap()
        .into_iter()
        .map(|e| e.id)
        .collect();
    assert_eq!(
        order,
        vec![first.clone(), second.clone()],
        "the restarted job must keep its place ahead of later arrivals"
    );
    rig.wait_notice(&format!(
        "worker:a|Keel lease requeued: {first} (attempt 2)|"
    ));
    assert!(rig.job_log(&first).contains("restarting it (attempt 2 of"));
    // A second pass must not start a duplicate waiter for a job that already has one.
    assert!(rig.tick().requeued_jobs.is_empty());

    rig.free_gpu();
    let done = rig.wait_state(&first, JobState::Completed);
    assert_eq!((done.exit_code, done.attempt), (Some(0), 2));
    rig.wait_state(&second, JobState::Completed);
    let sent = rig.wait_notice(&format!("Keel lease finished: {first} (exit 0)"));
    assert!(sent.contains(&format!("Keel lease started: {first}")));
    for line in sent.lines() {
        assert!(
            line.ends_with("|unset|unset"),
            "notifier inherited the submitter's session: {line}"
        );
    }
    assert!(rig.queue_state(&first).is_none());
    assert!(list_job_history(&rig.cfg, 10)
        .iter()
        .any(|job| job.id == first && job.state == JobState::Completed));
}

#[test]
fn interrupted_waiter_stays_queued_and_release_of_the_orphan_cancels_with_notice() {
    let rig = Rig::new(true);
    let id = rig.enqueue(&["/usr/bin/true"], true, 0);
    let pid = rig.wait_queued(&id);

    // A plain SIGTERM (host shutdown, stray kill) is not a cancellation.
    kill_and_wait(pid, libc::SIGTERM);
    assert_eq!(rig.record(&id).state, JobState::Queued);
    assert!(rig.job_log(&id).contains("the job stays queued"));
    assert_eq!(rig.queue_state(&id), Some(LeaseState::Orphaned));
    assert!(!rig.notices().contains("cancelled"));

    let msg = release_lease(&rig.cfg, &id).unwrap();
    assert!(msg.contains("Cancelled lease"), "{msg}");
    let rec = rig.record(&id);
    assert_eq!(rec.state, JobState::Cancelled);
    rig.wait_notice(&format!("worker:a|Keel lease cancelled: {id}|"));
    assert!(rig.job_log(&id).contains("job cancelled"));
    assert!(rig.queue_state(&id).is_none());
    assert!(explain_lease(&rig.cfg, &id)
        .unwrap()
        .contains("[cancelled]"));

    let tick = rig.tick();
    assert!(tick.requeued_jobs.is_empty() && tick.closed_jobs.is_empty());
    assert_eq!(
        rig.record(&id).attempt,
        1,
        "a cancelled job is never restarted"
    );
}

#[test]
fn release_of_a_live_queued_job_is_honoured_by_its_waiter() {
    let rig = Rig::new(true);
    let id = rig.enqueue(&["/usr/bin/true"], true, 0);
    let pid = rig.wait_queued(&id);

    let msg = release_lease(&rig.cfg, &id).unwrap();
    assert!(msg.contains("Release requested"), "{msg}");
    let rec = rig.wait_state(&id, JobState::Cancelled);
    assert_eq!(rec.detail.as_deref(), Some("released before start"));
    assert_eq!(rec.started_at, None);
    rig.wait_notice(&format!("worker:a|Keel lease cancelled: {id}|"));
    wait_for("released waiter to exit", || {
        process_gone(pid).then_some(())
    });
    assert!(rig.job_log(&id).contains("cancelled before start"));
    assert!(rig.queue_state(&id).is_none());
}

#[test]
fn queue_timeout_expires_the_job_with_a_notice_instead_of_dropping_it() {
    let rig = Rig::new(true);
    let id = rig.enqueue(&["/usr/bin/true"], true, 1);
    let rec = rig.wait_state(&id, JobState::Expired);
    assert_eq!(rec.started_at, None);
    rig.wait_notice(&format!("worker:a|Keel lease expired: {id}|"));
    assert!(rig
        .job_log(&id)
        .contains("expired in the queue before start"));
    assert!(explain_lease(&rig.cfg, &id).unwrap().contains("[expired]"));
    assert!(rig.tick().requeued_jobs.is_empty());
}

#[test]
fn started_job_whose_waiter_dies_is_reported_failed_and_never_run_twice() {
    let rig = Rig::new(false);
    let marker = rig.cfg.state_dir.join("ran.marker");
    let script = format!("echo ran >> '{}'; exec sleep 60", marker.display());
    let id = rig.enqueue(&["/bin/sh", "-c", &script], true, 0);
    let rec = wait_for("job running with a recorded child", || {
        let rec = rig.record(&id);
        (rec.state == JobState::Running && rec.child_pid.is_some() && marker.exists())
            .then_some(rec)
    });
    let child = rec.child_pid.unwrap() as i32;

    kill_and_wait(rec.waiter_pid as i32, libc::SIGKILL);
    let tick = rig.tick();
    unsafe { libc::kill(-child, libc::SIGKILL) };
    assert_eq!(tick.closed_jobs, vec![id.clone()]);
    assert!(tick.requeued_jobs.is_empty());
    let rec = rig.record(&id);
    assert_eq!(rec.state, JobState::Failed);
    assert!(rec.detail.unwrap().contains("not re-run"));
    rig.wait_notice(&format!("worker:a|Keel lease failed: {id}|"));

    assert!(rig.tick().requeued_jobs.is_empty());
    assert_eq!(fs::read_to_string(&marker).unwrap().lines().count(), 1);
}

#[test]
fn refused_notices_are_saved_and_redelivered_once_the_recipient_accepts() {
    let rig = Rig::new(false);
    fs::write(&rig.refuse_flag, "").unwrap();
    let id = rig.enqueue(&["/usr/bin/true"], true, 0);
    rig.wait_state(&id, JobState::Completed);
    let outbox = rig.cfg.state_dir.join("notify-outbox");
    // The waiter logs the outcome last, after saving the notice and writing the audit line.
    wait_for("both refused notices saved and logged", || {
        (rig.job_log(&id).matches("saved for retry").count() == 2).then_some(())
    });
    assert_eq!(fs::read_dir(&outbox).unwrap().flatten().count(), 2);
    assert!(
        rig.notices().is_empty(),
        "nothing may be delivered while refused"
    );
    let log = rig.job_log(&id);
    assert!(log.contains("NOT delivered, saved for retry by keel daemon"));
    assert!(log.contains("refused: sender is the recipient"));
    let audit = fs::read_to_string(rig.cfg.state_dir.join("notify.log")).unwrap();
    assert_eq!(audit.matches("\"outcome\":\"deferred\"").count(), 2);

    // Still refused: the daemon keeps both notices rather than dropping them.
    let later = chrono::Utc::now().timestamp() + 3600;
    let tick = daemon_tick(&rig.cfg, later).unwrap();
    assert!(tick.redelivered_notices.is_empty() && tick.abandoned_notices.is_empty());
    assert_eq!(fs::read_dir(&outbox).unwrap().flatten().count(), 2);

    fs::remove_file(&rig.refuse_flag).unwrap();
    let tick = daemon_tick(&rig.cfg, later + 3600).unwrap();
    assert_eq!(tick.redelivered_notices, vec![id.clone(), id.clone()]);
    let sent = rig.notices();
    let started = sent.find(&format!("Keel lease started: {id}")).unwrap();
    let finished = sent.find(&format!("Keel lease finished: {id}")).unwrap();
    assert!(started < finished, "delayed notices must arrive in order");
    assert_eq!(sent.matches("Delayed notice").count(), 2);
    assert_eq!(fs::read_dir(&outbox).unwrap().flatten().count(), 0);
    let audit = fs::read_to_string(rig.cfg.state_dir.join("notify.log")).unwrap();
    assert_eq!(audit.matches("\"outcome\":\"redelivered\"").count(), 2);
}

#[test]
fn undeliverable_notice_is_abandoned_loudly_after_a_day() {
    let rig = Rig::new(false);
    fs::write(&rig.refuse_flag, "").unwrap();
    let id = rig.enqueue(&["/usr/bin/true"], true, 0);
    rig.wait_state(&id, JobState::Completed);
    let outbox = rig.cfg.state_dir.join("notify-outbox");
    wait_for("both refused notices saved and logged", || {
        (rig.job_log(&id).matches("saved for retry").count() == 2).then_some(())
    });
    let next_day = chrono::Utc::now().timestamp() + 25 * 3600;
    let tick = daemon_tick(&rig.cfg, next_day).unwrap();
    assert_eq!(tick.abandoned_notices, vec![id.clone(), id.clone()]);
    let audit = fs::read_to_string(rig.cfg.state_dir.join("notify.log")).unwrap();
    assert_eq!(audit.matches("\"outcome\":\"abandoned\"").count(), 2);
    let kept: Vec<String> = fs::read_dir(&outbox)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    assert!(kept.len() == 2 && kept.iter().all(|name| name.ends_with(".dead")));
}

/// A record whose waiter binary can never claim it, as left behind by a broken install.
fn unclaimable_record(rig: &Rig, id: &str, keel_bin: &str, submitted_at: i64) -> JobRecord {
    JobRecord {
        version: RECORD_VERSION,
        lease_id: id.into(),
        state: JobState::Queued,
        targets: vec!["gpu-1".into()],
        auto_place: false,
        job_key_hash: None,
        owner: "worker".into(),
        notify_target: Some("worker:a".into()),
        gpu_mode: GpuMode::Exclusive,
        ram_gb: 0.0,
        cpu: Default::default(),
        priority: Priority::P2,
        max_secs: 60,
        timeout_secs: 0,
        remote: false,
        interruptible: false,
        no_preflight: true,
        cmd: vec!["/usr/bin/true".into()],
        cwd: None,
        env: BTreeMap::new(),
        config_path: Some(rig.cfg_path.clone()),
        keel_bin: PathBuf::from(keel_bin),
        uid: unsafe { libc::getuid() },
        submitted_at,
        expires_at: None,
        attempt: 1,
        waiter_pid: 0,
        waiter_birth: String::new(),
        spawned_at: submitted_at,
        ticket_seq: None,
        ticket_created_at: None,
        child_pid: None,
        started_at: None,
        finished_at: None,
        exit_code: None,
        detail: None,
        updated_at: submitted_at,
    }
}

#[test]
fn reused_waiter_pid_from_another_account_does_not_block_recovery() {
    let out = std::process::Command::new("/bin/ps")
        .args(["-axo", "pid="])
        .output()
        .unwrap();
    let Some(pid) = String::from_utf8_lossy(&out.stdout)
        .split_whitespace()
        .filter_map(|s| s.parse::<u32>().ok())
        .find(|&pid| {
            pid > 1
                && unsafe { libc::kill(pid as i32, 0) } != 0
                && std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
                && !keel::telemetry::proc_birth(pid).is_empty()
        })
    else {
        return; // Root or a host that hides other accounts' processes.
    };
    let rig = Rig::new(true);
    let id = "keel-00000000000000f1";
    let now = chrono::Utc::now().timestamp();
    let mut job = unclaimable_record(&rig, id, "/usr/bin/false", now);
    job.waiter_pid = pid;
    job.waiter_birth = "previous boot".into();
    JobStore::open(&rig.cfg).unwrap().create(&job).unwrap();
    let waiters = rig.cfg.lock_dir.join("waiters");
    fs::create_dir_all(&waiters).unwrap();
    let record = serde_json::json!({"lease_id":id, "targets":job.targets, "owner":job.owner,
        "gpu_mode":job.gpu_mode, "ram_gb":0.0, "pid":pid, "birth":job.waiter_birth});
    fs::write(waiters.join(format!("{id}.json")), record.to_string()).unwrap();
    let tick = daemon_tick(&rig.cfg, now).unwrap();
    assert_eq!(tick.requeued_jobs, [id]);
    assert_eq!(tick.dead_waiters, [id]);
}

#[test]
fn waiter_that_keeps_dying_is_closed_as_failed_instead_of_looping_forever() {
    let rig = Rig::new(true);
    let id = "keel-00000000000000c1";
    let t0 = chrono::Utc::now().timestamp();
    let store = JobStore::open(&rig.cfg).unwrap();
    store
        .create(&unclaimable_record(&rig, id, "/usr/bin/false", t0))
        .unwrap();

    // Inside the spawn grace nothing is touched.
    assert!(daemon_tick(&rig.cfg, t0 + 1)
        .unwrap()
        .requeued_jobs
        .is_empty());
    let step = SPAWN_GRACE_SECS + 1;
    for attempt in 2..=5u32 {
        let tick = daemon_tick(&rig.cfg, t0 + step * i64::from(attempt - 1)).unwrap();
        assert_eq!(tick.requeued_jobs, vec![id.to_string()]);
        assert_eq!(rig.record(id).attempt, attempt);
    }
    let tick = daemon_tick(&rig.cfg, t0 + step * 5).unwrap();
    assert_eq!(tick.closed_jobs, vec![id.to_string()]);
    let rec = rig.record(id);
    assert_eq!(rec.state, JobState::Failed);
    assert!(rec.detail.unwrap().contains("died 5 times"));
    let sent = rig.notices();
    assert_eq!(sent.matches("Keel lease requeued").count(), 4);
    assert_eq!(sent.matches(&format!("Keel lease failed: {id}")).count(), 1);
}

#[test]
fn missing_keel_binary_fails_the_job_with_a_notice_and_old_records_are_pruned() {
    let rig = Rig::new(true);
    let id = "keel-00000000000000c2";
    let t0 = chrono::Utc::now().timestamp();
    let store = JobStore::open(&rig.cfg).unwrap();
    store
        .create(&unclaimable_record(&rig, id, "/nonexistent/keel", t0))
        .unwrap();

    let tick = daemon_tick(&rig.cfg, t0 + SPAWN_GRACE_SECS + 1).unwrap();
    assert_eq!(tick.closed_jobs, vec![id.to_string()]);
    let rec = rig.record(id);
    assert_eq!(rec.state, JobState::Failed);
    assert!(rec.detail.unwrap().contains("could not restart waiter"));
    assert!(rig.notices().contains(&format!("Keel lease failed: {id}")));
    assert!(rig.job_log(id).contains("job failed"));

    // Finished records stay explainable for a week, then are pruned.
    let week = 7 * 86_400;
    daemon_tick(&rig.cfg, chrono::Utc::now().timestamp() + week - 60).unwrap();
    assert!(explain_lease(&rig.cfg, id).unwrap().contains("[failed]"));
    daemon_tick(&rig.cfg, chrono::Utc::now().timestamp() + week + 60).unwrap();
    assert!(explain_lease(&rig.cfg, id).is_err());
}

#[test]
fn late_or_unreadable_durable_claim_never_falls_through_to_plain_run() {
    let rig = Rig::new(false);
    let id = "keel-00000000000000d1";
    let now = chrono::Utc::now().timestamp();
    let mut rec = unclaimable_record(&rig, id, env!("CARGO_BIN_EXE_keel"), now - 60);
    rec.timeout_secs = 60;
    rec.expires_at = Some(now);
    let store = JobStore::open(&rig.cfg).unwrap();
    store.create(&rec).unwrap();
    let marker = rig.cfg.state_dir.join("late");
    let run = || {
        std::process::Command::new(env!("CARGO_BIN_EXE_keel"))
            .arg("--config")
            .arg(&rig.cfg_path)
            .args([
                "run",
                "--node",
                "gpu-1",
                "--no-preflight",
                "--lease-id",
                id,
                "--",
                "/usr/bin/touch",
            ])
            .arg(&marker)
            .output()
            .unwrap()
    };
    assert_eq!(run().status.code(), Some(124));
    assert_eq!(rig.record(id).state, JobState::Expired);
    fs::write(
        rig.cfg.lock_dir.join("jobs").join(format!("{id}.json")),
        "{",
    )
    .unwrap();
    let bad = run();
    assert!(!bad.status.success());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("unreadable durable job"));
    assert!(!marker.exists());
}

#[test]
fn second_waiter_cannot_claim_a_job_that_is_already_running_or_finished() {
    let rig = Rig::new(false);
    let id = rig.enqueue(&["/usr/bin/true"], false, 0);
    rig.wait_state(&id, JobState::Completed);
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_keel"))
        .arg("--config")
        .arg(&rig.cfg_path)
        .args([
            "run",
            "--node",
            "gpu-1",
            "--no-preflight",
            "--lease-id",
            &id,
        ])
        .args(["--", "/usr/bin/touch"])
        .arg(rig.cfg.state_dir.join("ran-twice"))
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("never run twice"));
    assert!(!rig.cfg.state_dir.join("ran-twice").exists());
}

#[test]
fn release_of_a_running_job_stops_it_and_reports_cancelled_not_finished() {
    let rig = Rig::new(false);
    let id = rig.enqueue(&["/bin/sleep", "60"], true, 0);
    let rec = wait_for("job running with a recorded child", || {
        let rec = rig.record(&id);
        (rec.state == JobState::Running && rec.child_pid.is_some()).then_some(rec)
    });
    let child = rec.child_pid.unwrap() as i32;
    wait_for("running job listed as active", || {
        (rig.queue_state(&id) == Some(LeaseState::Active)).then_some(())
    });

    let msg = release_lease(&rig.cfg, &id).unwrap();
    assert!(msg.contains("Release requested"), "{msg}");
    let done = rig.wait_state(&id, JobState::Cancelled);
    assert!(done.detail.unwrap().starts_with("released while running"));
    wait_for("released command to stop", || {
        process_gone(child).then_some(())
    });
    rig.wait_notice(&format!("worker:a|Keel lease cancelled: {id}|"));
    assert!(!rig.notices().contains("Keel lease finished"));
    assert!(rig
        .job_log(&id)
        .contains("release requested, stopping child gracefully"));
    assert!(rig.queue_state(&id).is_none());
}
