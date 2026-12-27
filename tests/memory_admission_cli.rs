use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::time::{Duration, Instant};

struct Rig {
    temp: tempfile::TempDir,
    cfg: PathBuf,
}

impl Rig {
    fn new() -> Self {
        let temp = tempfile::tempdir().unwrap();
        let cfg = temp.path().join("keel.toml");
        fs::write(
            &cfg,
            format!(
                r#"state_dir = "{0}/state"
lock_dir = "{0}/locks"
[[nodes]]
name = "node-a"
ssh_host = "fixture-host"
resident_baseline_gb = 58.0
[[nodes]]
name = "node-b"
ssh_host = "fixture-host"
resident_baseline_gb = 58.0
"#,
                temp.path().display()
            ),
        )
        .unwrap();
        fs::create_dir(temp.path().join("state")).unwrap();
        Self { temp, cfg }
    }

    fn write_sample(&self, age: i64) {
        let sample = serde_json::json!({"samples":[{"at":chrono::Utc::now().timestamp()-age,
            "total_gb":275.0,"available_gb":217.0,"pressure":"normal"}], "reported":false});
        let path = self.temp.path().join("state/memory-node-a.json");
        fs::write(path.with_extension("tmp"), sample.to_string()).unwrap();
        fs::rename(path.with_extension("tmp"), path).unwrap();
    }

    fn keel(&self, args: &[&str]) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_keel"));
        command
            .current_dir(self.temp.path())
            .arg("--config")
            .arg(&self.cfg)
            .args(args);
        command
    }

    fn hold(&self, node: &str, name: &str, ram: &str, key: Option<&str>) -> Child {
        let mut run = self.keel(&[
            "run",
            "--node",
            node,
            "--gpu",
            "none",
            "--no-preflight",
            "--ram",
            ram,
            "--timeout",
            "8s",
        ]);
        if let Some(k) = key {
            run.args(["--job-key", k]);
        }
        run.args(["--", "/bin/sh", "-c", "touch \"$1.started\"; for i in $(seq 1 150); do [ ! -f \"$1.go\" ] || exit 0; sleep 0.05; done; exit 99", "sh", name])
            .stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap()
    }

    fn batch(&self, node: &str, id: &str) -> Child {
        self.keel(&[
            "run", "--node", node, "--lease-id", id, "--prio", "p2", "--interruptible",
            "--ram", "8", "--no-preflight", "--timeout", "5s", "--", "/bin/sh", "-c",
            "touch \"$1.started\"; for i in $(seq 1 150); do [ ! -f \"$1.go\" ] || exit 0; sleep 0.05; done; exit 99",
            "sh", node,
        ]).spawn().unwrap()
    }

    fn measured(&self, available: f64, used: serde_json::Value) {
        // Only samples newer than the reservation can credit its resident memory.
        let started = chrono::Utc::now().timestamp();
        wait_for(|| chrono::Utc::now().timestamp() > started);
        let sample = serde_json::json!({"samples":[{"at":chrono::Utc::now().timestamp(),
            "total_gb":275.0,"available_gb":available,"pressure":"normal"}],
            "reported":false,"scoped_anon_gb":used});
        let path = self.temp.path().join("state/memory-node-a.json");
        fs::write(path.with_extension("tmp"), sample.to_string()).unwrap();
        fs::rename(path.with_extension("tmp"), path).unwrap();
    }

    fn started(&self, name: &str) -> bool {
        self.temp.path().join(format!("{name}.started")).exists()
    }

    fn allow_exit(&self, name: &str) {
        fs::write(self.temp.path().join(format!("{name}.go")), "").unwrap();
    }
}

fn wait_for(mut condition: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !condition() {
        assert!(Instant::now() < deadline, "condition never became true");
        std::thread::sleep(Duration::from_millis(25));
    }
}

fn assert_duplicate(result: Output) {
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("duplicate job key"));
}

fn exists(dir: &Path, file: &str) -> bool {
    dir.join(file).exists()
}

#[test]
fn tilde_config_and_locks_share_one_exclusive_slot_across_directories() {
    use std::os::unix::io::AsRawFd;
    let home = tempfile::tempdir().unwrap();
    let dir = home.path().join("work");
    fs::create_dir(&dir).unwrap();
    fs::write(
        home.path().join("keel.toml"),
        "state_dir='~/state'\nlock_dir='~/locks'",
    )
    .unwrap();
    let layout =
        keel::queue::ensure_target_layout(&home.path().join("locks"), None, "local").unwrap();
    let lock = fs::File::open(layout.active_lock).unwrap();
    assert_eq!(unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX) }, 0);
    let out = Command::new(env!("CARGO_BIN_EXE_keel"))
        .current_dir(&dir)
        .env("HOME", home.path())
        .env("KEEL_CONFIG", "~/keel.toml")
        .args([
            "run",
            "--node",
            "local",
            "--no-preflight",
            "--timeout",
            "1s",
            "--",
            "/usr/bin/true",
        ])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(124), "{out:?}");
    assert!(String::from_utf8_lossy(&out.stderr).contains("GPU lock is busy"));
    assert!(!dir.join("~").exists());
}

const FIRST: &str = "keel-0000000000000001";
const SECOND: &str = "keel-0000000000000002";

#[test]
fn gang_can_reclaim_memory_from_both_holders_on_one_host() {
    let rig = Rig::new();
    rig.write_sample(0);
    let mut a = rig.batch("node-a", FIRST);
    let mut b = rig.batch("node-b", SECOND);
    wait_for(|| rig.started("node-a") && rig.started("node-b"));
    // Need 177 GB. Neither holder frees the missing 12 GB alone.
    rig.measured(165.0, serde_json::json!({(FIRST):7.0, (SECOND):7.0}));
    let mut gang = rig
        .keel(&[
            "run",
            "--gang",
            "node-a,node-b",
            "--ram",
            "100",
            "--prio",
            "p1",
            "--no-preflight",
            "--timeout",
            "3s",
            "--",
            "/usr/bin/true",
        ])
        .spawn()
        .unwrap();
    wait_for(|| {
        gang.try_wait().unwrap().is_some()
            || (a.try_wait().unwrap().is_some() && b.try_wait().unwrap().is_some())
    });
    rig.write_sample(0);
    rig.allow_exit("node-a");
    rig.allow_exit("node-b");
    let exits = [a.wait().unwrap().code(), b.wait().unwrap().code()];
    assert!(gang.wait().unwrap().success(), "holder exits: {exits:?}");
    assert_eq!(exits, [Some(143), Some(143)]);
}

#[test]
fn unused_reservation_cannot_make_a_yield_look_feasible() {
    // Need 177 GB. The 8 GB reservation covers the 4 GB gap, but usage is only 1 GB.
    assert_holder_survives("100", 173.0, None);
}

fn assert_holder_survives(request: &str, available: f64, sibling_ram: Option<&str>) {
    let rig = Rig::new();
    rig.write_sample(0);
    let sibling = sibling_ram.map(|ram| rig.hold("node-b", "other", ram, None));
    if sibling.is_some() {
        wait_for(|| rig.started("other"));
    }
    let mut holder = rig.batch("node-a", FIRST);
    wait_for(|| rig.started("node-a"));
    rig.measured(available, serde_json::json!({(FIRST):1.0}));
    let result = rig
        .keel(&[
            "run",
            "--node",
            "node-a",
            "--prio",
            "p1",
            "--ram",
            request,
            "--no-preflight",
            "--timeout",
            "1s",
            "--",
            "/usr/bin/touch",
            "urgent.started",
        ])
        .output()
        .unwrap();
    rig.allow_exit("node-a");
    if let Some(mut other) = sibling {
        rig.allow_exit("other");
        assert!(other.wait().unwrap().success());
    }
    assert!(
        holder.wait().unwrap().success(),
        "batch was interrupted: {result:?}"
    );
    assert!(!rig.started("urgent"));
    assert!(!result.status.success());
}

#[test]
fn impossible_request_never_interrupts_the_holder() {
    assert_holder_survives("500", 217.0, None);
}

#[test]
fn insufficient_free_memory_after_yield_preserves_the_holder() {
    assert_holder_survives("100", 160.0, None);
}

#[test]
fn sibling_reservation_can_prevent_a_useful_yield() {
    assert_holder_survives("100", 217.0, Some("64"));
}

#[test]
fn cancellation_fences_and_pressure_during_admission_prevent_spawn() {
    use std::os::unix::io::AsRawFd;
    for cause in ["cancel", "fence", "pressure", "deadline"] {
        let rig = Rig::new();
        rig.write_sample(0);
        let cfg = keel::config::KeelConfig::load_or_default(Some(&rig.cfg)).unwrap();
        let layout = keel::queue::ensure_target_layout(&cfg.lock_dir, None, "node-a").unwrap();
        let register = fs::File::open(&layout.register_lock).unwrap();
        assert_eq!(
            unsafe { libc::flock(register.as_raw_fd(), libc::LOCK_EX) },
            0
        );
        // CPU admission takes host-memory.lock then register.lock. Holding
        // the latter puts the waiter past the snapshot but before commit.
        let mut run = rig
            .keel(&[
                "run",
                "--node",
                "node-a",
                "--gpu",
                "none",
                "--ram",
                "1",
                "--no-preflight",
                "--timeout",
                "1s",
                "--",
                "/usr/bin/touch",
                "started",
            ])
            .spawn()
            .unwrap();
        wait_for(|| {
            keel::telemetry::probe_file_flocked(&layout.state_dir.join("host-memory.lock"))
                == Some(true)
        });
        match cause {
            "cancel" => {
                assert_eq!(unsafe { libc::kill(run.id() as i32, libc::SIGTERM) }, 0);
            }
            "fence" => {
                fs::create_dir_all(cfg.lock_dir.join("remote-scopes")).unwrap();
                fs::write(cfg.lock_dir.join("remote-scopes/bad.json"), "{}").unwrap();
            }
            "deadline" => std::thread::sleep(Duration::from_millis(1100)),
            _ => fs::write(
                layout.state_dir.join("memory-hold.json"),
                r#"{"at_ms":1,"hold":"pressure"}"#,
            )
            .unwrap(),
        }
        drop(register);
        assert_eq!(
            run.wait().unwrap().code(),
            Some(if cause == "cancel" { 130 } else { 124 })
        );
        assert!(!exists(rig.temp.path(), "started"));
        assert!(keel::queue::list_queue(&cfg).unwrap().is_empty());
    }
}

#[test]
fn duplicate_explicit_lease_id_cannot_cross_gpu_targets() {
    let rig = Rig::new();
    rig.write_sample(0);
    let mut first = rig.hold("node-a", "one", "64", None);
    wait_for(|| rig.started("one"));
    let rows: serde_json::Value =
        serde_json::from_slice(&rig.keel(&["queue", "--json"]).output().unwrap().stdout).unwrap();
    let id = rows[0]["id"].as_str().unwrap();
    let duplicate = rig
        .keel(&[
            "run",
            "--node",
            "node-b",
            "--gpu",
            "none",
            "--no-preflight",
            "--lease-id",
            id,
            "--ram",
            "64",
            "--",
            "/usr/bin/touch",
            "duplicate",
        ])
        .output()
        .unwrap();
    rig.allow_exit("one");
    assert!(first.wait().unwrap().success());
    assert!(!duplicate.status.success());
    assert!(String::from_utf8_lossy(&duplicate.stderr).contains("already has a waiter"));
    assert!(!exists(rig.temp.path(), "duplicate"));
}

#[test]
fn two_64_gb_runs_share_host_and_third_waits_for_a_release() {
    let rig = Rig::new();
    rig.write_sample(60);
    let stale = rig
        .keel(&[
            "run",
            "--node",
            "node-a",
            "--gpu",
            "none",
            "--no-preflight",
            "--ram",
            "64",
            "--timeout",
            "1s",
            "--",
            "/usr/bin/touch",
            "stale-started",
        ])
        .output()
        .unwrap();
    assert_eq!(stale.status.code(), Some(124));
    assert!(String::from_utf8_lossy(&stale.stderr).contains("stale memory telemetry"));
    assert!(!exists(rig.temp.path(), "stale-started"));

    rig.write_sample(0);
    let mut first = rig.hold("node-a", "first", "64", None);
    let mut second = rig.hold("node-b", "second", "64", None);
    wait_for(|| rig.started("first") && rig.started("second"));
    let mut third = rig.hold("node-b", "third", "64", None);
    wait_for(|| {
        let out = rig.keel(&["queue", "--json"]).output().unwrap();
        let rows: Vec<serde_json::Value> = serde_json::from_slice(&out.stdout).unwrap();
        rows.iter().filter(|row| row["state"] == "active").count() == 2
            && rows
                .iter()
                .any(|row| row["state"] == "queued" && row["ram_gb"] == 64.0)
    });
    assert!(!rig.started("third"));
    rig.allow_exit("first");
    assert!(first.wait().unwrap().success());
    wait_for(|| rig.started("third"));
    assert!(second.try_wait().unwrap().is_none());
    rig.allow_exit("second");
    rig.allow_exit("third");
    assert!(second.wait().unwrap().success());
    assert!(third.wait().unwrap().success());
}

#[test]
fn queued_and_orphaned_job_keys_refuse_resumes_then_become_reusable() {
    let rig = Rig::new();
    let run = [
        "run",
        "--node",
        "node-a",
        "--gpu",
        "none",
        "--no-preflight",
        "--job-key",
        "resume-one",
        "--",
        "/usr/bin/true",
    ];
    let enqueue = [
        "enqueue",
        "--node",
        "node-a",
        "--gpu",
        "none",
        "--no-preflight",
        "--ram",
        "1",
        "--job-key",
        "resume-one",
        "--",
        "/usr/bin/touch",
        "durable-started",
    ];
    let queued = rig.keel(&enqueue).output().unwrap();
    assert!(queued.status.success());
    assert!(!exists(rig.temp.path(), "durable-started"));
    assert_duplicate(rig.keel(&enqueue).output().unwrap());
    assert_duplicate(rig.keel(&run).output().unwrap());
    rig.write_sample(0);
    wait_for(|| exists(rig.temp.path(), "durable-started"));
    wait_for(|| rig.keel(&run).output().unwrap().status.success());

    let mut running = rig.hold("node-b", "orphan", "0", Some("resume-one"));
    wait_for(|| rig.started("orphan"));
    running.kill().unwrap();
    running.wait().unwrap();
    assert_duplicate(rig.keel(&run).output().unwrap());
    assert_duplicate(rig.keel(&enqueue).output().unwrap());
    rig.allow_exit("orphan");
    wait_for(|| rig.keel(&run).output().unwrap().status.success());
}
