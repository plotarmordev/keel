//! `--cpu` end to end. Nodes are configured as SSH hosts but used without `--remote`: commands run
//! here, while core counts come from a synthetic state.json, so any topology runs on any machine.

use keel::config::KeelConfig;
use keel::cpu::CpuSnapshot;
use keel::jobs::JobStore;
use keel::queue::{daemon_tick, explain_lease, list_queue, release_lease, LeaseState};
use keel::status::{format_status_compact, format_status_wide};
use keel::telemetry::{format_status_card, KeelState, NodeSnapshot};
use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const WAIT: Duration = Duration::from_secs(90);
/// Journals its start, holds its lease until released (or the rig is gone), journals its end.
const HOLD: &str = r#"printf 'start %s\n' "$2" >> "$1/journal"
while [ -d "$1" ] && [ ! -e "$1/go.$2" ]; do sleep 0.05; done
[ ! -d "$1" ] || printf 'end %s\n' "$2" >> "$1/journal""#;

struct Node {
    name: &'static str,
    cores: u32,
    idle: Option<f64>,
}

struct Rig {
    tmp: tempfile::TempDir,
    cfg: KeelConfig,
    nodes: Vec<Node>,
    running: Vec<(String, Child)>,
}

impl Drop for Rig {
    fn drop(&mut self) {
        for (_, child) in &mut self.running {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

impl Rig {
    /// `(node, ssh host, logical cores)`
    fn new(nodes: &[(&'static str, &'static str, u32)]) -> Self {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().display();
        let mut toml = format!("state_dir = \"{root}/state\"\nlock_dir = \"{root}/locks\"\n");
        for (name, host, _) in nodes {
            toml.push_str(&format!(
                "[[nodes]]\nname = \"{name}\"\nkind = \"linux-nvidia\"\nssh_host = \"{host}\"\n"
            ));
        }
        let path = tmp.path().join("keel.toml");
        fs::write(&path, toml).unwrap();
        let cfg = KeelConfig::load_or_default(Some(&path)).unwrap();
        fs::create_dir_all(&cfg.state_dir).unwrap();
        let nodes = nodes
            .iter()
            .map(|&(name, _, cores)| Node {
                name,
                cores,
                idle: None,
            })
            .collect();
        let rig = Rig {
            tmp,
            cfg,
            nodes,
            running: Vec::new(),
        };
        rig.telemetry();
        rig
    }

    fn telemetry(&self) {
        let now = chrono::Utc::now();
        let state = KeelState {
            timestamp_utc: now.to_rfc3339(),
            timestamp_epoch: now.timestamp(),
            pause_windows: HashMap::new(),
            pause_window_until: HashMap::new(),
            thermal: HashMap::new(),
            nodes: self
                .nodes
                .iter()
                .map(|n| NodeSnapshot {
                    name: n.name.into(),
                    lock_target: n.name.into(),
                    reachable: true,
                    cpu: Some(CpuSnapshot {
                        cores: n.cores,
                        idle: n.idle,
                        sampled_at: now.timestamp(),
                        ..CpuSnapshot::default()
                    }),
                    ..NodeSnapshot::default()
                })
                .collect(),
            services: vec![],
            queue_total: 0,
            worth_it_24h: Default::default(),
        };
        let path = self.cfg.state_json_path();
        let tmp = path.with_extension("tmp");
        fs::write(&tmp, serde_json::to_string(&state).unwrap()).unwrap();
        fs::rename(tmp, path).unwrap();
    }

    /// `keel <verb> --gpu none <args> --`, outside any lease that runs this test suite.
    fn keel(&self, verb: &str, args: &[&str]) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_keel"));
        for key in [
            "KEEL_ALLOCATED_CPUS",
            "KEEL_CPU_LEASE",
            "LEAN_NUM_THREADS",
            "RAYON_NUM_THREADS",
            "CARGO_BUILD_JOBS",
        ] {
            cmd.env_remove(key);
        }
        cmd.arg("--config")
            .arg(self.tmp.path().join("keel.toml"))
            .args([verb, "--gpu", "none"])
            .args(args)
            .arg("--")
            .stdin(Stdio::null());
        cmd
    }

    fn worker(&self, cmd: &mut Command, name: &str) {
        cmd.args(["/bin/sh", "-c", HOLD, "sh"])
            .arg(self.tmp.path())
            .arg(name);
    }

    fn start(&mut self, name: &str, args: &[&str]) {
        let stderr = fs::File::create(self.path(&format!("{name}.err"))).unwrap();
        let mut cmd = self.keel("run", args);
        self.worker(&mut cmd, name);
        let child = cmd.stdout(Stdio::null()).stderr(stderr).spawn().unwrap();
        self.running.push((name.into(), child));
    }

    /// A worker that only the core budget can hold back.
    fn run(&mut self, name: &str, node: &str, cpu: &str) {
        self.start(name, &["--node", node, "--cpu", cpu, "--no-preflight"]);
    }

    fn path(&self, name: &str) -> PathBuf {
        self.tmp.path().join(name)
    }

    /// Bounded wait that keeps the synthetic telemetry fresh.
    fn wait_for<T>(&self, what: &str, mut probe: impl FnMut(&Rig) -> Option<T>) -> T {
        let deadline = Instant::now() + WAIT;
        self.telemetry();
        let mut refreshed = Instant::now();
        loop {
            if let Some(found) = probe(self) {
                return found;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for {what}; journal:\n{}",
                self.journal()
            );
            if refreshed.elapsed() > Duration::from_secs(5) {
                self.telemetry();
                refreshed = Instant::now();
            }
            std::thread::sleep(Duration::from_millis(25));
        }
    }

    fn journal(&self) -> String {
        fs::read_to_string(self.path("journal")).unwrap_or_default()
    }

    /// Workers in the order they started.
    fn started(&self) -> Vec<String> {
        self.journal()
            .lines()
            .filter_map(|l| l.strip_prefix("start ").map(str::to_string))
            .collect()
    }

    fn wait_started(&self, name: &str) {
        self.wait_for(&format!("{name} to start"), |r| {
            r.started().iter().any(|n| n == name).then_some(())
        });
    }

    /// The waiter itself reported that it was refused at least once, for `reason`.
    fn wait_refused(&self, name: &str, reason: &str) {
        self.wait_for(&format!("{name} to be refused"), |r| {
            r.refused(name, reason).then_some(())
        });
    }

    fn refused(&self, name: &str, reason: &str) -> bool {
        fs::read_to_string(self.path(&format!("{name}.err"))).is_ok_and(|log| {
            log.lines()
                .any(|l| l.contains("waiting (") && l.contains(reason))
        })
    }

    fn release(&self, name: &str) {
        fs::write(self.path(&format!("go.{name}")), "").unwrap();
    }

    /// Let `name` finish and wait until its supervisor has given up the lease and exited.
    fn finish(&mut self, name: &str) {
        self.release(name);
        let i = self.running.iter().position(|(n, _)| n == name).unwrap();
        let (_, mut child) = self.running.swap_remove(i);
        let status = self.wait_for("released worker to exit", |_| child.try_wait().unwrap());
        assert!(status.success(), "{name}: {status}");
    }

    fn count(&self, state: LeaseState) -> usize {
        let rows = list_queue(&self.cfg).unwrap();
        rows.iter().filter(|e| e.state == state).count()
    }
}

/// Most workers alive at once. A worker journals its end before its lease is given up, so this
/// can miss an overlap but never invent one.
fn peak(journal: &str) -> usize {
    let (mut live, mut peak) = (0usize, 0usize);
    for line in journal.lines() {
        if line.starts_with("start ") {
            live += 1;
            peak = peak.max(live);
        } else {
            live -= 1;
        }
    }
    peak
}

#[test]
fn ten_worker_burst_fills_the_budget_exactly_and_refills_one_for_one() {
    // 36 cores leave 32 schedulable: exactly five 6-core jobs. Without the reserve six would fit.
    const FIT: usize = 5;
    let mut rig = Rig::new(&[("node-a", "host-a", 36)]);
    let names: Vec<String> = (0..10).map(|i| format!("w{i}")).collect();
    for name in &names {
        rig.run(name, "node-a", "6");
    }
    rig.wait_for("five running and five refused", |r| {
        let started = r.started();
        (started.len() >= FIT
            && names
                .iter()
                .all(|n| started.contains(n) || r.refused(n, "CPU budget")))
        .then_some(())
    });
    assert_eq!(rig.started().len(), FIT, "{}", rig.journal());
    assert_eq!(rig.count(LeaseState::Active), FIT);
    assert_eq!(rig.count(LeaseState::Queued), FIT);

    for done in 0..names.len() {
        let next = rig.started()[done].clone();
        rig.finish(&next);
        let want = names.len().min(done + 1 + FIT);
        rig.wait_for("the freed cores to be reused", |r| {
            (r.started().len() >= want).then_some(())
        });
        assert_eq!(rig.started().len(), want, "{}", rig.journal());
    }
    let journal = rig.journal();
    assert_eq!(peak(&journal), FIT, "{journal}");
    let started: BTreeSet<String> = rig.started().into_iter().collect();
    assert_eq!(started, names.into_iter().collect(), "each runs once");
    let tickets = rig.path("locks/node-a/state/cpu/tickets");
    assert_eq!(fs::read_dir(tickets).unwrap().count(), 0, "leaked tickets");
    assert!(list_queue(&rig.cfg).unwrap().is_empty());
}

#[test]
fn a_small_job_cannot_pass_a_blocked_big_one() {
    let mut rig = Rig::new(&[("node-a", "host-a", 8)]);
    rig.run("four", "node-a", "4");
    rig.run("two", "node-a", "2");
    rig.wait_started("four");
    rig.wait_started("two");
    rig.run("big", "node-a", "all");
    rig.wait_refused("big", "6 cores wanted, 0 of 6 free");
    let big = list_queue(&rig.cfg).unwrap();
    let big = big.iter().find(|e| e.state == LeaseState::Queued).unwrap();
    let why = explain_lease(&rig.cfg, &big.id).unwrap();
    assert!(
        why.contains("cpu=6") && why.contains("CPU: node-a: CPU budget"),
        "{why}"
    );
    rig.finish("two");
    // Two cores are free now and would do for this job, but the big one is first in line.
    rig.run("small", "node-a", "2");
    rig.wait_refused("small", "CPU budget");
    rig.finish("four");
    rig.wait_started("big");
    assert_eq!(rig.started()[2..], ["big"], "{}", rig.journal());
    rig.finish("big");
    rig.wait_started("small");
    rig.finish("small");
}

#[test]
fn cores_stay_reserved_until_an_orphaned_job_exits() {
    let mut rig = Rig::new(&[("node-a", "host-a", 8)]);
    rig.run("victim", "node-a", "4");
    rig.wait_started("victim");
    let (_, mut supervisor) = rig.running.pop().unwrap();
    supervisor.kill().unwrap();
    supervisor.wait().unwrap();
    rig.run("next", "node-a", "4");
    rig.wait_refused("next", "(4 reserved");
    rig.release("victim");
    rig.wait_started("next");
    let journal = rig.journal();
    let end = journal.find("end victim").expect("victim finished");
    assert!(end < journal.find("start next").unwrap(), "{journal}");
    rig.finish("next");
}

#[test]
fn a_cpu_only_run_can_be_released_while_it_runs_or_waits() {
    let mut rig = Rig::new(&[("node-a", "host-a", 8)]);
    rig.run("runs", "node-a", "6");
    rig.wait_started("runs");
    rig.run("waits", "node-a", "6");
    rig.wait_refused("waits", "CPU budget");
    for name in ["waits", "runs"] {
        let i = rig.running.iter().position(|(n, _)| n == name).unwrap();
        let (_, mut child) = rig.running.swap_remove(i);
        let want = if name == "runs" {
            LeaseState::Active
        } else {
            LeaseState::Queued
        };
        let rows = list_queue(&rig.cfg).unwrap();
        let row = rows.iter().find(|e| e.state == want).unwrap();
        release_lease(&rig.cfg, &row.id).unwrap();
        let status = rig.wait_for("the released run to exit", |_| child.try_wait().unwrap());
        assert_eq!(status.code(), Some(keel::queue::EXIT_SIGNAL), "{name}");
    }
    assert!(list_queue(&rig.cfg).unwrap().is_empty());
}

#[test]
fn a_run_blocked_before_the_cpu_queue_is_released_through_its_waiter_record() {
    let mut rig = Rig::new(&[("node-a", "host-a", 8)]);
    // No reading of the host's cores: the run waits without a ticket in any queue.
    rig.nodes.clear();
    rig.telemetry();
    rig.run("waits", "node-a", "2");
    rig.wait_refused("waits", "core count unknown");
    let rows = list_queue(&rig.cfg).unwrap();
    assert_eq!((rows.len(), rows[0].source.as_str()), (1, "waiter"));
    let id = rows[0].id.clone();
    // The same proof of identity as for a ticket: a reused PID is never signalled.
    let record = rig.path(&format!("locks/waiters/{id}.json"));
    let genuine = fs::read_to_string(&record).unwrap();
    let mut forged: serde_json::Value = serde_json::from_str(&genuine).unwrap();
    forged["birth"] = "Mon Jan 1 00:00:00 2001".into();
    fs::write(&record, forged.to_string()).unwrap();
    let refused = release_lease(&rig.cfg, &id).unwrap_err();
    assert!(refused.contains("PID/UID/birth mismatch"), "{refused}");
    fs::write(&record, genuine).unwrap();
    release_lease(&rig.cfg, &id).unwrap();
    let (_, mut child) = rig.running.pop().unwrap();
    let status = rig.wait_for("the released run to exit", |_| child.try_wait().unwrap());
    assert_eq!(status.code(), Some(keel::queue::EXIT_SIGNAL));
}

#[test]
fn cpu_tickets_never_store_the_command_line() {
    let mut rig = Rig::new(&[("node-a", "host-a", 8)]);
    rig.run("--token=hunter2", "node-a", "2");
    rig.wait_started("--token=hunter2");
    let tickets = fs::read_dir(rig.path("locks/node-a/state/cpu/tickets")).unwrap();
    let tickets: Vec<String> = tickets
        .map(|t| fs::read_to_string(t.unwrap().path()).unwrap())
        .collect();
    assert_eq!(tickets.len(), 1);
    assert!(!tickets[0].contains("hunter2"), "{}", tickets[0]);
    rig.finish("--token=hunter2");
}

#[test]
fn a_queued_job_follows_its_host_to_a_smaller_size_and_keeps_its_place() {
    let mut rig = Rig::new(&[("node-a", "host-a", 36)]);
    rig.run("blocker", "node-a", "4");
    rig.wait_started("blocker");
    rig.run("all", "node-a", "all");
    rig.wait_refused("all", "32 cores wanted");
    rig.run("late", "node-a", "2");
    rig.wait_refused("late", "CPU budget");
    let place = |r: &Rig| {
        let rows = list_queue(&r.cfg).unwrap();
        let row = rows.iter().find(|e| e.state == LeaseState::Queued).unwrap();
        (row.id.clone(), row.queued_at, row.cpu.to_string())
    };
    let (id, queued_at, _) = place(&rig);
    // Those 32 cores are never coming back: 18 is all of this host now.
    rig.nodes[0].cores = 20;
    let resized = (id, queued_at, "18".to_string());
    rig.wait_for("the ticket to shrink", |r| {
        (place(r) == resized).then_some(())
    });
    rig.finish("blocker");
    rig.wait_started("all");
    assert_eq!(rig.started(), ["blocker", "all"], "{}", rig.journal());
    rig.finish("all");
    rig.wait_started("late");
    rig.finish("late");
}

#[test]
fn a_durable_job_keeps_its_cores_and_its_place_across_a_waiter_restart() {
    let mut rig = Rig::new(&[("node-a", "host-a", 8)]);
    rig.run("blocker", "node-a", "6");
    rig.wait_started("blocker");
    let enqueue = |rig: &Rig, name: &str| {
        let args = ["--node", "node-a", "--cpu", "4", "--no-preflight"];
        let mut cmd = rig.keel("enqueue", &args);
        rig.worker(&mut cmd, name);
        let out = cmd.output().unwrap();
        assert!(out.status.success(), "{out:?}");
        String::from_utf8(out.stdout).unwrap().trim().to_string()
    };
    let in_line = |rig: &Rig, id: &str| {
        rig.wait_for("a place in the CPU queue", |r| {
            let rows = list_queue(&r.cfg).unwrap();
            rows.iter()
                .any(|e| e.id == *id && e.source == "cpu" && e.state == LeaseState::Queued)
                .then_some(())
        });
    };
    let first = enqueue(&rig, "first");
    in_line(&rig, &first);
    let second = enqueue(&rig, "second");
    in_line(&rig, &second);

    let store = JobStore::at(&rig.cfg);
    let waiter = store.load(&first).unwrap().record.waiter_pid as i32;
    assert_eq!(unsafe { libc::kill(waiter, libc::SIGKILL) }, 0);
    let now = || chrono::Utc::now().timestamp();
    rig.wait_for("the daemon to restart the waiter", |r| {
        let report = daemon_tick(&r.cfg, now()).unwrap();
        report.requeued_jobs.contains(&first).then_some(())
    });
    in_line(&rig, &first);
    rig.finish("blocker");
    rig.wait_for("a queued job to start", |r| {
        (r.started().len() > 1).then_some(())
    });
    assert_eq!(rig.started()[1..], ["first"], "{}", rig.journal());
    let record = store.load(&first).unwrap().record;
    assert_eq!((record.cpu.to_string().as_str(), record.attempt), ("4", 2));
    rig.release("first");
    rig.wait_started("second");
    rig.release("second");
    rig.wait_for("the queue to drain", |r| {
        list_queue(&r.cfg).unwrap().is_empty().then_some(())
    });
}

#[test]
fn a_job_learns_its_cores_and_runs_behind_interactive_work() {
    let rig = Rig::new(&[("node-a", "host-a", 36)]);
    let probe = r#"echo "$KEEL_ALLOCATED_CPUS $LEAN_NUM_THREADS $RAYON_NUM_THREADS $CARGO_BUILD_JOBS $(ps -o nice= -p $$ | tr -d ' ')""#;
    let run = |args: &[&str]| {
        let out = rig
            .keel(
                "run",
                &[&["--node", "node-a", "--no-preflight"], args].concat(),
            )
            .args(["/bin/sh", "-c", probe])
            .env("RAYON_NUM_THREADS", "3")
            .output()
            .unwrap();
        let text = |raw| String::from_utf8(raw).unwrap().trim().to_string();
        (out.status.success(), text(out.stdout), text(out.stderr))
    };
    let own = unsafe { libc::getpriority(libc::PRIO_PROCESS, 0) };
    let batch = own.max(10);
    assert_eq!(run(&["--cpu", "8"]).1, format!("8 8 3 8 {batch}"));
    assert_eq!(run(&["--cpu", "auto"]).1, format!("8 8 3 8 {batch}"));
    assert_eq!(run(&["--cpu", "all"]).1, format!("32 32 3 32 {batch}"));
    assert_eq!(
        run(&["--cpu", "8", "--prio", "p0"]).1,
        format!("8 8 3 8 {own}")
    );
    // The default changes nothing: no variables, no priority, no files.
    fs::remove_dir_all(rig.path("locks")).unwrap();
    assert_eq!(run(&[]).1, format!("3  {own}"));
    assert!(!rig.path("locks/node-a/state/cpu").exists());

    let (ok, _, err) = run(&["--cpu", "33"]);
    assert!(
        !ok && err.contains("33 cores can never fit on node-a"),
        "{err}"
    );
    for bad in ["2.5", "-1", "many"] {
        let (ok, _, err) = run(&["--cpu", bad]);
        assert!(!ok && err.contains("whole number of cores"), "{bad}: {err}");
    }
}

#[test]
fn auto_placement_prefers_free_cores_and_skips_small_hosts() {
    let mut rig = Rig::new(&[
        ("node-a", "host-a", 8),
        ("node-b", "host-b", 20),
        ("node-c", "host-c", 20),
    ]);
    rig.run("busy", "node-b", "10");
    rig.wait_started("busy");
    // Too large for node-a, no room left on node-b.
    let args = ["--node", "auto", "--no-preflight", "--cpu", "12"];
    let out = rig
        .keel("run", &args)
        .args(["/bin/sh", "-c", "echo $KEEL_SELECTED_NODE"])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        String::from_utf8_lossy(&out.stdout).trim(),
        "node-c",
        "{stderr}"
    );
    rig.finish("busy");
}

#[test]
fn a_multi_gpu_host_has_one_core_budget_and_a_gang_takes_all_hosts_or_none() {
    let mut rig = Rig::new(&[("gpu0", "box", 8), ("gpu1", "box", 8), ("other", "far", 8)]);
    // Both GPUs of one box: four cores there, not eight.
    rig.run("pair", "gpu0,gpu1", "4");
    rig.wait_started("pair");
    rig.run("gang", "gpu1,other", "4");
    rig.wait_refused("gang", "gpu1: CPU budget");
    // The gang holds nothing on the free host, but keeps its place there.
    rig.run("fits", "other", "2");
    rig.wait_started("fits");
    rig.run("late", "other", "3");
    rig.wait_refused("late", "other: CPU budget");
    rig.finish("pair");
    rig.wait_started("gang");
    assert_eq!(rig.started(), ["pair", "fits", "gang"]);
    rig.finish("gang");
    rig.wait_started("late");
    rig.finish("fits");
    rig.finish("late");
}

#[test]
fn unmanaged_load_holds_a_job_until_cores_are_idle() {
    let mut rig = Rig::new(&[("node-a", "host-a", 36)]);
    rig.nodes[0].idle = Some(2.0);
    rig.telemetry();
    rig.start("job", &["--node", "node-a", "--cpu", "8"]);
    rig.wait_refused("job", "host CPU is busy, 8 idle cores needed");
    assert!(rig.started().is_empty());
    rig.nodes[0].idle = Some(20.0);
    rig.wait_started("job");
    rig.finish("job");
}

#[test]
fn a_lease_inside_a_cpu_lease_is_refused_instead_of_waiting_for_its_parent() {
    let rig = Rig::new(&[("node-a", "host-a", 8)]);
    let keel = env!("CARGO_BIN_EXE_keel");
    let config = rig.path("keel.toml");
    let config = config.to_str().unwrap();
    let inside = |verb: &str, script: &str| {
        let args = ["--node", "node-a", "--no-preflight", "--cpu", "2"];
        let mut cmd = rig.keel("run", &args);
        cmd.args([keel, "--config", config, verb, "--node", "node-a"]);
        cmd.args(["--gpu", "none", "--no-preflight", "--cpu", "4", "--"]);
        cmd.args(["/bin/sh", "-c", script]).output().unwrap()
    };
    let out = inside("run", "true");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success());
    assert!(stderr.contains("already inside a CPU lease"), "{stderr}");
    // A queued job outlives the lease it was submitted from: its own cores, its own pool sizes.
    let sizes = rig.path("sizes");
    let script = format!(
        "echo $KEEL_ALLOCATED_CPUS $CARGO_BUILD_JOBS > {0}.tmp; mv {0}.tmp {0}",
        sizes.display()
    );
    assert!(inside("enqueue", &script).status.success());
    let sizes = rig.wait_for("the queued job", |_| fs::read_to_string(&sizes).ok());
    assert_eq!(sizes.trim(), "4 4");
}

#[test]
fn status_reports_cores_once_per_host_and_only_when_known() {
    let node = |name: &str, group: Option<&str>, cpu: Option<(u32, u32, f64)>| NodeSnapshot {
        name: name.into(),
        reachable: true,
        ram_total_gb: Some(128.0),
        ram_used_gb: Some(28.0),
        ram_available_gb: Some(100.0),
        host_group: group.map(String::from),
        cpu: cpu.map(|(free, cores, load)| CpuSnapshot {
            cores,
            free,
            load_1m: Some(load),
            ..CpuSnapshot::default()
        }),
        ..NodeSnapshot::default()
    };
    let mut state: KeelState = serde_json::from_str(
        r#"{"timestamp_utc":"","timestamp_epoch":0,"pause_windows":{},"nodes":[],"services":[],
            "queue_total":0,"worth_it_24h":{"window_hours":24,"coverage_hours":0,"tokens_24h":0,
            "cache_hit_pct_24h":null,"total_idle_ram_gb_hours_24h":0,"tokens_per_kwh":null,
            "by_node":[]}}"#,
    )
    .unwrap();
    state.nodes = vec![
        node("mac", None, Some((22, 36, 14.4))),
        node("gpu0", Some("box"), Some((10, 20, 3.0))),
        node("gpu1", Some("box"), Some((10, 20, 3.0))),
        node("old", None, None),
    ];
    let compact = format_status_compact(&state);
    assert!(compact.starts_with("Keel: 300.0/384.0 GB free | CPU: 32/56 cores free | Queue: 0\n"));
    assert!(
        compact.contains("free · 22/36 cores free, load 14\n"),
        "{compact}"
    );
    let wide = format_status_wide(&state);
    assert!(
        wide.contains("384.0 GB  |  Free CPU: 32 / 56 cores  |  Queue"),
        "{wide}"
    );
    let card = format_status_card(&state);
    assert_eq!(card.lines().count(), 6);
    assert!(
        card.contains("- mac 100/128 GB free, 22/36 cores free, load 14 ("),
        "{card}"
    );

    for n in &mut state.nodes {
        n.cpu = None;
    }
    let old = [
        format_status_compact(&state),
        format_status_wide(&state),
        format_status_card(&state),
        serde_json::to_string(&state).unwrap(),
    ];
    assert!(old
        .iter()
        .all(|text| !text.contains("cores") && !text.contains("cpu")));
}
