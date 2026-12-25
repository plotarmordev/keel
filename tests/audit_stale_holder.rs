use keel::config::{KeelConfig, Priority};
use keel::queue::{ensure_target_layout, run_lease, GpuMode, RunOptions};
use std::fs;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

fn shared_run(owner: &str, cmd: &[&str]) -> RunOptions {
    RunOptions {
        targets: vec!["gpu-1".into()],
        auto_place: false,
        ram_gb: 0.0,
        cpu: Default::default(),
        gpu_mode: GpuMode::Shared,
        priority: Priority::P1,
        max_secs: 30,
        timeout_secs: 5,
        yield_grace_secs: 3,
        owner: owner.into(),
        job_key: None,
        lease_id: None,
        notify: None,
        remote: false,
        interruptible: false,
        no_preflight: true,
        cmd: cmd.iter().map(|s| (*s).into()).collect(),
    }
}
#[test]
fn killed_exclusive_holder_does_not_block_subsequent_shared_lease() {
    let tmp = tempfile::tempdir().unwrap();
    let cfg_path = tmp.path().join("keel.toml");
    fs::write(&cfg_path, format!("state_dir = \"{0}/state\"\nlock_dir = \"{0}/locks\"\n[[nodes]]\nname = \"gpu-1\"\nlock_target = \"gpu-1\"\nkind = \"linux-nvidia\"\nssh_host = \"gpu-1\"\n", tmp.path().display())).unwrap();
    let cfg = KeelConfig::load_or_default(Some(&cfg_path)).unwrap();
    let layout = ensure_target_layout(cfg.effective_lock_dir(), None, "gpu-1").unwrap();
    let holder = layout.state_dir.join("holder.json");
    let mut supervisor = Command::new(env!("CARGO_BIN_EXE_keel"))
        .arg("--config")
        .arg(&cfg_path)
        .args([
            "run",
            "--node",
            "gpu-1",
            "--no-preflight",
            "--owner",
            "killed-job",
        ])
        .args(["--", "/bin/sleep", "0.4"])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let start = Instant::now();
    while !holder.exists() {
        assert!(
            start.elapsed() < Duration::from_secs(8),
            "exclusive lease never acquired"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    supervisor.kill().unwrap();
    supervisor.wait().unwrap();
    std::thread::sleep(Duration::from_millis(700));
    assert!(
        holder.exists(),
        "killed supervisor did not leave stale metadata"
    );
    let first_cfg = cfg.clone();
    let first = std::thread::spawn(move || {
        run_lease(&first_cfg, &shared_run("first", &["/bin/sleep", "1.5"])).unwrap()
    });
    std::thread::sleep(Duration::from_millis(400));
    let before = Instant::now();
    assert_eq!(
        run_lease(&cfg, &shared_run("second", &["/usr/bin/true"])).unwrap(),
        0
    );
    let waited = before.elapsed();
    assert_eq!(first.join().unwrap(), 0);
    assert!(
        waited < Duration::from_millis(700),
        "shared lease blocked by stale holder for {waited:?}"
    );
}
