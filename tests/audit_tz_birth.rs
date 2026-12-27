use keel::config::{KeelConfig, NodeConfig, NodeKind};
use keel::queue::{proc_birth, reserve_ram_atomic};
use keel::telemetry::read_live_lease_entries;

#[cfg(target_os = "linux")]
#[test]
fn linux_owner_birth_uses_boot_id_and_start_ticks_not_wall_time() {
    let pid = std::process::id();
    let boot = std::fs::read_to_string("/proc/sys/kernel/random/boot_id").unwrap();
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap();
    let ticks = stat
        .rsplit_once(')')
        .unwrap()
        .1
        .split_whitespace()
        .nth(19)
        .unwrap();
    let birth = format!("{}:{ticks}", boot.trim());
    assert_eq!(proc_birth(pid), birth);
    assert!(keel::telemetry::is_lease_pid_alive(pid, &birth));
    assert!(!keel::telemetry::is_lease_pid_alive(
        pid,
        &format!("other-boot:{ticks}")
    ));
}

#[test]
fn live_ram_lease_remains_visible_across_timezones() {
    let tmp = tempfile::tempdir().unwrap();
    let mut cfg = KeelConfig {
        state_dir: tmp.path().join("state"),
        lock_dir: tmp.path().join("locks"),
        nodes: vec![NodeConfig {
            name: "mac".into(),
            lock_target: "mac-local".into(),
            kind: NodeKind::Macos,
            ram_safety_margin_gb: 16.0,
            ..NodeConfig::default()
        }],
        ..KeelConfig::default()
    };
    cfg.normalize().unwrap();
    let pid = std::process::id();
    std::env::set_var("TZ", "UTC");
    let first = proc_birth(pid);
    let _reservation = reserve_ram_atomic(
        &cfg,
        "mac-local",
        "keel-00000000000000aa",
        "bot",
        8.0,
        false,
        Some((128.0, 100.0)),
    )
    .unwrap();
    std::env::set_var("TZ", "America/New_York");
    assert!(!first.is_empty());
    assert_eq!(first, proc_birth(pid));
    assert_eq!(
        read_live_lease_entries(cfg.effective_lock_dir(), "mac-local").len(),
        1
    );
}
