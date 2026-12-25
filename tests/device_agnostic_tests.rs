use chrono::Utc;
use http_body_util::{BodyExt, Full};
use hyper::body::Bytes;
use hyper::{Request, StatusCode};
use hyper_util::client::legacy::Client;
use hyper_util::rt::TokioExecutor;
use keel::config::{KeelConfig, NodeKind, Priority};
use keel::gateway::{start_gateway, AdmissionController};
use keel::queue::{
    enqueue_lease, ensure_target_layout, reserve_ram_atomic, EnqueueOptions, GpuMode,
};
use keel::status::{format_status_compact, format_status_wide, render_dashboard_html};
use keel::telemetry::{format_status_card, KeelState, NodeSnapshot, WorthItSummary};
use std::collections::HashMap;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::sync::Arc;
use tempfile::TempDir;

/// End-to-end device-agnostic proof using arbitrary user hardware names:
/// `my-macbook`, `rtx-5090`, `rtx-4090`, gang group `my-rtx-pair`, and a custom script `notify_command`.
#[tokio::test]
async fn custom_hardware_macbook_and_rtx_pair_end_to_end() {
    // This test asserts scripted notices arrive; a developer's dry-run switch would mute them.
    std::env::remove_var(keel::notify::DRY_RUN_ENV);
    let dir = TempDir::new().unwrap();
    let notify_out = dir.path().join("notify.log");
    let notify_script = dir.path().join("notify.sh");
    fs::write(
        &notify_script,
        format!(
            "#!/bin/sh\nprintf '%s|%s|%s|%s\\n' \"$1\" \"$2\" \"$3\" \"$4\" >> \"{}\"\n",
            notify_out.display()
        ),
    )
    .unwrap();
    fs::set_permissions(&notify_script, fs::Permissions::from_mode(0o755)).unwrap();

    let toml_path = dir.path().join("keel.toml");
    let toml_body = format!(
        r#"
state_dir = "{state}"
lock_dir = "{locks}"
status_card_path = "{card}"
notify_targets = ["alerts/gpu-ops"]
notify_command = ["{script}", "{{target}}", "{{event}}", "{{lease_id}}", "{{subject}}"]
private_caller_patterns = ["stealth"]

[groups]
my-rtx-pair = ["rtx-5090", "rtx-4090"]

[[nodes]]
name = "my-macbook"
short_name = "MBP"
aliases = ["laptop"]
kind = "macos"
role = "M4 Max Laptop"
ram_safety_margin_gb = 24.0
gpu_wired_limit_gb = 96.0
resident_baseline_gb = 16.0

[[nodes]]
name = "rtx-5090"
short_name = "5090"
kind = "linux-nvidia"
role = "RTX 5090 Rig"
ssh_host = "rtx-5090"
ram_safety_margin_gb = 8.0

[[nodes]]
name = "rtx-4090"
short_name = "4090"
kind = "linux-nvidia"
role = "RTX 4090 Rig"
ssh_host = "rtx-4090"
ram_safety_margin_gb = 8.0

[gateway]
name = "rtx-gateway"
upstream = "http://127.0.0.1:9999"
stats_allowed_ips = ["127.0.0.1", "::1"]

[[gateway.listeners]]
bind = "127.0.0.1:0"
default_priority = "p1"
"#,
        state = dir.path().join("state").display(),
        locks = dir.path().join("locks").display(),
        card = dir.path().join("status.md").display(),
        script = notify_script.display(),
    );
    fs::write(&toml_path, toml_body).unwrap();

    // 1. Load arbitrary user TOML and verify node normalization, aliases, and groups.
    let cfg = KeelConfig::load_or_default(Some(&toml_path)).unwrap();
    assert_eq!(cfg.nodes.len(), 3);
    assert_eq!(cfg.nodes[0].effective_kind(), NodeKind::Macos);
    assert_eq!(cfg.nodes[1].effective_kind(), NodeKind::LinuxNvidia);
    assert_eq!(
        cfg.resolve_targets(Some("laptop"), None).unwrap(),
        vec!["my-macbook"]
    );
    assert_eq!(
        cfg.resolve_targets(None, Some("my-rtx-pair")).unwrap(),
        vec!["rtx-4090", "rtx-5090"]
    );
    assert!(cfg.resolve_targets(Some("unknown-box"), None).is_err());

    // 2. Atomic RAM budget on `my-macbook` (128 GB total, 24 GB OS margin, 16 GB resident, 96 GB GPU wired cap).
    let ram_g1 = reserve_ram_atomic(
        &cfg,
        "my-macbook",
        "keel-0000000000000001",
        "coder-a",
        60.0,
        true,
        Some((128.0, 100.0)),
    )
    .unwrap();
    // 16 + 60 + 30 = 106 > 96 GB GPU wired cap -> rejected.
    assert!(reserve_ram_atomic(
        &cfg,
        "my-macbook",
        "keel-0000000000000002",
        "coder-b",
        30.0,
        true,
        Some((128.0, 100.0)),
    )
    .is_err());
    drop(ram_g1);

    // 3. Unified gang enqueue on `my-rtx-pair` runs in the single queue and fires custom `notify_command`
    //    on start and completion without claim tokens or silent expiry.
    for t in ["rtx-4090", "rtx-5090"] {
        ensure_target_layout(cfg.effective_lock_dir(), None, t).unwrap();
    }
    let marker = dir.path().join("gang-ran.txt");
    let lease_id = enqueue_lease(
        &cfg,
        &EnqueueOptions {
            targets: cfg.resolve_targets(None, Some("my-rtx-pair")).unwrap(),
            auto_place: false,
            ram_gb: 0.0,
            cpu: Default::default(),
            gpu_mode: GpuMode::Exclusive,
            priority: Priority::P1,
            max_secs: 600,
            timeout_secs: 15,
            owner: "trainer".into(),
            job_key: None,
            notify: Some("alerts/gpu-ops".into()),
            remote: false,
            interruptible: false,
            no_preflight: true,
            config_path: Some(toml_path.clone()),
            keel_bin: Some(std::path::PathBuf::from(env!("CARGO_BIN_EXE_keel"))),
            cmd: vec![
                "/bin/sh".into(),
                "-c".into(),
                format!("echo RAN > \"{}\"", marker.display()),
            ],
        },
    )
    .unwrap();

    // Wait for the detached waiter to run and deliver both `started` and `completed` notifications.
    for _ in 0..100 {
        if let Ok(log) = fs::read_to_string(&notify_out) {
            if log.contains("|completed|") {
                break;
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    assert_eq!(fs::read_to_string(&marker).unwrap().trim(), "RAN");
    let delivered = fs::read_to_string(&notify_out).unwrap();
    let lines: Vec<&str> = delivered.lines().collect();
    assert_eq!(
        lines.len(),
        2,
        "expected started + completed notifications: {delivered}"
    );
    assert!(lines[0].starts_with(&format!("alerts/gpu-ops|started|{lease_id}|")));
    assert!(lines[1].starts_with(&format!("alerts/gpu-ops|completed|{lease_id}|")));

    // 4. Status + dashboard + status card rendering with custom short names and decimal GB only.
    let state = KeelState {
        timestamp_utc: "2026-11-27T01:30:00Z".into(),
        timestamp_epoch: Utc::now().timestamp(),
        pause_windows: HashMap::new(),
        pause_window_until: HashMap::new(),
        thermal: HashMap::new(),
        nodes: vec![
            NodeSnapshot {
                name: "my-macbook".into(),
                lock_target: "my-macbook".into(),
                short_name: Some("MBP".into()),
                role: "M4 Max Laptop".into(),
                reachable: true,
                ram_total_gb: Some(128.0),
                ram_used_gb: Some(42.0),
                ram_available_gb: Some(86.0),
                gpu_util_pct: Some(12.0),
                gpu_temp_c: None,
                gpu_power_w: None,
                gpu_vram_used_gb: None,
                gpu_vram_total_gb: None,
                gpu_index: None,
                host_group: None,
                cpu: None,
                metal_alloc_gb: Some(18.5),
                compute_apps: vec![],
                external_manual_busy: false,
                external_manual_reason: None,
                active_lease: None,
                notes: vec![],
            },
            NodeSnapshot {
                name: "rtx-5090".into(),
                lock_target: "rtx-5090".into(),
                short_name: Some("5090".into()),
                role: "RTX 5090 Rig".into(),
                reachable: true,
                ram_total_gb: Some(128.0),
                ram_used_gb: Some(24.0),
                ram_available_gb: Some(104.0),
                gpu_util_pct: Some(84.0),
                gpu_temp_c: Some(67.0),
                gpu_power_w: Some(420.0),
                gpu_vram_used_gb: None,
                gpu_vram_total_gb: None,
                gpu_index: None,
                host_group: None,
                cpu: None,
                metal_alloc_gb: None,
                compute_apps: vec![],
                external_manual_busy: false,
                external_manual_reason: None,
                active_lease: None,
                notes: vec![],
            },
        ],
        services: vec![],
        queue_total: 0,
        worth_it_24h: WorthItSummary::default(),
    };
    let compact = format_status_compact(&state);
    let wide = format_status_wide(&state);
    let html = render_dashboard_html(&state);
    let card = format_status_card(&state);
    assert!(compact.contains("MBP") && compact.contains("5090") && !compact.contains("GiB"));
    assert!(wide.contains("my-macbook") && wide.contains("rtx-5090") && !wide.contains("GiB"));
    assert!(html.contains("my-macbook") && html.contains("rtx-5090") && !html.contains("GiB"));
    assert_eq!(card.lines().count(), 6);

    // 5. Gateway serves both `/keel/stats` and backward-compatible `/fleet/stats`.
    let ctrl = AdmissionController::new(cfg.gateway.clone(), Some(Arc::new(|_| {})));
    let gw = start_gateway(ctrl).await.unwrap();
    let addr = gw.bound_addrs[0];
    let client = Client::builder(TokioExecutor::new()).build_http::<Full<Bytes>>();
    for endpoint in [
        "/keel/stats",
        "/fleet/stats",
        "/keel/healthz",
        "/fleet/healthz",
    ] {
        let resp = client
            .request(
                Request::builder()
                    .method("GET")
                    .uri(format!("http://{addr}{endpoint}"))
                    .body(Full::new(Bytes::new()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "failed endpoint {endpoint}");
        let _ = resp.into_body().collect().await;
    }
    gw.shutdown().await;
}

/// Verify backward compatibility with legacy `fleet.toml` field names (`fleet_dir`, `gpu_lock_root`, `allowed_notify_targets`).
#[test]
fn backward_compatible_with_legacy_fleet_toml_schema() {
    let dir = TempDir::new().unwrap();
    let cfg_path = dir.path().join("fleet.toml");
    let raw = format!(
        r#"
fleet_dir = "{state}"
gpu_lock_root = "{locks}"
allowed_notify_targets = ["worker:alpha"]

[[nodes]]
name = "workstation"
lock_target = "workstation-gpu"
role = "Primary Box"
ram_safety_margin_gb = 16.0
"#,
        state = dir.path().join("legacy-state").display(),
        locks = dir.path().join("legacy-locks").display(),
    );
    fs::write(&cfg_path, raw).unwrap();

    let cfg = KeelConfig::load_or_default(Some(&cfg_path)).unwrap();
    assert_eq!(cfg.state_dir, dir.path().join("legacy-state"));
    assert_eq!(cfg.effective_lock_dir(), dir.path().join("legacy-locks"));
    assert!(cfg.is_allowed_notify_target("worker:alpha"));
    assert_eq!(
        cfg.resolve_targets(Some("workstation"), None).unwrap(),
        vec!["workstation-gpu"]
    );
}
