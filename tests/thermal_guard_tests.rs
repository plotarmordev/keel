use chrono::Utc;
use keel::config::{KeelConfig, Priority};
use keel::queue::preflight_check;
use keel::scheduler::{
    decide, Action, ClusterSnapshot, DeferReason, GpuMode, NodeState, QueuedRequest,
};
use keel::status::{format_status_compact, format_status_wide};
use keel::telemetry::{
    evaluate_thermal, format_status_card, load_fresh_state, KeelState, NodeSnapshot, WorthItSummary,
};
use keel::thermal::ThermalLevel;
use std::collections::HashMap;

const STACK_TOML: &str = r#"
[[nodes]]
name = "gpu-node-1"
lock_target = "gpu-node-1"
short_name = "GPU1"
kind = "linux-nvidia"
ssh_host = "gpu-node-1"

[[nodes]]
name = "gpu-node-2"
lock_target = "gpu-node-2"
short_name = "GPU2"
kind = "linux-nvidia"
ssh_host = "gpu-node-2"

[thermal]
warn_c = 82.0
hold_c = 85.0
resume_c = 76.0
advice = "stagger heavy jobs across the stack"
"#;

fn stack_cfg() -> KeelConfig {
    let mut cfg: KeelConfig = toml::from_str(STACK_TOML).unwrap();
    cfg.normalize().unwrap();
    cfg
}

fn node(name: &str, short: &str, temp_c: Option<f64>, reachable: bool) -> NodeSnapshot {
    NodeSnapshot {
        name: name.into(),
        lock_target: name.into(),
        short_name: Some(short.into()),
        role: "Linux GPU".into(),
        reachable,
        ram_total_gb: Some(130.66),
        ram_used_gb: Some(54.5),
        ram_available_gb: Some(76.2),
        gpu_util_pct: Some(96.0),
        gpu_temp_c: temp_c,
        gpu_power_w: Some(49.0),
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
    }
}

fn state(now: i64, top: Option<f64>, top_reachable: bool, mid: Option<f64>) -> KeelState {
    KeelState {
        timestamp_utc: "2026-12-02T00:00:00Z".into(),
        timestamp_epoch: now,
        pause_windows: HashMap::new(),
        pause_window_until: HashMap::new(),
        thermal: HashMap::new(),
        nodes: vec![
            node("gpu-node-1", "GPU1", top, top_reachable),
            node("gpu-node-2", "GPU2", mid, true),
        ],
        services: vec![],
        queue_total: 0,
        worth_it_24h: WorthItSummary::default(),
    }
}

/// Run one collector tick: evaluate against the previous snapshot and store the result.
fn tick(cfg: &KeelConfig, prev: Option<&KeelState>, mut next: KeelState) -> KeelState {
    next.thermal = evaluate_thermal(cfg, &next.nodes, prev, next.timestamp_epoch);
    next
}

fn level(st: &KeelState, node: &str) -> ThermalLevel {
    st.thermal.get(node).map_or(ThermalLevel::Ok, |t| t.level)
}

#[test]
fn hold_follows_the_node_across_snapshots_and_survives_a_json_round_trip() {
    let cfg = stack_cfg();
    let s1 = tick(&cfg, None, state(1_000, Some(80.0), true, Some(83.0)));
    assert_eq!(level(&s1, "gpu-node-1"), ThermalLevel::Ok);
    assert_eq!(level(&s1, "gpu-node-2"), ThermalLevel::Warn);

    // 85 °C trips the hold.
    let s2 = tick(&cfg, Some(&s1), state(1_016, Some(85.0), true, Some(79.0)));
    assert_eq!(level(&s2, "gpu-node-1"), ThermalLevel::Hold);
    assert_eq!(level(&s2, "gpu-node-2"), ThermalLevel::Ok);

    // The collector reads the previous snapshot back from state.json, so the latch must
    // survive serialization.
    let s2: KeelState = serde_json::from_str(&serde_json::to_string(&s2).unwrap()).unwrap();
    let s3 = tick(&cfg, Some(&s2), state(1_032, Some(80.0), true, Some(79.0)));
    assert_eq!(
        level(&s3, "gpu-node-1"),
        ThermalLevel::Hold,
        "80 °C is still above resume"
    );
    assert_eq!(s3.thermal["gpu-node-1"].since_epoch, 1_016);

    // An unreachable node (it crashed while held) stays held until it reports a cool reading.
    let s4 = tick(&cfg, Some(&s3), state(1_048, None, false, Some(79.0)));
    assert_eq!(level(&s4, "gpu-node-1"), ThermalLevel::Hold);
    let s5 = tick(&cfg, Some(&s4), state(1_064, Some(43.0), true, Some(79.0)));
    assert!(s5.thermal.is_empty(), "cooled to 43 °C: hold released");
    assert!(!serde_json::to_string(&s5).unwrap().contains("thermal"));
}

#[test]
fn status_views_name_the_held_node_and_the_advice() {
    let cfg = stack_cfg();
    let st = tick(&cfg, None, state(1_000, Some(85.0), true, Some(83.0)));
    let compact = format_status_compact(&st);
    assert!(
        compact.contains(
            "ALERT: GPU1 GPU 85°C: thermal hold, new GPU leases wait until it cools to 76°C (hold at 85°C) — stagger heavy jobs across the stack\n"
        ),
        "{compact}"
    );
    assert!(
        compact.contains("WARN: GPU2 GPU 83°C: above the 82°C warning level"),
        "{compact}"
    );
    assert!(format_status_wide(&st).contains("ALERT: GPU1 GPU 85°C: thermal hold"));
    assert!(format_status_card(&st).starts_with("# Keel Status (thermal-hold)"));

    let cool = tick(&cfg, None, state(1_000, Some(70.0), true, Some(70.0)));
    let compact = format_status_compact(&cool);
    assert!(
        !compact.contains("ALERT") && !compact.contains("WARN"),
        "{compact}"
    );
    assert!(format_status_card(&cool).starts_with("# Keel Status (healthy)"));
}

#[test]
fn guard_is_off_without_thresholds_and_old_snapshots_still_load() {
    let mut cfg: KeelConfig =
        toml::from_str("[[nodes]]\nname = \"gpu-node-1\"\nlock_target = \"gpu-node-1\"\n").unwrap();
    cfg.normalize().unwrap();
    let hot = state(1_000, Some(95.0), true, Some(95.0));
    assert!(evaluate_thermal(&cfg, &hot.nodes, None, 1_000).is_empty());

    // A snapshot written before the guard existed has no `thermal` key.
    let mut json = serde_json::to_value(&hot).unwrap();
    assert!(json.get("thermal").is_none());
    json["timestamp_epoch"] = 5.into();
    let old: KeelState = serde_json::from_value(json).unwrap();
    assert!(old.thermal.is_empty());

    let mut bad: KeelConfig = toml::from_str(&format!(
        "{STACK_TOML}\n[thermal.nodes.gpu-node-typo]\nhold_c = 80.0\n"
    ))
    .unwrap();
    let err = bad.normalize().unwrap_err();
    assert!(err.contains("gpu-node-typo"), "{err}");
}

fn req(id: &str, gpu_mode: GpuMode, seq: u64) -> QueuedRequest {
    QueuedRequest {
        lease_id: id.into(),
        ticket: format!("{seq:020}-100-501-aabbccdd.json"),
        seq,
        targets: vec!["gpu-node-1".into()],
        owner: format!("owner-{id}"),
        priority: Some(Priority::P1),
        gpu_mode,
        ram_gb: 0.0,
        interruptible: false,
        created_at: 1_000,
        max_secs: 600,
        no_preflight: false,
        notify_target: None,
    }
}

fn outcome<'a>(actions: &'a [Action], id: &str) -> &'a Action {
    actions
        .iter()
        .find(|a| match a {
            Action::Grant { lease_id, .. } | Action::Defer { lease_id, .. } => lease_id == id,
            _ => false,
        })
        .unwrap_or_else(|| panic!("no decision for {id}: {actions:?}"))
}

#[test]
fn held_node_defers_gpu_leases_but_not_cpu_only_or_no_preflight_ones() {
    const DETAIL: &str = "GPU1 GPU 85°C: thermal hold";
    let mut top = NodeState::healthy_local("gpu-node-1", 130.66, 76.2);
    top.thermal_hold = Some(DETAIL.into());
    let mut forced = req("forced", GpuMode::Exclusive, 4);
    forced.no_preflight = true;

    for (id, mode) in [("excl", GpuMode::Exclusive), ("shared", GpuMode::Shared)] {
        let snap = ClusterSnapshot {
            nodes: vec![top.clone()],
            queued: vec![req(id, mode, 1)],
            ..ClusterSnapshot::default()
        };
        match outcome(&decide(&snap, 2_000), id) {
            Action::Defer {
                reason: reason @ DeferReason::ThermalHold { target, .. },
                ..
            } => {
                assert_eq!(target, "gpu-node-1");
                assert_eq!(reason.to_string(), DETAIL, "`keel why` shows the detail");
            }
            other => panic!("{id} must be held, got {other:?}"),
        }
    }

    // CPU-only work adds no GPU heat, and --no-preflight stays the operator's override.
    for request in [req("cpu", GpuMode::None, 1), forced] {
        let id = request.lease_id.clone();
        let snap = ClusterSnapshot {
            nodes: vec![top.clone()],
            queued: vec![request],
            ..ClusterSnapshot::default()
        };
        assert!(
            matches!(outcome(&decide(&snap, 2_000), &id), Action::Grant { .. }),
            "{id} must be granted"
        );
    }

    // Once the hold clears, the same request is granted.
    top.thermal_hold = None;
    let snap = ClusterSnapshot {
        nodes: vec![top],
        queued: vec![req("excl", GpuMode::Exclusive, 1)],
        ..ClusterSnapshot::default()
    };
    assert!(matches!(
        outcome(&decide(&snap, 2_000), "excl"),
        Action::Grant { .. }
    ));
}

#[test]
fn preflight_uses_recent_persisted_hold_after_thirty_seconds_and_config_removal_releases_it() {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg: KeelConfig = toml::from_str(
        "[[nodes]]\nname = \"gpu-node-1\"\nlock_target = \"gpu-node-1\"\n\
         [thermal]\nhold_c = 85.0\nresume_c = 76.0\n",
    )
    .unwrap();
    cfg.state_dir = dir.path().to_path_buf();
    cfg.normalize().unwrap();
    let observed = Utc::now().timestamp() - 60;
    let snapshot = tick(&cfg, None, state(observed, Some(86.0), true, None));
    std::fs::write(
        cfg.state_json_path(),
        serde_json::to_vec(&snapshot).unwrap(),
    )
    .unwrap();

    let target = vec!["gpu-node-1".into()];
    assert!(load_fresh_state(&cfg, 30).is_none());
    let recent = load_fresh_state(&cfg, 900).expect("hold remains available after 30 seconds");
    let err = preflight_check(&cfg, &target, 0.0, GpuMode::Exclusive, Some(&recent)).unwrap_err();
    assert!(err.contains("thermal hold"), "{err}");

    cfg.thermal = Default::default();
    assert!(
        preflight_check(&cfg, &target, 0.0, GpuMode::Exclusive, Some(&snapshot)).is_ok(),
        "removing the guard must not honor an old hold in state.json"
    );
}
