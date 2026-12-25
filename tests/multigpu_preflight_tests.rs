use keel::config::{KeelConfig, NodeConfig, NodeKind, DEFAULT_EXTERNAL_GPU_MEM_MB};
use keel::queue::{evaluate_remote_nvidia_preflight, GpuMode};
use keel::status::{format_status_compact, format_status_wide};
use keel::telemetry::{
    detect_nvidia_external_busy, linux_nvidia_remote_preflight_cmd, linux_nvidia_remote_probe_cmd,
    nvidia_smi_apps_args, nvidia_smi_gpu_args, parse_nvidia_gpu_csv, parse_nvidia_gpu_csv_full,
    ActiveLeaseSummary, ComputeApp, KeelState, NodeSnapshot, WorthItSummary,
};
use std::collections::HashMap;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::process::Command;
use tempfile::TempDir;

#[test]
fn config_gpu_index_pci_bus_id_and_external_mem_threshold_validation() {
    let raw = r#"
external_gpu_mem_mb = 1500

[groups]
all-gpus = ["gpu0", "gpu1"]

[[nodes]]
name = "gpu0"
lock_target = "gpu0"
short_name = "GPU0"
kind = "linux-nvidia"
gpu_index = 0

[[nodes]]
name = "gpu1"
lock_target = "gpu1"
short_name = "GPU1"
kind = "linux-nvidia"
gpu_pci_bus_id = "00000000:02:00.0"
external_gpu_mem_mb = 0
"#;
    let mut cfg: KeelConfig = toml::from_str(raw).unwrap();
    cfg.normalize().unwrap();

    assert_eq!(cfg.nodes[0].gpu_index, Some(0));
    assert_eq!(cfg.nodes[0].gpu_selector().as_deref(), Some("0"));
    assert_eq!(cfg.nodes[0].effective_external_gpu_mem_mb(), 1500);

    assert_eq!(cfg.nodes[1].gpu_index, None);
    assert_eq!(
        cfg.nodes[1].gpu_selector().as_deref(),
        Some("00000000:02:00.0")
    );
    assert_eq!(cfg.nodes[1].effective_external_gpu_mem_mb(), 0);

    // Unsafe PCI bus ID (flag or shell injection) is rejected by normalize().
    for bad in ["-i 0", "0; id", "01:00.0'$(whoami)"] {
        let bad_toml =
            format!("[[nodes]]\nname = \"g0\"\nlock_target = \"g0\"\ngpu_pci_bus_id = \"{bad}\"\n");
        let mut bad_cfg: KeelConfig = toml::from_str(&bad_toml).unwrap();
        assert!(
            bad_cfg.normalize().is_err(),
            "unsafe gpu_pci_bus_id '{bad}' must be rejected"
        );
    }

    // Backwards compatibility: existing Mac + single-GPU remote config without new fields.
    let legacy_toml = r#"
fleet_dir = "/tmp/legacy-state"
gpu_lock_root = "/tmp/legacy-locks"

[[nodes]]
name = "mac"
lock_target = "mac"
kind = "macos"

[[nodes]]
name = "node-top"
lock_target = "node-top"
kind = "linux-nvidia"
ssh_host = "node-top"
"#;
    let mut legacy: KeelConfig = toml::from_str(legacy_toml).unwrap();
    legacy.normalize().unwrap();
    assert_eq!(legacy.nodes[0].gpu_selector(), None);
    assert_eq!(legacy.nodes[1].gpu_selector(), None);
    assert_eq!(
        legacy.nodes[1].effective_external_gpu_mem_mb(),
        DEFAULT_EXTERNAL_GPU_MEM_MB
    );
    assert!(!nvidia_smi_gpu_args(&legacy.nodes[1]).contains(&"-i".to_string()));
    assert!(!nvidia_smi_apps_args(&legacy.nodes[1]).contains(&"-i".to_string()));
}

#[test]
fn nvidia_smi_args_and_remote_probe_commands_scope_per_gpu_index() {
    let mut n = NodeConfig {
        name: "gpu1".into(),
        lock_target: "gpu1".into(),
        kind: NodeKind::LinuxNvidia,
        gpu_index: Some(1),
        ..NodeConfig::default()
    };
    let gpu_args = nvidia_smi_gpu_args(&n);
    assert_eq!(gpu_args[0], "-i");
    assert_eq!(gpu_args[1], "1");
    assert!(gpu_args[2].contains("memory.used,memory.total"));

    let apps_args = nvidia_smi_apps_args(&n);
    assert_eq!(apps_args[0], "-i");
    assert_eq!(apps_args[1], "1");
    assert!(apps_args[2].contains("--query-compute-apps="));

    let probe = linux_nvidia_remote_probe_cmd(n.gpu_selector().as_deref());
    assert!(probe.contains("nvidia-smi -i 1 --query-gpu="));
    assert!(probe.contains("nvidia-smi -i 1 --query-compute-apps="));
    assert!(!probe.contains('\''));

    let preflight = linux_nvidia_remote_preflight_cmd(n.gpu_selector().as_deref());
    assert!(preflight.contains("nvidia-smi -i 1 --query-gpu="));
    assert!(preflight.contains("nvidia-smi -i 1 --query-compute-apps="));
    assert!(!preflight.contains('\''));

    // Without gpu_index/bus_id, no -i flag is emitted.
    n.gpu_index = None;
    let plain_probe = linux_nvidia_remote_probe_cmd(n.gpu_selector().as_deref());
    assert!(!plain_probe.contains(" -i "));
}

#[test]
fn parse_nvidia_gpu_csv_full_handles_legacy_na_discrete_and_multi_gpu() {
    // Legacy 4-column output stays compatible.
    let legacy = parse_nvidia_gpu_csv_full("NVIDIA GPU, 7, 48, 11.2");
    assert_eq!(
        (legacy.util_pct, legacy.temp_c, legacy.power_w),
        (Some(7.0), Some(48.0), Some(11.2))
    );
    assert_eq!(legacy.mem_used_mib, None);
    assert_eq!(legacy.mem_total_mib, None);
    assert_eq!(
        parse_nvidia_gpu_csv("NVIDIA GPU, 7, 48, 11.2"),
        (Some(7.0), Some(48.0), Some(11.2))
    );

    // Unified-memory GPU returning [N/A] for VRAM never falsely triggers VRAM thresholds.
    let unified = parse_nvidia_gpu_csv_full("NVIDIA Unified, 12, 51, 18.4, [N/A], [N/A]");
    assert_eq!(unified.util_pct, Some(12.0));
    assert_eq!(unified.mem_used_mib, None);
    assert_eq!(unified.mem_total_mib, None);

    // Single discrete GPU with 6 columns.
    let discrete = parse_nvidia_gpu_csv_full("NVIDIA Workstation, 31, 58.18, 77.39, 14653, 97887");
    assert_eq!(discrete.util_pct, Some(31.0));
    assert_eq!(discrete.temp_c, Some(58.18));
    assert_eq!(discrete.power_w, Some(77.39));
    assert_eq!(discrete.mem_used_mib, Some(14653));
    assert_eq!(discrete.mem_total_mib, Some(97887));

    // Un-filtered multi-GPU output sums VRAM across cards so un-indexed checks fail closed.
    let multi = parse_nvidia_gpu_csv_full(
        "NVIDIA Card0, 0, 42.0, 20.0, 1, 97887\nNVIDIA Card1, 65, 61.0, 220.0, 52000, 97887\n",
    );
    assert_eq!(multi.util_pct, Some(0.0));
    assert_eq!(multi.mem_used_mib, Some(52001));
    assert_eq!(multi.mem_total_mib, Some(195774));
}

#[test]
fn cross_user_vram_threshold_blocks_hidden_pids_and_respects_leases_and_override() {
    let mut nc = NodeConfig {
        name: "gpu1".into(),
        lock_target: "gpu1".into(),
        kind: NodeKind::LinuxNvidia,
        gpu_index: Some(1),
        ..NodeConfig::default()
    };

    // Hidden cross-user PID (apps empty) with 14653 MiB (~15.4 GB) VRAM -> blocked with clear decimal GB + GPU index.
    let reason = detect_nvidia_external_busy(&nc, &[], Some(14653), Some(97887), None, false)
        .expect("must block unleased cross-user VRAM above threshold");
    assert!(reason.contains("external/manual"), "{reason}");
    assert!(reason.contains("GPU 1"), "{reason}");
    assert!(reason.contains("15.4 GB"), "{reason}");
    assert!(reason.contains("102.6 GB"), "{reason}");
    assert!(
        !reason.contains("MiB") && !reason.contains("GiB"),
        "must report decimal GB/MB only: {reason}"
    );

    // At or below threshold (2000 MiB) -> allowed.
    assert!(detect_nvidia_external_busy(&nc, &[], Some(2000), Some(97887), None, false).is_none());

    // Active exclusive or shared Keel GPU lease owns the GPU -> never falsely flagged external/manual.
    for mode in [GpuMode::Exclusive, GpuMode::Shared] {
        let lease = ActiveLeaseSummary {
            target: "gpu1".into(),
            owner: "agent-job".into(),
            source: "flock".into(),
            gpu_mode: mode,
            ram_gb: 0.0,
            pid: Some(1234),
            child_pid: None,
            active_pids: vec![1234],
            lease_id: Some("keel-0123456789abcdef".into()),
            cmd_hint: None,
            waiting_tickets: 0,
        };
        assert!(
            detect_nvidia_external_busy(&nc, &[], Some(80000), Some(97887), Some(&lease), false)
                .is_none(),
            "active {mode} lease must not be flagged as external/manual VRAM"
        );
    }

    // CPU-only lease (GpuMode::None) does NOT own the GPU -> VRAM above threshold still blocks.
    let cpu_lease = ActiveLeaseSummary {
        target: "gpu1".into(),
        owner: "cpu-job".into(),
        source: "flock".into(),
        gpu_mode: GpuMode::None,
        ram_gb: 16.0,
        pid: Some(2222),
        child_pid: None,
        active_pids: vec![2222],
        lease_id: Some("keel-fedcba9876543210".into()),
        cmd_hint: None,
        waiting_tickets: 0,
    };
    assert!(detect_nvidia_external_busy(
        &nc,
        &[],
        Some(25000),
        Some(97887),
        Some(&cpu_lease),
        false
    )
    .is_some());

    // Resident service VRAM is accounted for when pause window is closed, but excess unattributed VRAM still blocks.
    // Host-RAM `resident_baseline_gb` must NOT excuse unattributed discrete GPU VRAM.
    nc.resident_baseline_gb = 32.0;
    assert!(
        detect_nvidia_external_busy(&nc, &[], Some(15000), Some(97887), None, false).is_some(),
        "host-RAM resident_baseline_gb must not hide unattributed discrete GPU VRAM"
    );
    nc.resident_baseline_gb = 0.0;
    let resident = vec![ComputeApp {
        pid: 777,
        process_name: "model-server".into(),
        memory_gb: 20.97, // ~20000 MiB
        leased: true,
        attribution: "resident/service".into(),
    }];
    assert!(
        detect_nvidia_external_busy(&nc, &resident, Some(20500), Some(97887), None, false)
            .is_none()
    );
    let excess = detect_nvidia_external_busy(&nc, &resident, Some(50500), Some(97887), None, false)
        .expect("hidden job on top of resident service must still block");
    assert!(excess.contains("unattributed"), "{excess}");

    // Setting external_gpu_mem_mb = 0 disables VRAM-threshold detection, while visible unleased PIDs still block.
    nc.external_gpu_mem_mb = Some(0);
    assert!(detect_nvidia_external_busy(&nc, &[], Some(80000), Some(97887), None, false).is_none());
    let unleased_pid = vec![ComputeApp {
        pid: 888,
        process_name: "python3".into(),
        memory_gb: 12.0,
        leased: false,
        attribution: "external/manual".into(),
    }];
    let pid_err =
        detect_nvidia_external_busy(&nc, &unleased_pid, Some(80000), Some(97887), None, false)
            .unwrap();
    assert!(pid_err.contains("GPU 1") && pid_err.contains("pid 888"));

    // Remote live preflight parser enforces cross-user VRAM threshold even when @@APPS@@ is empty.
    nc.external_gpu_mem_mb = Some(2000);
    let remote_stdout = "NVIDIA Card, 45, 62, 180.0, 50000, 97887\n@@APPS@@\n";
    let err = evaluate_remote_nvidia_preflight(&nc, remote_stdout, &[], None, false).unwrap_err();
    assert!(err.contains("GPU 1") && err.contains("52.4 GB"), "{err}");
    let remote_idle = "NVIDIA Card, 0, 38, 12.0, 1, 97887\n@@APPS@@\n";
    assert!(evaluate_remote_nvidia_preflight(&nc, remote_idle, &[], None, false).is_ok());
    let unified = "Unified, 0, 38, 12.0, [N/A], [N/A]\n@@APPS@@\n";
    assert!(evaluate_remote_nvidia_preflight(&nc, unified, &[], None, false).is_ok());
    for partial in [
        "",
        "@@APPS@@",
        "GPU, 0, 38, 12, 0, 100",
        "GPU, 0, 38, 12, [N/A], 100\n@@APPS@@",
    ] {
        assert!(evaluate_remote_nvidia_preflight(&nc, partial, &[], None, false).is_err());
    }
}

#[test]
fn status_deduplicates_shared_host_ram_and_renders_vram_columns() {
    let mk = |name: &str, short: &str, idx: u32, vram_used: f64, util: f64| NodeSnapshot {
        name: name.into(),
        lock_target: name.into(),
        short_name: Some(short.into()),
        role: format!("GPU #{idx}"),
        reachable: true,
        ram_total_gb: Some(120.26),
        ram_used_gb: Some(10.08),
        ram_available_gb: Some(110.18),
        gpu_util_pct: Some(util),
        gpu_temp_c: Some(48.0),
        gpu_power_w: Some(70.0),
        gpu_vram_used_gb: Some(vram_used),
        gpu_vram_total_gb: Some(102.64),
        gpu_index: Some(idx),
        host_group: Some("local".into()),
        cpu: None,
        metal_alloc_gb: None,
        compute_apps: vec![],
        external_manual_busy: false,
        external_manual_reason: None,
        active_lease: None,
        notes: vec![],
    };
    let state = KeelState {
        timestamp_utc: "2026-12-03T06:00:00Z".into(),
        timestamp_epoch: 1_796_277_600,
        pause_windows: HashMap::new(),
        pause_window_until: HashMap::new(),
        thermal: HashMap::new(),
        nodes: vec![
            mk("gpu0", "GPU0", 0, 21.39, 0.0),
            mk("gpu1", "GPU1", 1, 15.36, 34.0),
        ],
        services: vec![],
        queue_total: 0,
        worth_it_24h: WorthItSummary::default(),
    };
    let compact = format_status_compact(&state);
    let wide = format_status_wide(&state);
    // Shared host RAM must NOT be doubled (110.2 / 120.3 GB, not 220.4 / 240.5 GB).
    assert!(compact.contains("110.2/120.3 GB free"), "{compact}");
    assert!(wide.contains("110.2 / 120.3 GB"), "{wide}");
    assert!(
        compact.contains("GPU0") && compact.contains("GPU1"),
        "{compact}"
    );
    assert!(wide.contains("gpu0") && wide.contains("gpu1"), "{wide}");
    assert!(wide.contains("VRAM (USED/TOTAL)"), "{wide}");
    assert!(
        wide.contains("21.4/102.6 GB") && wide.contains("15.4/102.6 GB"),
        "{wide}"
    );
    assert!(!compact.contains("GiB") && !wide.contains("GiB"));
}

/// End-to-end binary test using a fake `nvidia-smi` on PATH to prove:
/// 1) `keel status` / `--wide` / `--json` render BOTH `gpu0` and `gpu1` on a single multi-GPU host,
/// 2) `gpu0` busy with an unleased PID does NOT block `keel run --node gpu1 --gpu exclusive`,
/// 3) hidden cross-user VRAM on `gpu1` (empty compute-apps) blocks `gpu1` while `gpu0` runs cleanly,
/// 4) broken/missing `gpu_index` fails closed.
#[test]
fn multigpu_single_host_end_to_end_status_isolation_and_cross_user_preflight() {
    let dir = TempDir::new().unwrap();
    let fake_bin = dir.path().join("bin");
    fs::create_dir_all(&fake_bin).unwrap();
    let mode_file = dir.path().join("scenario.txt");

    let fake_nvsmi = fake_bin.join("nvidia-smi");
    let script = format!(
        r#"#!/bin/sh
mode=$(cat "{mode}")
idx="all"
query=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    -i) idx="$2"; shift 2 ;;
    --query-gpu=*) query="gpu"; shift ;;
    --query-compute-apps=*) query="apps"; shift ;;
    *) shift ;;
  esac
done
if [ "$idx" = "99" ]; then
  echo "No devices were found" >&2
  exit 1
fi
if [ "$mode" = "gpu0_pid_gpu1_idle" ]; then
  if [ "$query" = "gpu" ]; then
    case "$idx" in
      0) echo "NVIDIA Card0, 42, 61.0, 210.5, 20395, 97887" ;;
      1) echo "NVIDIA Card1, 0, 39.5, 11.2, 1, 97887" ;;
      *) echo "NVIDIA Card0, 42, 61.0, 210.5, 20395, 97887"; echo "NVIDIA Card1, 0, 39.5, 11.2, 1, 97887" ;;
    esac
  else
    case "$idx" in
      0) echo "513842, /usr/bin/python3, 20386" ;;
      1) ;;
      *) echo "513842, /usr/bin/python3, 20386" ;;
    esac
  fi
elif [ "$mode" = "gpu0_idle_gpu1_hidden_vram" ]; then
  if [ "$query" = "gpu" ]; then
    case "$idx" in
      0) echo "NVIDIA Card0, 0, 38.0, 10.5, 1, 97887" ;;
      1) echo "NVIDIA Card1, 68, 64.2, 245.0, 55000, 97887" ;;
      *) echo "NVIDIA Card0, 0, 38.0, 10.5, 1, 97887"; echo "NVIDIA Card1, 68, 64.2, 245.0, 55000, 97887" ;;
    esac
  else
    # Simulate Linux hidepid=invisible: another user's PIDs are hidden completely.
    true
  fi
elif [ "$mode" = "apps_query_fails" ]; then
  if [ "$query" = "gpu" ]; then
    echo "NVIDIA Card0, 0, 38.0, 10.5, 1, 97887"
  else
    echo "NVML query-compute-apps failed" >&2
    exit 1
  fi
elif [ "$mode" = "both_idle" ]; then
  if [ "$query" = "gpu" ]; then
    echo "NVIDIA Card, 0, 38.0, 10.5, 1, 97887"
  fi
fi
"#,
        mode = mode_file.display()
    );
    fs::write(&fake_nvsmi, script).unwrap();
    fs::set_permissions(&fake_nvsmi, fs::Permissions::from_mode(0o755)).unwrap();

    let cfg_path = dir.path().join("keel.toml");
    let toml_body = format!(
        r#"
state_dir = "{state}"
lock_dir = "{locks}"

[groups]
all-gpus = ["gpu0", "gpu1"]

[[nodes]]
name = "gpu0"
lock_target = "gpu0"
short_name = "GPU0"
kind = "linux-nvidia"
role = "Card #0"
gpu_index = 0

[[nodes]]
name = "gpu1"
lock_target = "gpu1"
short_name = "GPU1"
kind = "linux-nvidia"
role = "Card #1"
gpu_index = 1
"#,
        state = dir.path().join("state").display(),
        locks = dir.path().join("locks").display(),
    );
    fs::write(&cfg_path, toml_body).unwrap();

    let path_env = format!(
        "{}:{}",
        fake_bin.display(),
        std::env::var("PATH").unwrap_or_else(|_| "/usr/bin:/bin".into())
    );
    let keel_bin = env!("CARGO_BIN_EXE_keel");

    // --- Scenario A: GPU 0 has unleased CUDA PID; GPU 1 is idle ---
    fs::write(&mode_file, "gpu0_pid_gpu1_idle").unwrap();

    let st_wide = Command::new(keel_bin)
        .env("PATH", &path_env)
        .args(["--config", cfg_path.to_str().unwrap(), "status", "--wide"])
        .output()
        .unwrap();
    assert!(st_wide.status.success(), "{st_wide:?}");
    let wide_txt = String::from_utf8_lossy(&st_wide.stdout);
    assert!(wide_txt.contains("gpu0"), "missing gpu0:\n{wide_txt}");
    assert!(wide_txt.contains("gpu1"), "missing gpu1:\n{wide_txt}");
    assert!(
        wide_txt.contains("21.4/102.6 GB") && wide_txt.contains("0.0/102.6 GB"),
        "expected independent per-GPU VRAM:\n{wide_txt}"
    );

    let st_json = Command::new(keel_bin)
        .env("PATH", &path_env)
        .args(["--config", cfg_path.to_str().unwrap(), "status", "--json"])
        .output()
        .unwrap();
    assert!(st_json.status.success());
    let parsed: KeelState = serde_json::from_slice(&st_json.stdout).unwrap();
    assert_eq!(parsed.nodes.len(), 2);
    assert_eq!(parsed.nodes[0].name, "gpu0");
    assert!(parsed.nodes[0].external_manual_busy);
    assert_eq!(parsed.nodes[1].name, "gpu1");
    assert!(!parsed.nodes[1].external_manual_busy);

    // GPU 1 exclusive run SUCCEEDS immediately despite GPU 0 being busy,
    // and binds CUDA_VISIBLE_DEVICES=1 even if caller env had a stale CUDA_VISIBLE_DEVICES=0!
    let run_gpu1 = Command::new(keel_bin)
        .env("PATH", &path_env)
        .env("CUDA_VISIBLE_DEVICES", "0")
        .args([
            "--config",
            cfg_path.to_str().unwrap(),
            "run",
            "--node",
            "gpu1",
            "--gpu",
            "exclusive",
            "--timeout",
            "3s",
            "--",
            "/bin/sh",
            "-c",
            "printf 'GPU1_OK:%s\n' \"$CUDA_VISIBLE_DEVICES\"",
        ])
        .output()
        .unwrap();
    assert!(
        run_gpu1.status.success(),
        "gpu1 must not be blocked by gpu0: stderr={}",
        String::from_utf8_lossy(&run_gpu1.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run_gpu1.stdout).trim(),
        "GPU1_OK:1"
    );

    // GPU 0 exclusive run BLOCKS on GPU 0's unleased PID.
    let run_gpu0_blocked = Command::new(keel_bin)
        .env("PATH", &path_env)
        .args([
            "--config",
            cfg_path.to_str().unwrap(),
            "run",
            "--node",
            "gpu0",
            "--gpu",
            "exclusive",
            "--timeout",
            "1s",
            "--",
            "/bin/echo",
            "SHOULD_NOT_RUN",
        ])
        .output()
        .unwrap();
    assert_eq!(run_gpu0_blocked.status.code(), Some(124));
    let err0 = String::from_utf8_lossy(&run_gpu0_blocked.stderr);
    assert!(
        err0.contains("external/manual") && err0.contains("GPU 0"),
        "{err0}"
    );

    // --- Scenario B: GPU 0 idle; GPU 1 has hidden cross-user VRAM (0 visible PIDs) ---
    fs::write(&mode_file, "gpu0_idle_gpu1_hidden_vram").unwrap();

    let run_gpu0_ok = Command::new(keel_bin)
        .env("PATH", &path_env)
        .args([
            "--config",
            cfg_path.to_str().unwrap(),
            "run",
            "--node",
            "gpu0",
            "--gpu",
            "exclusive",
            "--timeout",
            "3s",
            "--",
            "/bin/echo",
            "GPU0_OK",
        ])
        .output()
        .unwrap();
    assert!(
        run_gpu0_ok.status.success(),
        "gpu0 must not be blocked by gpu1 cross-user VRAM: stderr={}",
        String::from_utf8_lossy(&run_gpu0_ok.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run_gpu0_ok.stdout).trim(),
        "GPU0_OK"
    );

    let run_gpu1_blocked = Command::new(keel_bin)
        .env("PATH", &path_env)
        .args([
            "--config",
            cfg_path.to_str().unwrap(),
            "run",
            "--node",
            "gpu1",
            "--gpu",
            "exclusive",
            "--timeout",
            "1s",
            "--",
            "/bin/echo",
            "SHOULD_NOT_RUN",
        ])
        .output()
        .unwrap();
    assert_eq!(run_gpu1_blocked.status.code(), Some(124));
    let err1 = String::from_utf8_lossy(&run_gpu1_blocked.stderr);
    assert!(
        err1.contains("external/manual GPU 1 VRAM in use")
            && err1.contains("57.7 GB")
            && err1.contains("102.6 GB"),
        "expected clear cross-user VRAM refusal: {err1}"
    );

    // --- Scenario D: stale fresh state.json saying gpu1 is idle CANNOT bypass live post-lock preflight ---
    fs::create_dir_all(dir.path().join("state")).unwrap();
    let stale_idle_state = KeelState {
        timestamp_utc: chrono::Utc::now().to_rfc3339(),
        timestamp_epoch: chrono::Utc::now().timestamp(),
        pause_windows: HashMap::new(),
        pause_window_until: HashMap::new(),
        thermal: HashMap::new(),
        nodes: vec![
            NodeSnapshot {
                name: "gpu0".into(),
                lock_target: "gpu0".into(),
                reachable: true,
                gpu_util_pct: Some(0.0),
                gpu_index: Some(0),
                ..NodeSnapshot::default()
            },
            NodeSnapshot {
                name: "gpu1".into(),
                lock_target: "gpu1".into(),
                reachable: true,
                gpu_util_pct: Some(0.0),
                gpu_index: Some(1),
                ..NodeSnapshot::default()
            },
        ],
        services: vec![],
        queue_total: 0,
        worth_it_24h: WorthItSummary::default(),
    };
    fs::write(
        dir.path().join("state/state.json"),
        serde_json::to_string(&stale_idle_state).unwrap(),
    )
    .unwrap();
    fs::write(&mode_file, "gpu0_idle_gpu1_hidden_vram").unwrap();
    let run_stale = Command::new(keel_bin)
        .env("PATH", &path_env)
        .args([
            "--config",
            cfg_path.to_str().unwrap(),
            "run",
            "--node",
            "gpu1",
            "--gpu",
            "exclusive",
            "--timeout",
            "1s",
            "--",
            "/bin/echo",
            "SHOULD_NOT_RUN",
        ])
        .output()
        .unwrap();
    assert_eq!(run_stale.status.code(), Some(124));
    assert!(
        String::from_utf8_lossy(&run_stale.stderr).contains("external/manual GPU 1 VRAM in use"),
        "{}",
        String::from_utf8_lossy(&run_stale.stderr)
    );
    let _ = fs::remove_file(dir.path().join("state/state.json"));

    // --- Scenario E: gang run binds CUDA_VISIBLE_DEVICES=0,1 ---
    fs::write(&mode_file, "both_idle").unwrap();
    let run_gang = Command::new(keel_bin)
        .env("PATH", &path_env)
        .args([
            "--config",
            cfg_path.to_str().unwrap(),
            "run",
            "--gang",
            "all-gpus",
            "--gpu",
            "exclusive",
            "--timeout",
            "3s",
            "--",
            "/bin/sh",
            "-c",
            "printf 'GANG:%s\n' \"$CUDA_VISIBLE_DEVICES\"",
        ])
        .output()
        .unwrap();
    assert!(run_gang.status.success());
    assert_eq!(String::from_utf8_lossy(&run_gang.stdout).trim(), "GANG:0,1");

    // --- Scenario F: failed compute-apps query fails closed even if GPU telemetry succeeded ---
    fs::write(&mode_file, "apps_query_fails").unwrap();
    // Exercise the collector's remote shell fragment locally: a failed
    // process query must not look like a healthy GPU with zero apps.
    let probe = Command::new("/bin/sh")
        .arg("-c")
        .arg(linux_nvidia_remote_probe_cmd(Some("0")))
        .env("PATH", format!("{}:/usr/bin:/bin", fake_bin.display()))
        .output()
        .unwrap();
    let raw = String::from_utf8(probe.stdout).unwrap();
    let (gpu, _) = raw.split_once("@@APPS@@").unwrap();
    assert!(gpu.trim().is_empty());
    let run_apps_fail = Command::new(keel_bin)
        .env("PATH", &path_env)
        .args([
            "--config",
            cfg_path.to_str().unwrap(),
            "run",
            "--node",
            "gpu0",
            "--gpu",
            "exclusive",
            "--timeout",
            "1s",
            "--",
            "/bin/echo",
            "SHOULD_NOT_RUN",
        ])
        .output()
        .unwrap();
    assert_eq!(run_apps_fail.status.code(), Some(124));
    assert!(
        String::from_utf8_lossy(&run_apps_fail.stderr).contains("unreachable"),
        "{}",
        String::from_utf8_lossy(&run_apps_fail.stderr)
    );

    // --- Scenario C: invalid gpu_index fails closed as unreachable ---
    let bad_cfg_path = dir.path().join("bad-gpu.toml");
    fs::write(
        &bad_cfg_path,
        format!(
            "state_dir = \"{}\"\nlock_dir = \"{}\"\n[[nodes]]\nname = \"gpu99\"\nlock_target = \"gpu99\"\nkind = \"linux-nvidia\"\ngpu_index = 99\n",
            dir.path().join("state2").display(),
            dir.path().join("locks2").display()
        ),
    )
    .unwrap();
    let run_bad = Command::new(keel_bin)
        .env("PATH", &path_env)
        .args([
            "--config",
            bad_cfg_path.to_str().unwrap(),
            "run",
            "--node",
            "gpu99",
            "--gpu",
            "exclusive",
            "--timeout",
            "1s",
            "--",
            "/bin/echo",
            "SHOULD_NOT_RUN",
        ])
        .output()
        .unwrap();
    assert_eq!(run_bad.status.code(), Some(124));
    assert!(
        String::from_utf8_lossy(&run_bad.stderr).contains("unreachable"),
        "{}",
        String::from_utf8_lossy(&run_bad.stderr)
    );
}
