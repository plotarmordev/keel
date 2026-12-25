use super::super::tests::{grant, request, test_policy};
use super::*;
#[test]
fn docker_cdi_fixed_before_untrusted_arguments() {
    let mut g = grant(request());
    let argv = vec![
        "python3".into(),
        "$(touch /tmp/evil); `id`".into(),
        "--privileged".into(),
        "--network=host".into(),
    ];
    let image = format!("sha256:{}", "a".repeat(64));
    let args = docker_args(&g, &image, &argv);
    let i = args.iter().position(|v| v == &image).unwrap();
    assert_eq!(&args[i + 1..], &argv[1..]);
    assert_eq!(args[i - 1], "python3");
    let prefix = &args[..i];
    for flag in [
        "--network=none",
        "--rm",
        "--pull=never",
        "--read-only",
        "--ipc=private",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--memory=8000000000",
        "--user=65534:65534",
        "--pids-limit=256",
        "--shm-size=512m",
        "NVIDIA_DRIVER_CAPABILITIES=compute,utility",
        "--env=CUDA_VISIBLE_DEVICES=0",
    ] {
        assert!(prefix.iter().any(|a| a == flag), "{flag}");
    }
    assert!(prefix
        .windows(2)
        .any(|a| a == ["--device", "nvidia.com/gpu=0"]));
    assert!(prefix.contains(&format!("--label=keel.guest.job={}", g.job.handle)));
    assert!(!prefix
        .iter()
        .any(|s| s.contains("privileged") || s.contains("network=host")));
    g.job.kind = Kind::Cpu;
    assert!(!docker_args(&g, &image, &argv)
        .iter()
        .any(|a| a.starts_with("--device") || a.contains("nvidia.com")));
}
#[test]
fn host_guard_uses_memavailable_not_free_or_cgroup() {
    for (sample, safe) in [
        ("MemFree: 1 kB\nMemAvailable: 16000000 kB\n", true),
        ("MemAvailable: 15999999 kB", false),
        ("MemFree: 50000000 kB", false),
        ("MemAvailable: 40000000 MB", false),
        ("MemAvailable: bad kB", false),
    ] {
        assert_eq!(
            above_floor(
                &format!("MemTotal: 64000000 kB\n{sample}"),
                Some(16_000_000)
            ),
            safe
        );
    }
}

#[test]
fn emergency_floor_tracks_capacity_and_fails_closed_on_corrupt_totals() {
    for total in [16_000_000, 32_000_000, 128_000_000, 275_000_000u64] {
        let safe = |free| {
            above_floor(
                &format!("MemTotal: {total} kB\nMemAvailable: {free} kB"),
                None,
            )
        };
        let boundary = total * 28 / 100;
        assert!(safe(boundary));
        assert!(!safe(boundary - 1));
        assert!(!safe(total + 1));
    }
    assert!(!above_floor("MemAvailable: 20000000 kB", None));
    assert!(!above_floor("MemTotal: 0 kB\nMemAvailable: 0 kB", None));
}

#[test]
fn transient_pressure_stop_survives_recovery_until_removal() {
    let stop = stop_reason(None, false, false, true);
    assert!(stop == Some(End::OomGuard));
    assert!(stop_reason(stop, true, false, true) == Some(End::OomGuard));
    assert!(stop_reason(None, true, false, true).is_none());
}
#[test]
fn indexed_vram_check_allows_unified_memory_but_not_partial_or_hidden_usage() {
    assert!(idle_memory("[N/A], [N/A]\n", 2000));
    assert!(idle_memory("2000, 48000", 2000));
    for sample in [
        "",
        "[N/A], 48000",
        "3000, 48000",
        "0,0",
        "0, 48000\n0,48000",
    ] {
        assert!(!idle_memory(sample, 2000));
    }
}
#[tokio::test]
async fn dirty_record_survives_wrong_recovery_and_guard_outcome_is_generation_scoped() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let g = grant(request());
    let other = grant(g.job.clone());
    save(
        &root.join(MARKER),
        &Dirty {
            grant: g.clone(),
            cid: Some("b".repeat(64)),
            runtime: None,
        },
    )
    .unwrap();
    let policy = test_policy();
    assert!(reconcile(root, &policy, Some(&other)).await.is_err());
    assert!(reconcile(root, &policy, None).await.is_err());
    assert!(root.join(MARKER).exists());
    save(&root.join("stop.json"), &(&g.generation, End::OomGuard)).unwrap();
    assert!(outcome(root, &g).unwrap() == Some(End::OomGuard));
    assert!(outcome(root, &other).unwrap().is_none());
}
