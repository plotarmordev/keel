use chrono::Utc;
use http_body_util::{BodyExt, Full};
use hyper::body::Bytes;
use hyper::{Method, Request, StatusCode};
use hyper_util::client::legacy::Client;
use hyper_util::rt::TokioExecutor;
use keel::config::{KeelConfig, Priority};
use keel::gateway::{
    ActiveSlotInfo, CallerTotals, GatewayStats, GatewayTotals, LatencyPercentiles, PriorityCounts,
};
use keel::jobs::{JobRecord, JobState, JobStore, RECORD_VERSION};
use keel::queue::GpuMode;
use keel::status::render_dashboard_html;
use keel::telemetry::{
    open_keel_db, ActiveLeaseSummary, ComputeApp, KeelState, ModelServiceSnapshot, NodeSnapshot,
    WorthItNodeScore, WorthItSummary,
};
use keel::web::{parse_bind_addr, start_web_server, WebHistoryResponse, WebStateResponse};
use rusqlite::params;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::sync::Arc;
use tempfile::TempDir;

fn make_test_state(now: i64, caller_label: &str) -> KeelState {
    let mut by_caller = HashMap::new();
    by_caller.insert(
        caller_label.to_string(),
        CallerTotals {
            requests: 12,
            active: 1,
            avg_ttft_ms: 420.5,
        },
    );
    by_caller.insert(
        "secret-agent/42".to_string(),
        CallerTotals {
            requests: 7,
            active: 0,
            avg_ttft_ms: 310.0,
        },
    );

    let mut pause_windows = HashMap::new();
    pause_windows.insert(
        "/var/lib/private/internal-window.json".to_string(),
        "closed".to_string(),
    );

    KeelState {
        timestamp_utc: "2026-11-27T05:00:00Z".to_string(),
        timestamp_epoch: now,
        pause_windows,
        pause_window_until: HashMap::new(),
        thermal: HashMap::new(),
        nodes: vec![
            NodeSnapshot {
                name: "box-alpha".to_string(),
                lock_target: "box-alpha".to_string(),
                short_name: Some("ALP".to_string()),
                role: "Workstation".to_string(),
                reachable: true,
                ram_total_gb: Some(128.0),
                ram_used_gb: Some(48.5),
                ram_available_gb: Some(79.5),
                gpu_util_pct: Some(22.0),
                gpu_temp_c: Some(54.0),
                gpu_power_w: Some(45.2),
                gpu_vram_used_gb: None,
                gpu_vram_total_gb: None,
                gpu_index: None,
                host_group: None,
                cpu: None,
                metal_alloc_gb: None,
                compute_apps: vec![ComputeApp {
                    pid: 1234,
                    process_name: "llama-server".to_string(),
                    memory_gb: 32.0,
                    leased: true,
                    attribution: "resident/service".to_string(),
                }],
                external_manual_busy: false,
                external_manual_reason: None,
                active_lease: Some(ActiveLeaseSummary {
                    target: "box-alpha".to_string(),
                    owner: "secret-agent/worker".to_string(),
                    source: "flock".to_string(),
                    gpu_mode: GpuMode::Shared,
                    ram_gb: 24.0,
                    pid: Some(4321),
                    child_pid: Some(4322),
                    active_pids: vec![4321, 4322],
                    lease_id: Some("keel-0123456789abcdef".to_string()),
                    cmd_hint: Some("python3 /secret/path/train.py --token=SUPERSECRET".to_string()),
                    waiting_tickets: 1,
                }),
                notes: vec![],
            },
            NodeSnapshot {
                name: "box-beta".to_string(),
                lock_target: "box-beta".to_string(),
                short_name: Some("BET".to_string()),
                role: "GPU Node".to_string(),
                reachable: true,
                ram_total_gb: Some(128.0),
                ram_used_gb: Some(120.5),
                ram_available_gb: Some(7.5),
                gpu_util_pct: Some(88.0),
                gpu_temp_c: Some(71.0),
                gpu_power_w: Some(285.0),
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
        services: vec![ModelServiceSnapshot {
            name: "main-llm".to_string(),
            node: "box-alpha".to_string(),
            port: 8888,
            healthy: true,
            model_id: Some("example/model-70b".to_string()),
            max_batch_size: Some(4),
            running: 1,
            waiting: 0,
            decode_tok_s: 38.4,
            prefill_tok_s: 512.0,
            prompt_tokens_total: Some(100_000),
            cached_tokens_total: Some(82_000),
            generation_tokens_total: Some(12_000),
            cache_hit_pct: Some(82.0),
            memory_active_gb: Some(64.0),
            gateway_stats: Some(GatewayStats {
                gateway_name: "main-gateway".to_string(),
                upstream: "http://10.99.88.77:18080/internal-secret".to_string(),
                uptime_secs: 3600,
                max_in_flight: 4,
                p0_reserved_lanes: 1,
                effective_p2_cap: 2,
                active_total: 1,
                active_by_priority: PriorityCounts {
                    p0: 1,
                    p1: 0,
                    p2: 0,
                },
                active_large_prefills: 0,
                queued_total: 0,
                queued_by_priority: PriorityCounts::default(),
                active_callers: vec![ActiveSlotInfo {
                    caller: caller_label.to_string(),
                    priority: Priority::P0,
                    elapsed_ms: 840,
                    large_prefill: false,
                }],
                totals: GatewayTotals {
                    requests_total: 19,
                    completed_ok: 18,
                    errors_5xx: 0,
                    upstream_errors: 0,
                    rejected_429: 0,
                    rejected_503: 0,
                    wait_timeouts: 0,
                    disconnects_while_queued: 0,
                    disconnects_mid_stream: 0,
                    bytes_out_total: 123_456,
                    by_caller,
                },
                ttft_ms: LatencyPercentiles {
                    p50: 410.0,
                    p95: 1280.0,
                    samples: 18,
                },
                wait_ms: LatencyPercentiles {
                    p50: 0.0,
                    p95: 0.0,
                    samples: 18,
                },
                last_p0_activity_secs_ago: Some(2),
            }),
        }],
        queue_total: 1,
        worth_it_24h: WorthItSummary {
            window_hours: 24.0,
            coverage_hours: 24.0,
            tokens_24h: 171_400,
            cache_hit_pct_24h: Some(82.0),
            total_idle_ram_gb_hours_24h: 120.5,
            tokens_per_kwh: Some(450_000.0),
            by_node: vec![WorthItNodeScore {
                node: "box-alpha".to_string(),
                useful_pct_24h: 44.5,
                idle_ram_gb_hours_24h: 60.0,
                avg_power_w_24h: Some(45.0),
                coverage_hours: 24.0,
                samples_24h: 5760,
            }],
        },
    }
}

fn make_test_cfg(dir: &TempDir) -> KeelConfig {
    let state_dir = dir.path().join("state");
    let lock_dir = dir.path().join("locks");
    fs::create_dir_all(&state_dir).unwrap();
    fs::create_dir_all(&lock_dir).unwrap();
    let mut cfg = KeelConfig {
        state_dir,
        lock_dir,
        private_caller_patterns: vec!["secret-agent".to_string()],
        ..KeelConfig::default()
    };
    cfg.normalize().unwrap();
    cfg
}

fn assert_security_headers(headers: &hyper::HeaderMap) {
    let csp = headers
        .get("content-security-policy")
        .and_then(|v| v.to_str().ok())
        .expect("missing CSP header");
    assert!(csp.contains("default-src 'none'"));
    assert!(csp.contains("frame-ancestors 'none'"));
    assert!(csp.contains("connect-src 'self'"));
    assert_eq!(
        headers
            .get("x-content-type-options")
            .and_then(|v| v.to_str().ok()),
        Some("nosniff")
    );
    assert_eq!(
        headers.get("x-frame-options").and_then(|v| v.to_str().ok()),
        Some("DENY")
    );
    assert_eq!(
        headers.get("referrer-policy").and_then(|v| v.to_str().ok()),
        Some("no-referrer")
    );
}

#[tokio::test]
async fn web_get_root_head_and_health_with_security_headers_and_zero_external_urls() {
    let dir = TempDir::new().unwrap();
    let cfg = make_test_cfg(&dir);
    let srv = start_web_server(Arc::new(cfg), "127.0.0.1:0", false)
        .await
        .unwrap();
    let addr = srv.bound_addr;
    let client = Client::builder(TokioExecutor::new()).build_http::<Full<Bytes>>();

    let resp = client
        .request(
            Request::builder()
                .method(Method::GET)
                .uri(format!("http://{addr}/"))
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_security_headers(resp.headers());
    assert!(resp
        .headers()
        .get("content-type")
        .unwrap()
        .to_str()
        .unwrap()
        .contains("text/html"));
    let html_bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let html = String::from_utf8(html_bytes.to_vec()).unwrap();
    assert!(html.contains("KEEL"));
    assert!(
        !html.contains("http://"),
        "HTML must not reference external http:// URLs"
    );
    assert!(
        !html.contains("https://"),
        "HTML must not reference external https:// URLs"
    );
    assert!(!html.contains("innerHTML"), "HTML must never use innerHTML");
    assert!(!html.contains("GiB") && !html.contains("MiB") && !html.contains("TiB"));

    let head_resp = client
        .request(
            Request::builder()
                .method(Method::HEAD)
                .uri(format!("http://{addr}/"))
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(head_resp.status(), StatusCode::OK);
    assert_security_headers(head_resp.headers());
    assert!(head_resp
        .into_body()
        .collect()
        .await
        .unwrap()
        .to_bytes()
        .is_empty());

    let h_resp = client
        .request(
            Request::builder()
                .method(Method::GET)
                .uri(format!("http://{addr}/health"))
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(h_resp.status(), StatusCode::OK);
    assert_security_headers(h_resp.headers());
    let h_body = h_resp.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(h_body.as_ref(), br#"{"status":"ok"}"#);

    srv.shutdown().await;
}

#[tokio::test]
async fn web_api_state_sanitizes_private_fields_and_sets_no_store() {
    let dir = TempDir::new().unwrap();
    let cfg = make_test_cfg(&dir);
    let now = Utc::now().timestamp();
    let state = make_test_state(now, "interactive-user");
    fs::write(
        cfg.state_json_path(),
        serde_json::to_string_pretty(&state).unwrap(),
    )
    .unwrap();
    fs::write(
        cfg.state_dir.join("disks.json"),
        r#"[{"label":"Primary SSD","used_gb":420.5,"total_gb":2000.0,"free_gb":1579.5}]"#,
    )
    .unwrap();

    let srv = start_web_server(Arc::new(cfg), "127.0.0.1:0", false)
        .await
        .unwrap();
    let addr = srv.bound_addr;
    let client = Client::builder(TokioExecutor::new()).build_http::<Full<Bytes>>();

    let st_resp = client
        .request(
            Request::builder()
                .method(Method::GET)
                .uri(format!("http://{addr}/api/state"))
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(st_resp.status(), StatusCode::OK);
    assert_security_headers(st_resp.headers());
    assert_eq!(
        st_resp
            .headers()
            .get("cache-control")
            .and_then(|v| v.to_str().ok()),
        Some("no-store")
    );
    let st_bytes = st_resp.into_body().collect().await.unwrap().to_bytes();
    let st_str = String::from_utf8(st_bytes.to_vec()).unwrap();
    assert!(
        !st_str.contains("SUPERSECRET") && !st_str.contains("/secret/path"),
        "cmd_hint must not leak into /api/state"
    );
    assert!(
        !st_str.contains("10.99.88.77") && !st_str.contains("internal-secret"),
        "upstream URL must not leak into /api/state"
    );
    assert!(
        !st_str.contains("internal-window.json"),
        "pause window file path must not leak into /api/state"
    );
    assert!(
        st_str.contains("secret-agent (private)"),
        "private caller patterns must be masked"
    );

    let parsed: WebStateResponse = serde_json::from_str(&st_str).unwrap();
    assert_eq!(parsed.nodes.len(), 2);
    assert_eq!(parsed.services.len(), 1);
    assert_eq!(parsed.pause_window, "closed");
    assert_eq!(parsed.disks.len(), 1);
    assert_eq!(parsed.disks[0].label, "Primary SSD");

    srv.shutdown().await;
}

#[tokio::test]
async fn web_api_history_downsamples_compactly_and_clamps_hours() {
    let dir = TempDir::new().unwrap();
    let cfg = make_test_cfg(&dir);
    let now = Utc::now().timestamp();
    let db_path = cfg.db_path();
    {
        let conn = open_keel_db(&db_path, None).unwrap();
        let start = now - 24 * 3600;
        let step = (24 * 3600) / 500;
        for i in 0..500 {
            let ts = start + i * step;
            conn.execute(
                "INSERT INTO telemetry_samples (ts_epoch,node,ram_used_gb,ram_avail_gb,ram_total_gb,gpu_util_pct,gpu_power_w,gpu_temp_c,active_requests,queued_requests,active_lease,external_busy,idle_model_ram_gb) \
                 VALUES (?1,'box-alpha',?2,?3,128.0,?4,?5,?6,1,0,0,0,0.0)",
                params![
                    ts,
                    40.0 + (i % 20) as f64,
                    88.0 - (i % 20) as f64,
                    (i % 100) as f64,
                    50.0 + (i % 30) as f64,
                    52.0 + (i % 15) as f64
                ],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO telemetry_samples (ts_epoch,node,ram_used_gb,ram_avail_gb,ram_total_gb,gpu_util_pct,gpu_power_w,gpu_temp_c,active_requests,queued_requests,active_lease,external_busy,idle_model_ram_gb) \
                 VALUES (?1,'box-beta',118.0,10.0,128.0,?2,NULL,NULL,0,0,0,0,0.0)",
                params![ts, ((i * 3) % 100) as f64],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO service_counters (ts_epoch,service,healthy,gen_tokens_total,prompt_tokens_total,cached_tokens_total) \
                 VALUES (?1,'main-llm',1,?2,?3,?4)",
                params![ts, i * 200, i * 1000, i * 800],
            )
            .unwrap();
        }
    }

    let srv = start_web_server(Arc::new(cfg), "127.0.0.1:0", false)
        .await
        .unwrap();
    let addr = srv.bound_addr;
    let client = Client::builder(TokioExecutor::new()).build_http::<Full<Bytes>>();

    let hist_resp = client
        .request(
            Request::builder()
                .method(Method::GET)
                .uri(format!("http://{addr}/api/history?hours=24"))
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(hist_resp.status(), StatusCode::OK);
    assert_security_headers(hist_resp.headers());
    assert_eq!(
        hist_resp
            .headers()
            .get("cache-control")
            .and_then(|v| v.to_str().ok()),
        Some("no-store")
    );
    let hist_bytes = hist_resp.into_body().collect().await.unwrap().to_bytes();
    assert!(
        hist_bytes.len() < 15_000,
        "history payload should stay <15 KB, got {} bytes",
        hist_bytes.len()
    );
    let hist: WebHistoryResponse = serde_json::from_slice(&hist_bytes).unwrap();
    assert_eq!(hist.hours, 24);
    let alpha = hist.nodes.get("box-alpha").expect("box-alpha history");
    assert!(alpha.t.len() >= 10 && alpha.t.len() <= 120);
    assert!(alpha.watts.is_some());
    let beta = hist.nodes.get("box-beta").expect("box-beta history");
    assert!(
        beta.watts.is_none(),
        "all-null watts array should be omitted"
    );
    let svc_hist = hist.services.get("main-llm").expect("main-llm history");
    assert!(!svc_hist.t.is_empty() && svc_hist.t.len() <= 120);

    for (query, expected_hours) in [
        ("hours=999999", 168),
        ("hours=0", 1),
        ("hours=-50", 1),
        ("hours=notanumber", 24),
    ] {
        let r = client
            .request(
                Request::builder()
                    .method(Method::GET)
                    .uri(format!("http://{addr}/api/history?{query}"))
                    .body(Full::new(Bytes::new()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r.status(), StatusCode::OK);
        let b = r.into_body().collect().await.unwrap().to_bytes();
        let h: WebHistoryResponse = serde_json::from_slice(&b).unwrap();
        assert_eq!(h.hours, expected_hours, "query={query}");
    }

    srv.shutdown().await;
}

#[tokio::test]
async fn web_strictly_read_only_rejects_write_methods_with_405() {
    let dir = TempDir::new().unwrap();
    let cfg = make_test_cfg(&dir);
    let srv = start_web_server(Arc::new(cfg), "127.0.0.1:0", false)
        .await
        .unwrap();
    let addr = srv.bound_addr;
    let client = Client::builder(TokioExecutor::new()).build_http::<Full<Bytes>>();

    for (method, path) in [
        (Method::POST, "/"),
        (Method::DELETE, "/api/state"),
        (Method::PUT, "/health"),
        (Method::PATCH, "/api/history"),
    ] {
        let r = client
            .request(
                Request::builder()
                    .method(method.clone())
                    .uri(format!("http://{addr}{path}"))
                    .body(Full::new(Bytes::new()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            r.status(),
            StatusCode::METHOD_NOT_ALLOWED,
            "expected 405 for {method} {path}"
        );
        assert_security_headers(r.headers());
        assert_eq!(
            r.headers().get("allow").and_then(|v| v.to_str().ok()),
            Some("GET, HEAD")
        );
        let _ = r.into_body().collect().await;
    }

    srv.shutdown().await;
}

#[test]
fn web_refuses_non_loopback_bind_unless_explicitly_allowed() {
    assert!(parse_bind_addr("127.0.0.1:18910", false).is_ok());
    assert!(parse_bind_addr("localhost:18910", false).is_ok());
    assert!(parse_bind_addr("[::1]:18910", false).is_ok());
    assert!(parse_bind_addr("0.0.0.0:18910", false).is_err());
    assert!(parse_bind_addr("192.0.2.10:18910", false).is_err());
    assert!(parse_bind_addr("0.0.0.0:18910", true).is_ok());
}

#[test]
fn web_static_dashboard_escapes_malicious_xss_caller_labels() {
    let now = Utc::now().timestamp();
    let state = make_test_state(now, "</script><script>alert(1)</script>");
    let static_html = render_dashboard_html(&state);
    assert!(
        !static_html.contains("<script>alert(1)</script>"),
        "malicious script tag must be escaped in static bootstrap JSON"
    );
    assert!(
        !static_html.contains("</script><script>"),
        "closing script breakout must be escaped"
    );
    assert!(static_html.contains("box-alpha") && static_html.contains("box-beta"));
    assert!(!static_html.contains("innerHTML"));
}

async fn get_text(addr: std::net::SocketAddr, path: &str) -> String {
    let client = Client::builder(TokioExecutor::new()).build_http::<Full<Bytes>>();
    let resp = client
        .request(
            Request::builder()
                .method(Method::GET)
                .uri(format!("http://{addr}{path}"))
                .body(Full::new(Bytes::new()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK, "GET {path}");
    assert_security_headers(resp.headers());
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    String::from_utf8(body.to_vec()).unwrap()
}

#[tokio::test]
async fn web_console_is_rendered_server_side_from_state_queue_and_history() {
    let dir = TempDir::new().unwrap();
    let cfg = make_test_cfg(&dir);
    let now = Utc::now().timestamp();
    let mut state = make_test_state(now, "<img src=x onerror=alert(1)>");
    let window_file = state.pause_windows.keys().next().unwrap().clone();
    state
        .pause_windows
        .insert(window_file.clone(), "open".into());
    state.pause_window_until.insert(window_file, now + 900);
    fs::write(
        cfg.state_json_path(),
        serde_json::to_string(&state).unwrap(),
    )
    .unwrap();
    {
        let conn = open_keel_db(&cfg.db_path(), None).unwrap();
        for i in 0..48i64 {
            conn.execute(
                "INSERT INTO telemetry_samples (ts_epoch,node,ram_used_gb,ram_avail_gb,ram_total_gb,gpu_util_pct) \
                 VALUES (?1,'box-alpha',48.0,80.0,128.0,?2)",
                params![now - 6 * 3600 + i * 450, (i * 2) as f64],
            )
            .unwrap();
        }
    }
    // A durable queued job whose waiter is long gone must be shown, not silently dropped.
    let submitted = now - 600;
    JobStore::open(&cfg)
        .unwrap()
        .create(&JobRecord {
            version: RECORD_VERSION,
            lease_id: "keel-00000000000000d1".into(),
            state: JobState::Queued,
            targets: vec!["local".into()],
            auto_place: false,
            job_key_hash: None,
            owner: "night-batch".into(),
            notify_target: None,
            gpu_mode: GpuMode::Exclusive,
            ram_gb: 0.5,
            cpu: Default::default(),
            priority: Priority::P2,
            max_secs: 60,
            timeout_secs: 0,
            remote: false,
            interruptible: false,
            no_preflight: true,
            cmd: vec!["python3".into(), "--token=SUPERSECRET".into()],
            cwd: None,
            env: BTreeMap::new(),
            config_path: None,
            keel_bin: "/nonexistent/keel".into(),
            uid: unsafe { libc::getuid() },
            submitted_at: submitted,
            expires_at: None,
            attempt: 1,
            waiter_pid: 0,
            waiter_birth: String::new(),
            spawned_at: submitted,
            ticket_seq: None,
            ticket_created_at: None,
            child_pid: None,
            started_at: None,
            finished_at: None,
            exit_code: None,
            detail: None,
            updated_at: submitted,
        })
        .unwrap();

    let srv = start_web_server(Arc::new(cfg), "127.0.0.1:0", false)
        .await
        .unwrap();
    let html = get_text(srv.bound_addr, "/?hours=6").await;
    assert!(html.starts_with("<!DOCTYPE html>") && html.contains("Keel Fleet Console"));
    assert!(html.contains("box-alpha") && html.contains("box-beta"));
    assert!(html.contains(r#"<a href="?hours=6" class="on">6h</a>"#));
    // Machines: decimal GB, current owner, 6h history drawn inline.
    assert!(html.contains("79.5 GB") && html.contains("of 128.0 GB"));
    assert!(html.contains(r#"<span class="pill pill-blue">secret-agent (private)</span>"#));
    assert!(html.contains(r#"<span class="pill pill-green">free</span>"#));
    assert!(html.contains("GPU load, last 6h") && html.contains(r#"class="spark-gpu""#));
    // Pause window countdown, labelled without leaking the window file path.
    assert!(html.contains("Pause window is open"));
    assert!(html.contains(&format!(r#"data-until="{}""#, now + 900)));
    assert!(!html.contains("internal-window"));
    // Queue: the active lease from telemetry and the lost waiter from the durable record.
    assert!(html.contains("1 active · 1 waiting"));
    assert!(html
        .contains(r#"<span class="pill pill-rose">Restarting</span><strong>night-batch</strong>"#));
    assert!(html.contains("500 MB"));
    // Service health by port, with hostile and private text made safe.
    assert!(html.contains(r#"<span class="num">:8888</span> main-llm · up"#));
    assert!(html.contains("&lt;img src=x onerror=alert(1)&gt;") && !html.contains("<img"));
    for secret in [
        "SUPERSECRET",
        "/secret/path",
        "10.99.88.77",
        "secret-agent/",
    ] {
        assert!(!html.contains(secret), "{secret} leaked into the console");
    }
    for banned in ["http://", "https://", "GiB", "MiB", "innerHTML"] {
        assert!(!html.contains(banned), "{banned} found in the console");
    }

    let api: WebStateResponse =
        serde_json::from_str(&get_text(srv.bound_addr, "/api/state").await).unwrap();
    assert_eq!(api.pause_window_until_epoch, Some(now + 900));
    assert_eq!(api.nodes[1].owner, "free");
    let lost = api.queue.iter().find(|q| q.owner == "night-batch").unwrap();
    assert_eq!(lost.state, "orphaned");
    assert!((600..=660).contains(&lost.age_secs.unwrap()));

    srv.shutdown().await;
}
