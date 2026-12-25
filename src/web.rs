use crate::config::{mask_caller_label, KeelConfig, Priority};
use crate::console::{node_owner, render_console, ConsoleView};
use crate::gateway::{LatencyPercentiles, PriorityCounts};
use crate::queue::{list_queue, GpuMode, QueueViewEntry};
use crate::telemetry::{KeelState, NodeSnapshot, WorthItSummary};
use chrono::Utc;
use http_body_util::Full;
use hyper::body::{Bytes, Incoming};
use hyper::header::{HeaderValue, ALLOW, CACHE_CONTROL, CONTENT_LENGTH, CONTENT_TYPE};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::{TokioIo, TokioTimer};
use hyper_util::server::graceful::GracefulShutdown;
use rusqlite::{params, Connection, OpenFlags};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};
use tokio::net::TcpListener;
use tokio::sync::Semaphore;

/// How long one history query is reused across console page loads.
const HISTORY_CACHE_SECS: u64 = 30;

const CSP_HEADER: &str = "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'";
const MAX_WEB_CONNECTIONS: usize = 64;
const MAX_HISTORY_BUCKETS: i64 = 100;
const MIN_HISTORY_HOURS: u32 = 1;
const MAX_HISTORY_HOURS: u32 = 168;

// ---------------------------------------------------------------------------
// Sanitized Read-Only Web Response Schema (allowlisted metadata only)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WebNodeLease {
    pub owner: String,
    pub gpu_mode: GpuMode,
    pub ram_gb: f64,
    pub waiting_tickets: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WebNode {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub short_name: Option<String>,
    pub role: String,
    pub reachable: bool,
    pub ram_total_gb: Option<f64>,
    pub ram_used_gb: Option<f64>,
    pub ram_available_gb: Option<f64>,
    pub gpu_util_pct: Option<f64>,
    pub gpu_temp_c: Option<f64>,
    pub gpu_power_w: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_vram_used_gb: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_vram_total_gb: Option<f64>,
    pub metal_alloc_gb: Option<f64>,
    pub has_resident_service: bool,
    pub external_manual_busy: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub external_manual_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_lease: Option<WebNodeLease>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
    /// Who holds the machine now: a lease owner, `external/manual`, `resident service`,
    /// `free`, or `offline`.
    #[serde(default)]
    pub owner: String,
    /// Queue target name for this machine (matches `targets` in queue entries).
    #[serde(default)]
    pub lock_target: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WebActiveCaller {
    pub caller: String,
    pub priority: Priority,
    pub elapsed_ms: u64,
    pub large_prefill: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WebCallerSummary {
    pub caller: String,
    pub requests: u64,
    pub active: usize,
    pub avg_ttft_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WebGatewayStats {
    pub uptime_secs: u64,
    pub max_in_flight: usize,
    pub p0_reserved_lanes: usize,
    pub effective_p2_cap: usize,
    pub active_total: usize,
    pub active_by_priority: PriorityCounts,
    pub active_large_prefills: usize,
    pub queued_total: usize,
    pub queued_by_priority: PriorityCounts,
    pub active_callers: Vec<WebActiveCaller>,
    pub recent_callers: Vec<WebCallerSummary>,
    pub requests_total: u64,
    pub completed_ok: u64,
    pub errors_5xx: u64,
    pub rejected_429: u64,
    pub rejected_503: u64,
    pub ttft_ms: LatencyPercentiles,
    pub wait_ms: LatencyPercentiles,
    pub last_p0_activity_secs_ago: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WebService {
    pub name: String,
    pub node: String,
    pub port: u16,
    pub healthy: bool,
    pub model_id: Option<String>,
    pub max_batch_size: Option<usize>,
    pub running: usize,
    pub waiting: usize,
    pub decode_tok_s: f64,
    pub prefill_tok_s: f64,
    pub cache_hit_pct: Option<f64>,
    pub memory_active_gb: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gateway: Option<WebGatewayStats>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WebQueueEntry {
    pub state: String,
    pub priority: String,
    pub targets: Vec<String>,
    pub gpu_mode: GpuMode,
    pub ram_gb: f64,
    pub owner: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub age_secs: Option<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WebDiskEntry {
    pub label: String,
    pub used_gb: f64,
    pub total_gb: f64,
    pub free_gb: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WebStateResponse {
    pub timestamp_utc: String,
    pub timestamp_epoch: i64,
    pub server_epoch: i64,
    pub pause_window: String,
    /// When the open pause window closes (epoch seconds), if it publishes a deadline.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pause_window_until_epoch: Option<i64>,
    /// Display name for the pause window (never its file path).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub pause_window_label: String,
    pub nodes: Vec<WebNode>,
    pub services: Vec<WebService>,
    pub queue_total: usize,
    pub queue: Vec<WebQueueEntry>,
    pub worth_it_24h: WorthItSummary,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub disks: Vec<WebDiskEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeHistorySeries {
    pub t: Vec<i64>,
    pub ram: Vec<Option<f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ram_total: Option<f64>,
    pub gpu: Vec<Option<f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub watts: Option<Vec<Option<f64>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temp: Option<Vec<Option<f64>>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServiceHistorySeries {
    pub t: Vec<i64>,
    pub gen_tok: Vec<u64>,
    pub prompt_tok: Vec<u64>,
    pub cache_pct: Vec<Option<f64>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WebHistoryResponse {
    pub hours: u32,
    pub bucket_secs: i64,
    pub since_epoch: i64,
    pub until_epoch: i64,
    pub nodes: BTreeMap<String, NodeHistorySeries>,
    pub services: BTreeMap<String, ServiceHistorySeries>,
}

// ---------------------------------------------------------------------------
// Sanitization & Static HTML Rendering
// ---------------------------------------------------------------------------

fn sanitize_external_reason(raw: &str, private_patterns: &[String]) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return "external/manual GPU busy".to_string();
    }
    let low = trimmed.to_ascii_lowercase();
    for pat in private_patterns {
        let p = pat.trim().to_ascii_lowercase();
        if !p.is_empty() && low.contains(&p) {
            return format!("external/manual ({p} private)");
        }
    }
    trimmed
        .chars()
        .filter(|c| c.is_ascii_graphic() || *c == ' ')
        .take(96)
        .collect()
}

pub fn sanitize_state_for_web(
    state: &KeelState,
    queue: &[QueueViewEntry],
    disks: Vec<WebDiskEntry>,
    private_patterns: &[String],
) -> WebStateResponse {
    let server_epoch = Utc::now().timestamp();

    let nodes = state
        .nodes
        .iter()
        .map(|n| {
            let has_resident_service = n
                .compute_apps
                .iter()
                .any(|a| a.attribution == "resident/service");
            let active_lease = n.active_lease.as_ref().map(|l| WebNodeLease {
                owner: mask_caller_label(&l.owner, private_patterns).0,
                gpu_mode: l.gpu_mode,
                ram_gb: l.ram_gb,
                waiting_tickets: l.waiting_tickets,
            });
            let external_manual_reason = n
                .external_manual_reason
                .as_deref()
                .map(|r| sanitize_external_reason(r, private_patterns));
            let mut notes = if n.reachable {
                Vec::new()
            } else {
                vec!["offline / unreachable".to_string()]
            };
            if let Some(t) = state.thermal.get(&n.name) {
                notes.push(t.detail.clone());
            }
            let mut node = WebNode {
                name: n.name.clone(),
                short_name: n.short_name.clone(),
                role: n.role.clone(),
                reachable: n.reachable,
                ram_total_gb: n.ram_total_gb,
                ram_used_gb: n.ram_used_gb,
                ram_available_gb: n.ram_available_gb,
                gpu_util_pct: n.gpu_util_pct,
                gpu_temp_c: n.gpu_temp_c,
                gpu_power_w: n.gpu_power_w,
                gpu_vram_used_gb: n.gpu_vram_used_gb,
                gpu_vram_total_gb: n.gpu_vram_total_gb,
                metal_alloc_gb: n.metal_alloc_gb,
                has_resident_service,
                external_manual_busy: n.external_manual_busy,
                external_manual_reason,
                active_lease,
                notes,
                owner: String::new(),
                lock_target: n.lock_target.clone(),
            };
            node.owner = node_owner(&node).1;
            node
        })
        .collect();

    let services = state
        .services
        .iter()
        .map(|s| {
            let gateway = s.gateway_stats.as_ref().map(|gw| {
                let active_callers = gw
                    .active_callers
                    .iter()
                    .map(|c| WebActiveCaller {
                        caller: mask_caller_label(&c.caller, private_patterns).0,
                        priority: c.priority,
                        elapsed_ms: c.elapsed_ms,
                        large_prefill: c.large_prefill,
                    })
                    .collect();

                let mut recent_map: BTreeMap<String, (u64, usize, f64, u64)> = BTreeMap::new();
                for (raw_name, ct) in &gw.totals.by_caller {
                    let (masked, _) = mask_caller_label(raw_name, private_patterns);
                    let entry = recent_map.entry(masked).or_insert((0, 0, 0.0, 0));
                    entry.0 = entry.0.saturating_add(ct.requests);
                    entry.1 = entry.1.saturating_add(ct.active);
                    if ct.avg_ttft_ms > 0.0 && ct.requests > 0 {
                        entry.2 += ct.avg_ttft_ms * ct.requests as f64;
                        entry.3 = entry.3.saturating_add(ct.requests);
                    }
                }
                let mut recent_callers: Vec<WebCallerSummary> = recent_map
                    .into_iter()
                    .map(
                        |(caller, (requests, active, ttft_sum, ttft_n))| WebCallerSummary {
                            caller,
                            requests,
                            active,
                            avg_ttft_ms: if ttft_n > 0 {
                                ((ttft_sum / ttft_n as f64) * 10.0).round() / 10.0
                            } else {
                                0.0
                            },
                        },
                    )
                    .collect();
                recent_callers.sort_by(|a, b| {
                    b.requests
                        .cmp(&a.requests)
                        .then_with(|| a.caller.cmp(&b.caller))
                });
                recent_callers.truncate(8);

                WebGatewayStats {
                    uptime_secs: gw.uptime_secs,
                    max_in_flight: gw.max_in_flight,
                    p0_reserved_lanes: gw.p0_reserved_lanes,
                    effective_p2_cap: gw.effective_p2_cap,
                    active_total: gw.active_total,
                    active_by_priority: gw.active_by_priority.clone(),
                    active_large_prefills: gw.active_large_prefills,
                    queued_total: gw.queued_total,
                    queued_by_priority: gw.queued_by_priority.clone(),
                    active_callers,
                    recent_callers,
                    requests_total: gw.totals.requests_total,
                    completed_ok: gw.totals.completed_ok,
                    errors_5xx: gw.totals.errors_5xx,
                    rejected_429: gw.totals.rejected_429,
                    rejected_503: gw.totals.rejected_503,
                    ttft_ms: gw.ttft_ms.clone(),
                    wait_ms: gw.wait_ms.clone(),
                    last_p0_activity_secs_ago: gw.last_p0_activity_secs_ago,
                }
            });

            WebService {
                name: s.name.clone(),
                node: s.node.clone(),
                port: s.port,
                healthy: s.healthy,
                model_id: s.model_id.clone(),
                max_batch_size: s.max_batch_size,
                running: s.running,
                waiting: s.waiting,
                decode_tok_s: s.decode_tok_s,
                prefill_tok_s: s.prefill_tok_s,
                cache_hit_pct: s.cache_hit_pct,
                memory_active_gb: s.memory_active_gb,
                gateway,
            }
        })
        .collect();

    let sanitized_queue = queue
        .iter()
        .map(|q| WebQueueEntry {
            state: format!("{:?}", q.state).to_ascii_lowercase(),
            priority: q.priority.clone(),
            targets: q.targets.clone(),
            gpu_mode: q.gpu_mode,
            ram_gb: q.ram_gb,
            owner: mask_caller_label(&q.owner, private_patterns).0,
            age_secs: q.queued_at.map(|at| (server_epoch - at).max(0)),
        })
        .collect();

    WebStateResponse {
        timestamp_utc: state.timestamp_utc.clone(),
        timestamp_epoch: state.timestamp_epoch,
        server_epoch,
        pause_window: state.primary_pause_window().to_string(),
        pause_window_until_epoch: state
            .primary_pause_window_until()
            .filter(|_| state.primary_pause_window() == "open"),
        pause_window_label: String::new(),
        nodes,
        services,
        queue_total: state.queue_total,
        queue: sanitized_queue,
        worth_it_24h: state.worth_it_24h.clone(),
        disks,
    }
}

/// Display name for the pause window: `pause_window_label` from the config, else the model
/// (or service) the window pauses. Never the window file path.
fn pause_window_label(cfg: &KeelConfig, state: &KeelState) -> String {
    let clean = |raw: &str| -> String {
        raw.trim()
            .chars()
            .filter(|c| c.is_ascii_graphic() || *c == ' ')
            .take(32)
            .collect()
    };
    if let Some(label) = cfg
        .pause_window_label
        .as_deref()
        .map(clean)
        .filter(|label| !label.is_empty())
    {
        return label;
    }
    let Some(window_file) = state.pause_windows.keys().next() else {
        return String::new();
    };
    cfg.services
        .iter()
        .find(|svc| svc.pause_window_file.as_deref() == Some(window_file.as_str()))
        .map(|svc| {
            state
                .services
                .iter()
                .find(|snap| snap.name == svc.name)
                .and_then(|snap| snap.model_id.as_deref())
                .unwrap_or(&svc.name)
        })
        .map(clean)
        .unwrap_or_default()
}

/// Static console from a state snapshot alone (no queue, disks, or history).
pub fn render_static_dashboard_html(state: &KeelState) -> String {
    let web_state = sanitize_state_for_web(state, &[], Vec::new(), &[]);
    render_console(&ConsoleView {
        state: &web_state,
        history: None,
        hours: 24,
        now_epoch: web_state.server_epoch,
        live: false,
    })
}

/// Static console with everything the collector knows: queue, disks, and 24h history. Written
/// to `dashboard.html` by `keel collect` and `keel dashboard`.
pub fn render_snapshot_html(cfg: &KeelConfig, state: &KeelState) -> String {
    let queue = list_queue(cfg).unwrap_or_default();
    let mut web_state = sanitize_state_for_web(
        state,
        &queue,
        load_optional_disks(&cfg.state_dir),
        &cfg.private_caller_patterns,
    );
    web_state.pause_window_label = pause_window_label(cfg, state);
    let history = query_history(&cfg.db_path(), 24).ok();
    render_console(&ConsoleView {
        state: &web_state,
        history: history.as_ref(),
        hours: 24,
        now_epoch: web_state.server_epoch,
        live: false,
    })
}

type HistoryCache = Mutex<HashMap<(PathBuf, u32), (Instant, Arc<WebHistoryResponse>)>>;
static HISTORY_CACHE: LazyLock<HistoryCache> = LazyLock::new(Default::default);

/// History for the console, reused briefly so frequent page refreshes stay cheap.
fn cached_history(db_path: &Path, hours: u32) -> Option<Arc<WebHistoryResponse>> {
    let ttl = Duration::from_secs(HISTORY_CACHE_SECS);
    let key = (db_path.to_path_buf(), hours);
    if let Some((at, hist)) = HISTORY_CACHE.lock().ok()?.get(&key) {
        if at.elapsed() < ttl {
            return Some(Arc::clone(hist));
        }
    }
    let hist = Arc::new(query_history(db_path, hours).ok()?);
    if let Ok(mut map) = HISTORY_CACHE.lock() {
        map.retain(|_, (at, _)| at.elapsed() < ttl);
        map.insert(key, (Instant::now(), Arc::clone(&hist)));
    }
    Some(hist)
}

/// The live console page served at `/`.
fn render_live_console(cfg: &KeelConfig, hours: u32) -> String {
    let state = load_web_state(cfg);
    let history = cached_history(&cfg.db_path(), hours);
    render_console(&ConsoleView {
        state: &state,
        history: history.as_deref(),
        hours,
        now_epoch: state.server_epoch,
        live: true,
    })
}

fn load_optional_disks(state_dir: &Path) -> Vec<WebDiskEntry> {
    let path = state_dir.join("disks.json");
    let Ok(raw) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let Ok(entries) = serde_json::from_str::<Vec<WebDiskEntry>>(&raw) else {
        return Vec::new();
    };
    entries
        .into_iter()
        .filter(|d| d.total_gb.is_finite() && d.total_gb > 0.0 && d.used_gb.is_finite())
        .take(16)
        .map(|mut d| {
            d.label = d
                .label
                .trim()
                .chars()
                .filter(|c| c.is_ascii_graphic() || *c == ' ')
                .take(48)
                .collect();
            if d.label.is_empty() {
                d.label = "Disk".to_string();
            }
            d.used_gb = d.used_gb.max(0.0);
            d.free_gb = if d.free_gb.is_finite() && d.free_gb >= 0.0 {
                d.free_gb
            } else {
                (d.total_gb - d.used_gb).max(0.0)
            };
            d
        })
        .collect()
}

fn load_web_state(cfg: &KeelConfig) -> WebStateResponse {
    let state = fs::read_to_string(cfg.state_json_path())
        .ok()
        .and_then(|raw| serde_json::from_str::<KeelState>(&raw).ok())
        .unwrap_or_else(|| {
            let now = Utc::now();
            KeelState {
                timestamp_utc: now.to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
                timestamp_epoch: 0,
                pause_windows: HashMap::new(),
                pause_window_until: HashMap::new(),
                thermal: HashMap::new(),
                nodes: cfg
                    .nodes
                    .iter()
                    .map(|n| NodeSnapshot {
                        name: n.name.clone(),
                        lock_target: n.lock_target.clone(),
                        short_name: n.short_name.clone(),
                        role: n.role.clone(),
                        reachable: false,
                        ram_total_gb: None,
                        ram_used_gb: None,
                        ram_available_gb: None,
                        gpu_util_pct: None,
                        gpu_temp_c: None,
                        gpu_power_w: None,
                        gpu_vram_used_gb: None,
                        gpu_vram_total_gb: None,
                        gpu_index: n.gpu_index,
                        host_group: None,
                        cpu: None,
                        metal_alloc_gb: None,
                        compute_apps: Vec::new(),
                        external_manual_busy: false,
                        external_manual_reason: None,
                        active_lease: None,
                        notes: vec!["waiting for collector snapshot".to_string()],
                    })
                    .collect(),
                services: Vec::new(),
                queue_total: 0,
                worth_it_24h: WorthItSummary::default(),
            }
        });
    let queue = list_queue(cfg).unwrap_or_default();
    let disks = load_optional_disks(&cfg.state_dir);
    let mut web_state = sanitize_state_for_web(&state, &queue, disks, &cfg.private_caller_patterns);
    web_state.pause_window_label = pause_window_label(cfg, &state);
    web_state
}

// ---------------------------------------------------------------------------
// Read-Only SQLite History Query & Downsampling
// ---------------------------------------------------------------------------

fn open_db_read_only(db_path: &Path) -> Result<Option<Connection>, String> {
    if !db_path.is_file() {
        return Ok(None);
    }
    // Try pure SQLITE_OPEN_READ_ONLY first. In SQLite WAL mode when no writer currently
    // holds `-shm`, opening without creating a new DB file may require READ_WRITE to attach
    // the shared-memory index; we immediately enforce `PRAGMA query_only = ON` so no writes
    // can ever occur.
    let ro_flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
    let conn = match Connection::open_with_flags(db_path, ro_flags) {
        Ok(c) => {
            // Verify the DB can actually be queried in pure read-only mode (WAL -shm check).
            if c.query_row("SELECT 1 FROM sqlite_master LIMIT 1", [], |r| {
                r.get::<_, i64>(0)
            })
            .is_ok()
            {
                c
            } else {
                drop(c);
                let rw_flags = OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX;
                Connection::open_with_flags(db_path, rw_flags)
                    .map_err(|e| format!("open history db: {e}"))?
            }
        }
        Err(_) => {
            let rw_flags = OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX;
            Connection::open_with_flags(db_path, rw_flags)
                .map_err(|e| format!("open history db: {e}"))?
        }
    };
    let _ = conn.busy_timeout(Duration::from_millis(2000));
    let _ = conn.pragma_update(None, "cache_size", -512);
    conn.pragma_update(None, "query_only", "ON")
        .map_err(|e| format!("set query_only: {e}"))?;
    Ok(Some(conn))
}

pub fn parse_hours_param(query: Option<&str>) -> u32 {
    let Some(q) = query else {
        return 24;
    };
    for pair in q.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == "hours" {
                return v
                    .parse::<i64>()
                    .map(|n| n.clamp(MIN_HISTORY_HOURS as i64, MAX_HISTORY_HOURS as i64) as u32)
                    .unwrap_or(24);
            }
        }
    }
    24
}

pub fn query_history(db_path: &Path, hours: u32) -> Result<WebHistoryResponse, String> {
    let clamped_hours = hours.clamp(MIN_HISTORY_HOURS, MAX_HISTORY_HOURS);
    let now_epoch = Utc::now().timestamp();
    let window_secs = i64::from(clamped_hours) * 3600;
    let since_epoch = now_epoch - window_secs;
    let bucket_secs = (window_secs / MAX_HISTORY_BUCKETS).max(60);

    let mut resp = WebHistoryResponse {
        hours: clamped_hours,
        bucket_secs,
        since_epoch,
        until_epoch: now_epoch,
        nodes: BTreeMap::new(),
        services: BTreeMap::new(),
    };

    let Some(conn) = open_db_read_only(db_path)? else {
        return Ok(resp);
    };

    // 1. Per-node downsampled telemetry series
    if let Ok(mut stmt) = conn.prepare(
        "SELECT node, (ts_epoch / ?1) * ?1 AS bts, \
         ROUND(AVG(ram_used_gb), 2), ROUND(AVG(ram_total_gb), 2), \
         ROUND(AVG(gpu_util_pct), 1), ROUND(AVG(gpu_power_w), 1), ROUND(AVG(gpu_temp_c), 1) \
         FROM telemetry_samples \
         WHERE ts_epoch >= ?2 \
         GROUP BY node, (ts_epoch / ?1) \
         ORDER BY node ASC, bts ASC",
    ) {
        #[derive(Default)]
        struct Acc {
            t: Vec<i64>,
            ram: Vec<Option<f64>>,
            ram_total: Option<f64>,
            gpu: Vec<Option<f64>>,
            watts: Vec<Option<f64>>,
            temp: Vec<Option<f64>>,
            any_watts: bool,
            any_temp: bool,
        }
        let mut by_node: BTreeMap<String, Acc> = BTreeMap::new();
        if let Ok(rows) = stmt.query_map(params![bucket_secs, since_epoch], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, i64>(1)?,
                r.get::<_, Option<f64>>(2)?,
                r.get::<_, Option<f64>>(3)?,
                r.get::<_, Option<f64>>(4)?,
                r.get::<_, Option<f64>>(5)?,
                r.get::<_, Option<f64>>(6)?,
            ))
        }) {
            for (node, bts, ram, ram_tot, gpu, watts, temp) in rows.flatten() {
                let acc = by_node.entry(node).or_default();
                acc.t.push(bts);
                acc.ram.push(ram);
                if ram_tot.is_some() {
                    acc.ram_total = ram_tot;
                }
                acc.gpu.push(gpu);
                if watts.is_some() {
                    acc.any_watts = true;
                }
                if temp.is_some() {
                    acc.any_temp = true;
                }
                acc.watts.push(watts);
                acc.temp.push(temp);
            }
        }
        for (name, mut acc) in by_node {
            // Hard bound to <= 120 buckets even if clock skew ever produces extras
            let max_pts = (MAX_HISTORY_BUCKETS + 2) as usize;
            if acc.t.len() > max_pts {
                let drop_n = acc.t.len() - max_pts;
                acc.t.drain(..drop_n);
                acc.ram.drain(..drop_n);
                acc.gpu.drain(..drop_n);
                acc.watts.drain(..drop_n);
                acc.temp.drain(..drop_n);
            }
            resp.nodes.insert(
                name,
                NodeHistorySeries {
                    t: acc.t,
                    ram: acc.ram,
                    ram_total: acc.ram_total,
                    gpu: acc.gpu,
                    watts: acc.any_watts.then_some(acc.watts),
                    temp: acc.any_temp.then_some(acc.temp),
                },
            );
        }
    }

    // 2. Per-service downsampled token & cache-hit delta series
    if let Ok(mut stmt) = conn.prepare(
        "SELECT service, ts_epoch, gen_tokens_total, prompt_tokens_total, cached_tokens_total \
         FROM service_counters \
         WHERE ts_epoch >= ?1 AND healthy = 1 \
         ORDER BY service ASC, ts_epoch ASC",
    ) {
        #[derive(Default)]
        struct SvcAcc {
            prev_g: Option<u64>,
            prev_p: Option<u64>,
            prev_c: Option<u64>,
            buckets: BTreeMap<i64, (u64, u64, u64)>,
        }
        let mut by_svc: BTreeMap<String, SvcAcc> = BTreeMap::new();
        let acc_delta = |prev: &mut Option<u64>, cur: Option<i64>| -> u64 {
            let Some(v) = cur.filter(|&x| x >= 0).map(|x| x as u64) else {
                return 0;
            };
            let d = match *prev {
                Some(p) => {
                    if v >= p {
                        v - p
                    } else {
                        v
                    }
                }
                None => 0,
            };
            *prev = Some(v);
            d
        };

        if let Ok(rows) = stmt.query_map(params![since_epoch], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, i64>(1)?,
                r.get::<_, Option<i64>>(2)?,
                r.get::<_, Option<i64>>(3)?,
                r.get::<_, Option<i64>>(4)?,
            ))
        }) {
            for (svc, ts, g, p, c) in rows.flatten() {
                let s = by_svc.entry(svc).or_default();
                let dg = acc_delta(&mut s.prev_g, g);
                let dp = acc_delta(&mut s.prev_p, p);
                let dc = acc_delta(&mut s.prev_c, c);
                let bts = (ts / bucket_secs) * bucket_secs;
                let b = s.buckets.entry(bts).or_insert((0, 0, 0));
                b.0 = b.0.saturating_add(dg);
                b.1 = b.1.saturating_add(dp);
                b.2 = b.2.saturating_add(dc);
            }
        }

        for (name, acc) in by_svc {
            let mut t = Vec::with_capacity(acc.buckets.len());
            let mut gen_tok = Vec::with_capacity(acc.buckets.len());
            let mut prompt_tok = Vec::with_capacity(acc.buckets.len());
            let mut cache_pct = Vec::with_capacity(acc.buckets.len());
            for (bts, (dg, dp, dc)) in acc.buckets {
                t.push(bts);
                gen_tok.push(dg);
                prompt_tok.push(dp);
                cache_pct.push(if dp > 0 {
                    Some((((dc as f64 / dp as f64) * 1000.0).round() / 10.0).clamp(0.0, 100.0))
                } else {
                    None
                });
            }
            let max_pts = (MAX_HISTORY_BUCKETS + 2) as usize;
            if t.len() > max_pts {
                let drop_n = t.len() - max_pts;
                t.drain(..drop_n);
                gen_tok.drain(..drop_n);
                prompt_tok.drain(..drop_n);
                cache_pct.drain(..drop_n);
            }
            resp.services.insert(
                name,
                ServiceHistorySeries {
                    t,
                    gen_tok,
                    prompt_tok,
                    cache_pct,
                },
            );
        }
    }

    Ok(resp)
}

// ---------------------------------------------------------------------------
// Strictly Read-Only HTTP/1.1 Server
// ---------------------------------------------------------------------------

fn build_response(
    status: StatusCode,
    content_type: &'static str,
    cache_control: &'static str,
    body: Bytes,
    is_head: bool,
    extra_allow: bool,
) -> Response<Full<Bytes>> {
    let len = body.len();
    let mut builder = Response::builder()
        .status(status)
        .header(CONTENT_TYPE, HeaderValue::from_static(content_type))
        .header(CACHE_CONTROL, HeaderValue::from_static(cache_control))
        .header(CONTENT_LENGTH, len.to_string())
        .header(
            "content-security-policy",
            HeaderValue::from_static(CSP_HEADER),
        )
        .header(
            "x-content-type-options",
            HeaderValue::from_static("nosniff"),
        )
        .header("x-frame-options", HeaderValue::from_static("DENY"))
        .header("referrer-policy", HeaderValue::from_static("no-referrer"));
    if extra_allow {
        builder = builder.header(ALLOW, HeaderValue::from_static("GET, HEAD"));
    }
    let payload = if is_head { Bytes::new() } else { body };
    builder
        .body(Full::new(payload))
        .unwrap_or_else(|_| Response::new(Full::new(Bytes::new())))
}

async fn handle_web_request(
    req: Request<Incoming>,
    cfg: Arc<KeelConfig>,
) -> Result<Response<Full<Bytes>>, hyper::Error> {
    let method = req.method();
    let is_head = method == Method::HEAD;
    if method != Method::GET && !is_head {
        return Ok(build_response(
            StatusCode::METHOD_NOT_ALLOWED,
            "application/json; charset=utf-8",
            "no-store",
            Bytes::from_static(br#"{"error":"method not allowed"}"#),
            false,
            true,
        ));
    }

    let path = req.uri().path();
    let query = req.uri().query().map(str::to_string);

    match path {
        "/" | "/index.html" => {
            let hours = parse_hours_param(query.as_deref());
            let cfg_c = Arc::clone(&cfg);
            let res = tokio::task::spawn_blocking(move || render_live_console(&cfg_c, hours)).await;
            match res {
                Ok(html) => Ok(build_response(
                    StatusCode::OK,
                    "text/html; charset=utf-8",
                    "no-store",
                    Bytes::from(html),
                    is_head,
                    false,
                )),
                Err(_) => Ok(build_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "application/json; charset=utf-8",
                    "no-store",
                    Bytes::from_static(br#"{"error":"failed rendering console"}"#),
                    is_head,
                    false,
                )),
            }
        }
        "/health" => Ok(build_response(
            StatusCode::OK,
            "application/json; charset=utf-8",
            "no-store",
            Bytes::from_static(br#"{"status":"ok"}"#),
            is_head,
            false,
        )),
        "/api/state" => {
            let cfg_c = Arc::clone(&cfg);
            let res = tokio::task::spawn_blocking(move || {
                let st = load_web_state(&cfg_c);
                serde_json::to_vec(&st)
            })
            .await;
            match res {
                Ok(Ok(json)) => Ok(build_response(
                    StatusCode::OK,
                    "application/json; charset=utf-8",
                    "no-store",
                    Bytes::from(json),
                    is_head,
                    false,
                )),
                _ => Ok(build_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "application/json; charset=utf-8",
                    "no-store",
                    Bytes::from_static(br#"{"error":"failed loading state"}"#),
                    is_head,
                    false,
                )),
            }
        }
        "/api/history" => {
            let hours = parse_hours_param(query.as_deref());
            let db_path = cfg.db_path();
            let res = tokio::task::spawn_blocking(move || {
                query_history(&db_path, hours)
                    .and_then(|h| serde_json::to_vec(&h).map_err(|e| e.to_string()))
            })
            .await;
            match res {
                Ok(Ok(json)) => Ok(build_response(
                    StatusCode::OK,
                    "application/json; charset=utf-8",
                    "no-store",
                    Bytes::from(json),
                    is_head,
                    false,
                )),
                _ => Ok(build_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "application/json; charset=utf-8",
                    "no-store",
                    Bytes::from_static(br#"{"error":"failed loading history"}"#),
                    is_head,
                    false,
                )),
            }
        }
        _ => Ok(build_response(
            StatusCode::NOT_FOUND,
            "application/json; charset=utf-8",
            "no-store",
            Bytes::from_static(br#"{"error":"not found"}"#),
            is_head,
            false,
        )),
    }
}

/// Validate and parse bind address, enforcing strict loopback default unless `--allow-non-loopback`.
pub fn parse_bind_addr(bind: &str, allow_non_loopback: bool) -> Result<SocketAddr, String> {
    let normalized = if let Some(port) = bind.strip_prefix("localhost:") {
        format!("127.0.0.1:{port}")
    } else {
        bind.to_string()
    };
    let addr = SocketAddr::from_str(&normalized)
        .map_err(|e| format!("invalid bind address '{bind}': {e}"))?;
    let is_loopback = match addr.ip() {
        IpAddr::V4(v4) => v4.is_loopback() || v4 == Ipv4Addr::LOCALHOST,
        IpAddr::V6(v6) => v6.is_loopback(),
    };
    if !is_loopback && !allow_non_loopback {
        return Err(format!(
            "refusing to bind non-loopback address '{bind}'; pass --allow-non-loopback to override"
        ));
    }
    Ok(addr)
}

/// Handle to a running read-only web server (used by CLI and integration tests).
pub struct RunningWebServer {
    pub bound_addr: SocketAddr,
    shutdown_tx: Option<tokio::sync::watch::Sender<bool>>,
    handle: Option<tokio::task::JoinHandle<()>>,
}

impl RunningWebServer {
    pub async fn shutdown(mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(true);
        }
        if let Some(h) = self.handle.take() {
            let _ = tokio::time::timeout(Duration::from_secs(5), h).await;
        }
    }
}

/// Bind and start the strictly read-only web dashboard HTTP server.
pub async fn start_web_server(
    cfg: Arc<KeelConfig>,
    bind: &str,
    allow_non_loopback: bool,
) -> Result<RunningWebServer, String> {
    let addr = parse_bind_addr(bind, allow_non_loopback)?;
    let tcp = TcpListener::bind(addr)
        .await
        .map_err(|e| format!("failed binding {addr}: {e}"))?;
    let bound_addr = tcp
        .local_addr()
        .map_err(|e| format!("failed reading local addr: {e}"))?;

    let conn_limit = Arc::new(Semaphore::new(MAX_WEB_CONNECTIONS));
    let (shutdown_tx, mut shutdown_rx) = tokio::sync::watch::channel(false);

    let handle = tokio::spawn(async move {
        let graceful = GracefulShutdown::new();
        loop {
            tokio::select! {
                _ = shutdown_rx.changed() => {
                    if *shutdown_rx.borrow() {
                        break;
                    }
                }
                accepted = tcp.accept() => {
                    let (stream, _peer) = match accepted {
                        Ok(v) => v,
                        Err(_) => {
                            tokio::time::sleep(Duration::from_millis(50)).await;
                            continue;
                        }
                    };
                    let Ok(permit) = Arc::clone(&conn_limit).try_acquire_owned() else {
                        drop(stream);
                        continue;
                    };
                    let _ = stream.set_nodelay(true);
                    let io = TokioIo::new(stream);
                    let cfg_req = Arc::clone(&cfg);
                    let svc = service_fn(move |req| {
                        handle_web_request(req, Arc::clone(&cfg_req))
                    });
                    let conn = http1::Builder::new()
                        .timer(TokioTimer::new())
                        .header_read_timeout(Duration::from_secs(10))
                        .keep_alive(true)
                        .serve_connection(io, svc);
                    let fut = graceful.watch(conn);
                    tokio::spawn(async move {
                        let _ = fut.await;
                        drop(permit);
                    });
                }
            }
        }
        let _ = tokio::time::timeout(Duration::from_secs(5), graceful.shutdown()).await;
    });

    Ok(RunningWebServer {
        bound_addr,
        shutdown_tx: Some(shutdown_tx),
        handle: Some(handle),
    })
}

/// Run the read-only web server until SIGINT/SIGTERM with graceful drain.
pub async fn run_web_cli(
    cfg: KeelConfig,
    bind: &str,
    allow_non_loopback: bool,
) -> Result<(), String> {
    let running = start_web_server(Arc::new(cfg), bind, allow_non_loopback).await?;
    eprintln!(
        "[keel web] strictly read-only dashboard listening on http://{}",
        running.bound_addr
    );

    #[cfg(unix)]
    {
        let mut sigterm = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .map_err(|e| format!("signal handler error: {e}"))?;
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = sigterm.recv() => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }

    eprintln!("[keel web] shutting down gracefully");
    running.shutdown().await;
    Ok(())
}
