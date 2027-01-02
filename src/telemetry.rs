use crate::config::{
    is_safe_gpu_selector, is_safe_ssh_host_token, mask_caller_label, KeelConfig, MetricKeyConfig,
    NodeConfig, NodeKind, ServiceConfig,
};
use crate::cpu::{self, CpuSnapshot};
use crate::gateway::GatewayStats;
use crate::scheduler::GpuMode;
use crate::thermal::{self, ThermalLevel, ThermalStatus};
use crate::{bytes_to_gb, kib_to_gb, mib_to_gb};
use chrono::Utc;
use http_body_util::{BodyExt, Empty};
use hyper::body::Bytes;
use hyper_util::client::legacy::{connect::HttpConnector, Client};
use hyper_util::rt::TokioExecutor;
use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::ffi::CString;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::str::FromStr;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComputeApp {
    pub pid: u32,
    pub process_name: String,
    pub memory_gb: f64,
    pub leased: bool,
    pub attribution: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelServiceSnapshot {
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
    pub prompt_tokens_total: Option<u64>,
    pub cached_tokens_total: Option<u64>,
    pub generation_tokens_total: Option<u64>,
    pub cache_hit_pct: Option<f64>,
    pub memory_active_gb: Option<f64>,
    pub gateway_stats: Option<GatewayStats>,
}

/// Single source of truth for active lease holders and RAM reservations per target.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActiveLeaseEntry {
    pub lease_id: String,
    pub owner: String,
    pub ram_gb: f64,
    #[serde(default)]
    pub gpu_mode: GpuMode,
    pub uses_gpu: bool,
    pub pid: u32,
    pub birth: String,
    #[serde(default)]
    pub child_pid: Option<u32>,
    #[serde(default)]
    pub child_birth: Option<String>,
    pub created_at: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActiveLeaseSummary {
    pub target: String,
    pub owner: String,
    pub source: String,
    #[serde(default)]
    pub gpu_mode: GpuMode,
    pub ram_gb: f64,
    pub pid: Option<u32>,
    #[serde(default)]
    pub child_pid: Option<u32>,
    #[serde(default)]
    pub active_pids: Vec<u32>,
    pub lease_id: Option<String>,
    pub cmd_hint: Option<String>,
    pub waiting_tickets: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct NodeSnapshot {
    pub name: String,
    pub lock_target: String,
    #[serde(default)]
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_index: Option<u32>,
    /// Set only when multiple configured nodes share one physical host (avoids double-counting RAM).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_group: Option<String>,
    /// Core budget of the node's host (nodes in one `host_group` report the same cores).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu: Option<CpuSnapshot>,
    pub metal_alloc_gb: Option<f64>,
    pub compute_apps: Vec<ComputeApp>,
    pub external_manual_busy: bool,
    pub external_manual_reason: Option<String>,
    pub active_lease: Option<ActiveLeaseSummary>,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WorthItNodeScore {
    pub node: String,
    pub useful_pct_24h: f64,
    pub idle_ram_gb_hours_24h: f64,
    pub avg_power_w_24h: Option<f64>,
    pub coverage_hours: f64,
    pub samples_24h: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WorthItSummary {
    pub window_hours: f64,
    pub coverage_hours: f64,
    pub tokens_24h: u64,
    pub cache_hit_pct_24h: Option<f64>,
    pub total_idle_ram_gb_hours_24h: f64,
    pub tokens_per_kwh: Option<f64>,
    pub by_node: Vec<WorthItNodeScore>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KeelState {
    pub timestamp_utc: String,
    pub timestamp_epoch: i64,
    pub pause_windows: HashMap<String, String>,
    /// Closing time (epoch seconds) of each open pause window, keyed like `pause_windows`.
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub pause_window_until: HashMap<String, i64>,
    /// Nodes that are warm or in a thermal hold, keyed by node name (see `thermal`).
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub thermal: HashMap<String, ThermalStatus>,
    pub nodes: Vec<NodeSnapshot>,
    pub services: Vec<ModelServiceSnapshot>,
    pub queue_total: usize,
    pub worth_it_24h: WorthItSummary,
}

impl KeelState {
    pub fn primary_pause_window(&self) -> &str {
        self.pause_windows
            .values()
            .next()
            .map(String::as_str)
            .unwrap_or("none")
    }

    /// Closing time of the window `primary_pause_window` reports, when it is open.
    pub fn primary_pause_window_until(&self) -> Option<i64> {
        let key = self.pause_windows.keys().next()?;
        self.pause_window_until.get(key).copied()
    }
}

/// Resolve an optional shared POSIX group ID configured via `lock_group` in `keel.toml`.
pub fn resolve_lock_gid(lock_group: Option<&str>) -> Option<u32> {
    let group_name = lock_group?.trim();
    if group_name.is_empty() {
        return None;
    }
    let name = CString::new(group_name).ok()?;
    unsafe {
        let grp = libc::getgrnam(name.as_ptr());
        if grp.is_null() {
            None
        } else {
            Some((*grp).gr_gid)
        }
    }
}

pub fn safe_group_perms(path: &Path, mode: u32, gid: Option<u32>) {
    if let Some(g) = gid {
        if let Ok(cpath) = CString::new(path.to_string_lossy().as_bytes()) {
            unsafe {
                libc::chown(cpath.as_ptr(), u32::MAX, g);
            }
        }
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(mode));
    } else {
        // Without a shared group, keep owner-private/standard permissions (strip group-write/setgid).
        let single_user_mode = mode & !0o2020;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(single_user_mode));
    }
}

pub fn ensure_state_dir(dir: &Path, lock_group: Option<&str>) -> Result<(), String> {
    if !dir.exists() {
        fs::create_dir_all(dir)
            .map_err(|e| format!("failed creating state dir {}: {e}", dir.display()))?;
        safe_group_perms(dir, 0o2775, resolve_lock_gid(lock_group));
    }
    Ok(())
}

/// Open SQLite WAL database (strictly telemetry history; never read for exec/killpg).
pub fn open_keel_db(db_path: &Path, lock_group: Option<&str>) -> Result<Connection, String> {
    if let Some(parent) = db_path.parent() {
        ensure_state_dir(parent, lock_group)?;
    }
    let conn = Connection::open(db_path)
        .map_err(|e| format!("failed opening {}: {e}", db_path.display()))?;
    conn.busy_timeout(Duration::from_millis(5000))
        .map_err(|e| format!("failed setting busy_timeout: {e}"))?;

    let mut last_err = String::new();
    for attempt in 0..8 {
        let mode: String = conn
            .pragma_query_value(None, "journal_mode", |r| r.get(0))
            .unwrap_or_default();
        let wal_ok = if mode.eq_ignore_ascii_case("wal") {
            Ok(())
        } else {
            conn.pragma_update(None, "journal_mode", "WAL")
        };
        let ddl = r#"
            CREATE TABLE IF NOT EXISTS telemetry_samples (
                ts_epoch INTEGER NOT NULL, node TEXT NOT NULL,
                ram_used_gb REAL, ram_avail_gb REAL, ram_total_gb REAL,
                gpu_util_pct REAL, gpu_power_w REAL, gpu_temp_c REAL,
                active_requests INTEGER NOT NULL DEFAULT 0,
                queued_requests INTEGER NOT NULL DEFAULT 0,
                active_lease INTEGER NOT NULL DEFAULT 0,
                external_busy INTEGER NOT NULL DEFAULT 0,
                idle_model_ram_gb REAL NOT NULL DEFAULT 0.0
            );
            CREATE INDEX IF NOT EXISTS idx_telemetry_ts_node ON telemetry_samples (ts_epoch, node);
            CREATE TABLE IF NOT EXISTS service_counters (
                ts_epoch INTEGER NOT NULL, service TEXT NOT NULL, healthy INTEGER NOT NULL,
                gen_tokens_total INTEGER, prompt_tokens_total INTEGER, cached_tokens_total INTEGER
            );
            CREATE INDEX IF NOT EXISTS idx_service_counters_ts ON service_counters (service, ts_epoch);
        "#;
        match wal_ok.and_then(|_| conn.execute_batch(ddl)) {
            Ok(()) => {
                let gid = resolve_lock_gid(lock_group);
                for suf in ["", "-wal", "-shm"] {
                    let p = PathBuf::from(format!("{}{}", db_path.display(), suf));
                    if p.exists() {
                        safe_group_perms(&p, 0o664, gid);
                    }
                }
                return Ok(conn);
            }
            Err(e) => {
                last_err = format!("failed initializing schema: {e}");
                std::thread::sleep(Duration::from_millis(25 * (attempt + 1)));
            }
        }
    }
    Err(last_err)
}

/// Kernel process identity `(uid, comm_basename, birth)` for newly recorded owners.
pub fn proc_identity(pid: u32) -> Option<(u32, String, String)> {
    proc_identity_for(pid, "")
}

#[cfg(target_os = "linux")]
fn linux_identity(pid: u32) -> Option<(u32, String, String)> {
    use std::io::Read;
    let mut stat = fs::File::open(format!("/proc/{pid}/stat")).ok()?;
    let uid = stat.metadata().ok()?.uid();
    let mut raw = Vec::new();
    stat.read_to_end(&mut raw).ok()?;
    let line = String::from_utf8_lossy(&raw);
    // The parenthesized comm may itself contain spaces and closing parentheses.
    let (head, rest) = line.rsplit_once(')')?;
    let comm = head.split_once('(')?.1;
    let mut fields = rest.split_whitespace();
    let state = fields.next()?; // field 3
    let ticks: u64 = fields.nth(18)?.parse().ok()?; // field 22, independent of wall time
    let boot = fs::read_to_string("/proc/sys/kernel/random/boot_id").ok()?;
    let comm = if state == "Z" { "<defunct>" } else { comm };
    Some((uid, comm.into(), format!("{}:{ticks}", boot.trim())))
}

pub(crate) fn proc_identity_for(pid: u32, recorded: &str) -> Option<(u32, String, String)> {
    if pid <= 1 {
        return None;
    }
    // Existing records contain a space-separated ps date. Compare those in their original
    // format rather than declaring every live job dead during an upgrade.
    #[cfg(target_os = "linux")]
    if !recorded.contains(' ') {
        return linux_identity(pid);
    }
    #[cfg(not(target_os = "linux"))]
    let _ = recorded;
    // Placing comm last keeps macOS ps from truncating long install paths.
    let out = Command::new("/bin/ps")
        .env("LC_ALL", "C")
        .env("TZ", "UTC")
        .args(["-p", &pid.to_string(), "-o", "uid=,lstart=,comm="])
        .output()
        .ok()
        .filter(|o| o.status.success())?;
    let line = String::from_utf8_lossy(&out.stdout);
    parse_ps_uid_lstart_comm(&line)
}

/// Pure parser for `ps -o uid=,lstart=,comm=` lines (`<uid> <Day> <Mon> <DD> <HH:MM:SS> <YYYY> <comm...>`).
pub fn parse_ps_uid_lstart_comm(line: &str) -> Option<(u32, String, String)> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut tokens = trimmed.split_whitespace();
    let uid: u32 = tokens.next()?.parse().ok()?;
    let mut birth_parts = Vec::with_capacity(5);
    for _ in 0..5 {
        birth_parts.push(tokens.next()?);
    }
    let birth = birth_parts.join(" ");
    let comm_rest = tokens.collect::<Vec<_>>().join(" ");
    if comm_rest.is_empty() {
        return None;
    }
    let comm = comm_rest
        .rsplit('/')
        .next()
        .unwrap_or(&comm_rest)
        .to_string();
    (!comm.is_empty()).then_some((uid, comm, birth))
}

pub fn proc_birth(pid: u32) -> String {
    proc_identity(pid).map(|(_, _, b)| b).unwrap_or_default()
}

/// Verify a lease holder PID is still alive. Uses exact `birth` matching when `/proc/<pid>` is
/// visible, and treats `kill(pid, 0) == EPERM` as alive so Linux `hidepid=invisible` does not
/// falsely discard another user's live lease entry.
pub fn is_lease_pid_alive(pid: u32, expected_birth: &str) -> bool {
    if pid <= 1 || pid > i32::MAX as u32 {
        return false;
    }
    // EPERM proves only that some process has this PID; its birth must still match.
    if unsafe { libc::kill(pid as i32, 0) } != 0
        && std::io::Error::last_os_error().raw_os_error() != Some(libc::EPERM)
    {
        return false;
    }
    // A failed ps probe is not proof of death. Keep the reservation until
    // the kernel reports ESRCH or we can prove that the PID was reused.
    expected_birth.is_empty()
        || proc_identity_for(pid, expected_birth)
            .is_none_or(|(_, _, birth)| birth == expected_birth)
}

/// Tri-state flock probe: `Some(true)` locked, `Some(false)` free, `None` unreadable/unknown.
pub fn probe_file_flocked(path: &Path) -> Option<bool> {
    let file = OpenOptions::new().read(true).open(path).ok()?;
    let fd = file.as_raw_fd();
    if unsafe { libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) } == 0 {
        unsafe { libc::flock(fd, libc::LOCK_UN) };
        Some(false)
    } else {
        Some(true)
    }
}

/// Read live, birth-verified lease entries from `state/ram-reservations.json`.
pub fn read_live_lease_entries(lock_root: &Path, target: &str) -> Vec<ActiveLeaseEntry> {
    let Ok(raw) = fs::read_to_string(lock_root.join(target).join("state/ram-reservations.json"))
    else {
        return Vec::new();
    };
    serde_json::from_str::<Vec<ActiveLeaseEntry>>(&raw)
        .unwrap_or_default()
        .into_iter()
        .filter_map(|mut e| {
            if !is_lease_pid_alive(e.pid, &e.birth) {
                // A setsid child may outlive its supervisor. Never attribute a
                // recycled supervisor PID to the surviving lease.
                let pid = e.child_pid?;
                let birth = e.child_birth.take()?;
                if !is_lease_pid_alive(pid, &birth) {
                    return None;
                }
                e.pid = pid;
                e.birth = birth;
                e.child_pid = None;
            }
            Some(e)
        })
        .collect()
}

pub fn read_lock_holders(
    lock_root: &Path,
    targets: &[String],
    private_patterns: &[String],
) -> (HashMap<String, ActiveLeaseSummary>, usize) {
    let mut map = HashMap::new();
    let mut total_waiting = 0usize;
    for target in targets {
        let tdir = lock_root.join(target);
        let active_lock = tdir.join("active.lock");
        let live_entries = read_live_lease_entries(lock_root, target);
        let locked = active_lock.exists() && probe_file_flocked(&active_lock).unwrap_or(false);
        let live_tickets = count_live_tickets(&tdir.join("tickets")).unwrap_or(0);
        let active_count = live_entries
            .iter()
            .filter(|e| e.uses_gpu)
            .count()
            .max(usize::from(locked));
        let waiting = live_tickets.saturating_sub(active_count);
        total_waiting += waiting;
        if !locked && live_entries.is_empty() {
            continue;
        }

        let holder = locked
            .then(|| fs::read_to_string(tdir.join("state/holder.json")).ok())
            .flatten()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            .filter(|v| {
                v.get("ticket")
                    .and_then(|t| t.as_str())
                    .is_some_and(|ticket| {
                        crate::queue::is_valid_ticket_filename(ticket)
                            && probe_file_flocked(&tdir.join("tickets").join(ticket)) == Some(true)
                    })
            });
        let mut active_pids = Vec::new();
        let mut push_pid = |p: u32| {
            if p > 1 && !active_pids.contains(&p) {
                active_pids.push(p);
            }
        };
        for e in &live_entries {
            push_pid(e.pid);
            if let Some(cp) = e.child_pid {
                if e.child_birth.as_deref().is_none_or(|b| {
                    b.is_empty() || proc_identity_for(cp, b).is_some_and(|(_, _, birth)| birth == b)
                }) {
                    push_pid(cp);
                }
            }
        }
        let holder_pid = holder
            .as_ref()
            .and_then(|v| v.get("pid")?.as_u64())
            .map(|n| n as u32);
        let holder_child_pid = holder
            .as_ref()
            .and_then(|v| v.get("child_pid")?.as_u64())
            .map(|n| n as u32);
        if locked {
            if let Some(p) = holder_pid {
                push_pid(p);
            }
            if let Some(cp) = holder_child_pid {
                push_pid(cp);
            }
        }

        let primary = live_entries
            .iter()
            .find(|e| e.uses_gpu)
            .or_else(|| live_entries.first());
        let owner = if !live_entries.is_empty() {
            let mut owners = Vec::new();
            for e in &live_entries {
                let (m, _) = mask_caller_label(&e.owner, private_patterns);
                if !owners.contains(&m) {
                    owners.push(m);
                }
            }
            owners.join(", ")
        } else {
            let raw = holder
                .as_ref()
                .and_then(|v| v.get("owner")?.as_str())
                .unwrap_or("locked");
            mask_caller_label(raw, private_patterns).0
        };
        let gpu_mode = if live_entries
            .iter()
            .any(|e| e.gpu_mode == GpuMode::Exclusive)
        {
            GpuMode::Exclusive
        } else if live_entries.iter().any(|e| e.gpu_mode == GpuMode::Shared) {
            GpuMode::Shared
        } else if let Some(s) = holder.as_ref().and_then(|v| v.get("gpu_mode")?.as_str()) {
            GpuMode::from_str(s).unwrap_or(GpuMode::Exclusive)
        } else {
            primary.map(|e| e.gpu_mode).unwrap_or(GpuMode::Exclusive)
        };
        let ram_gb = if !live_entries.is_empty() {
            live_entries.iter().map(|e| e.ram_gb).sum()
        } else {
            holder
                .as_ref()
                .and_then(|v| v.get("ram_gb")?.as_f64())
                .unwrap_or(0.0)
        };
        let lease_id = primary.map(|e| e.lease_id.clone()).or_else(|| {
            holder
                .as_ref()
                .and_then(|v| v.get("lease_id")?.as_str().map(str::to_string))
        });
        let cmd_hint = holder
            .as_ref()
            .and_then(|v| v.get("cmd")?.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str())
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .filter(|s| !s.is_empty());

        map.insert(
            target.clone(),
            ActiveLeaseSummary {
                target: target.clone(),
                owner,
                source: "flock".into(),
                gpu_mode,
                ram_gb,
                pid: primary.map(|e| e.pid).or(holder_pid),
                child_pid: primary.and_then(|e| e.child_pid).or(holder_child_pid),
                active_pids,
                lease_id,
                cmd_hint,
                waiting_tickets: waiting,
            },
        );
    }
    (map, total_waiting)
}

fn count_live_tickets(tickets_dir: &Path) -> Option<usize> {
    let entries = fs::read_dir(tickets_dir).ok()?;
    let mut n = 0;
    for e in entries.flatten() {
        let name = e.file_name();
        let Some(s) = name.to_str() else { continue };
        if s.ends_with(".json")
            && !s.starts_with('.')
            && probe_file_flocked(&e.path()) == Some(true)
        {
            n += 1;
        }
    }
    Some(n)
}

/// RAM macOS can hand out without compressing or swapping: free pages, file cache, and purgeable
/// memory. `free` excludes speculative pages, which are file cache already.
///
/// Added up directly. Subtracting anonymous, wired and compressed pages from the total counted
/// some pages twice, which hid 15 GB of a busy 275 GB Mac and held jobs back for no reason.
pub(crate) fn mac_available_bytes(
    free: u64,
    file_backed: u64,
    purgeable: u64,
    page_size: u64,
    total_bytes: u64,
) -> u64 {
    free.saturating_add(file_backed)
        .saturating_add(purgeable)
        .saturating_mul(page_size)
        .min(total_bytes)
}

/// `(used, available)` RAM in GB from `vm_stat` output; `None` unless every counter is present.
pub fn parse_mac_vm_stat(vm_stat_out: &str, total_bytes: u64) -> Option<(f64, f64)> {
    if total_bytes == 0 {
        return None;
    }
    let page_size = vm_stat_out
        .split_once("page size of ")?
        .1
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    let pages = |key: &str| -> Option<u64> {
        vm_stat_out.lines().find_map(|line| {
            let (name, count) = line.split_once(':')?;
            (name.trim() == key)
                .then(|| count.trim().trim_end_matches('.').parse().ok())
                .flatten()
        })
    };
    let available = mac_available_bytes(
        pages("Pages free")?,
        pages("File-backed pages")?,
        pages("Pages purgeable")?,
        page_size,
        total_bytes,
    );
    Some((bytes_to_gb(total_bytes - available), bytes_to_gb(available)))
}

pub fn parse_mac_ioreg_metal(ioreg_out: &str) -> (Option<f64>, Option<f64>) {
    for line in ioreg_out.lines() {
        if line.contains("PerformanceStatistics") {
            let extract = |key: &str| -> Option<u64> {
                let pos = line.find(key)?;
                line[pos + key.len()..]
                    .chars()
                    .take_while(|c| c.is_ascii_digit())
                    .collect::<String>()
                    .parse()
                    .ok()
            };
            return (
                extract("\"Device Utilization %\"=").map(|v| v as f64),
                extract("\"Alloc system memory\"=").map(bytes_to_gb),
            );
        }
    }
    (None, None)
}

pub fn parse_proc_meminfo(meminfo: &str) -> Option<(f64, f64, f64)> {
    let (mut total, mut avail, mut free) = (0u64, None, 0u64);
    for line in meminfo.lines() {
        let mut p = line.split_whitespace();
        let (Some(k), Some(v)) = (p.next(), p.next().and_then(|s| s.parse::<u64>().ok())) else {
            continue;
        };
        match k {
            "MemTotal:" => total = v,
            "MemAvailable:" => avail = Some(v),
            "MemFree:" => free = v,
            _ => {}
        }
    }
    if total == 0 {
        return None;
    }
    let avail = avail.unwrap_or(free);
    if avail > total {
        return None;
    }
    Some((
        kib_to_gb(total),
        kib_to_gb(total.saturating_sub(avail)),
        kib_to_gb(avail),
    ))
}

/// Parsed GPU telemetry from `nvidia-smi --query-gpu=name,utilization.gpu,temperature.gpu,power.draw[,memory.used,memory.total]`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct NvidiaGpuTelemetry {
    pub util_pct: Option<f64>,
    pub temp_c: Option<f64>,
    pub power_w: Option<f64>,
    pub mem_used_mib: Option<u64>,
    pub mem_total_mib: Option<u64>,
}

fn parse_nvidia_mib_field(s: &str) -> Option<u64> {
    let trimmed = s.trim();
    if trimmed.is_empty() || trimmed.starts_with('[') {
        return None;
    }
    if let Ok(v) = trimmed.parse::<u64>() {
        return Some(v);
    }
    let f = trimmed.parse::<f64>().ok()?;
    (f.is_finite() && f >= 0.0 && f <= u64::MAX as f64).then(|| f.round() as u64)
}

/// Parse 4-column (legacy) or 6-column (`+ memory.used, memory.total`) `nvidia-smi --query-gpu` CSV.
/// When multiple un-filtered GPU lines are present, `util/temp/power` come from the first GPU while
/// `mem_used_mib`/`mem_total_mib` sum across all reported GPUs so un-indexed multi-GPU checks fail closed.
pub fn parse_nvidia_gpu_csv_full(csv: &str) -> NvidiaGpuTelemetry {
    let mut out = NvidiaGpuTelemetry::default();
    let mut saw_row = false;
    for line in csv.lines().map(str::trim).filter(|l| !l.is_empty()) {
        let c: Vec<&str> = line.split(',').map(str::trim).collect();
        if c.len() < 4 {
            continue;
        }
        let p = |s: &str| s.parse::<f64>().ok().filter(|v| v.is_finite());
        if !saw_row {
            out.util_pct = p(c[1]);
            out.temp_c = p(c[2]);
            out.power_w = p(c[3]);
            saw_row = true;
        }
        if c.len() >= 5 {
            if let Some(used) = parse_nvidia_mib_field(c[4]) {
                out.mem_used_mib = Some(out.mem_used_mib.unwrap_or(0).saturating_add(used));
            }
        }
        if c.len() >= 6 {
            if let Some(total) = parse_nvidia_mib_field(c[5]) {
                out.mem_total_mib = Some(out.mem_total_mib.unwrap_or(0).saturating_add(total));
            }
        }
    }
    out
}

pub fn parse_nvidia_gpu_csv(csv: &str) -> (Option<f64>, Option<f64>, Option<f64>) {
    let t = parse_nvidia_gpu_csv_full(csv);
    (t.util_pct, t.temp_c, t.power_w)
}

/// Build `nvidia-smi` argv for GPU telemetry, scoping strictly with `-i <selector>` when configured.
pub fn nvidia_smi_gpu_args(node_cfg: &NodeConfig) -> Vec<String> {
    let mut args = Vec::with_capacity(4);
    if let Some(sel) = node_cfg.gpu_selector() {
        args.push("-i".into());
        args.push(sel);
    }
    args.push(
        "--query-gpu=name,utilization.gpu,temperature.gpu,power.draw,memory.used,memory.total"
            .into(),
    );
    args.push("--format=csv,noheader,nounits".into());
    args
}

/// Build `nvidia-smi` argv for compute-app listing, scoping strictly with `-i <selector>` when configured.
pub fn nvidia_smi_apps_args(node_cfg: &NodeConfig) -> Vec<String> {
    let mut args = Vec::with_capacity(4);
    if let Some(sel) = node_cfg.gpu_selector() {
        args.push("-i".into());
        args.push(sel);
    }
    args.push("--query-compute-apps=pid,process_name,used_memory".into());
    args.push("--format=csv,noheader,nounits".into());
    args
}

/// Strictly single-quote-free Linux NVIDIA remote telemetry probe snippet (optionally scoped with `-i`).
pub fn linux_nvidia_remote_probe_cmd(gpu_selector: Option<&str>) -> String {
    let i_flag = gpu_selector
        .map(str::trim)
        .filter(|s| is_safe_gpu_selector(s))
        .map(|s| format!(" -i {s}"))
        .unwrap_or_default();
    format!(
        r#"gpu=$(nvidia-smi{i_flag} --query-gpu=name,utilization.gpu,temperature.gpu,power.draw,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null) && apps=$(nvidia-smi{i_flag} --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits 2>/dev/null) || {{ gpu=""; apps=""; }}; printf "%s\n@@APPS@@\n%s\n@@CGROUPS@@\n" "$gpu" "$apps"; for p in $(printf "%s\n" "$apps" | cut -d, -f1 | tr -dc "0-9\n"); do [ -n "$p" ] && {{ cg=$(tr "\n" " " < "/proc/$p/cgroup" 2>/dev/null || true); printf "%s %s\n" "$p" "$cg"; }}; done; echo "@@MEM@@"; head -n 6 /proc/meminfo; {}"#,
        cpu::REMOTE_PROBE
    )
}

/// An empty app list only proves idleness after both queries completed.
pub(crate) fn complete_gpu_probe(csv: &str) -> bool {
    !csv.trim().is_empty() && csv.lines().filter(|s| !s.trim().is_empty()).all(|row| {
        let mut fields = row.split(',').map(str::trim).skip(4);
        match (fields.next(), fields.next()) {
            (Some("[N/A]"), Some("[N/A]")) | (Some("N/A"), Some("N/A")) => true,
            (Some(used), Some(total)) => matches!((parse_nvidia_mib_field(used), parse_nvidia_mib_field(total)), (Some(u), Some(t)) if t > 0 && u <= t),
            _ => false,
        }
    })
}

/// Strictly single-quote-free Linux NVIDIA remote preflight snippet (GPU VRAM + compute apps, optionally `-i`).
pub fn linux_nvidia_remote_preflight_cmd(gpu_selector: Option<&str>) -> String {
    let i_flag = gpu_selector
        .map(str::trim)
        .filter(|s| is_safe_gpu_selector(s))
        .map(|s| format!(" -i {s}"))
        .unwrap_or_default();
    format!(
        r#"nvidia-smi{i_flag} --query-gpu=name,utilization.gpu,temperature.gpu,power.draw,memory.used,memory.total --format=csv,noheader,nounits && echo "@@APPS@@" && nvidia-smi{i_flag} --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits"#
    )
}

/// Format a MiB value reported by `nvidia-smi` as decimal GB or MB (never binary GiB/MiB).
pub fn format_decimal_vram_from_mib(mib: u64) -> String {
    let gb = mib_to_gb(mib);
    if gb < 1.0 {
        format!("{:.0} MB", gb * 1000.0)
    } else {
        format!("{gb:.1} GB")
    }
}

fn gb_to_mib_approx(gb: f64) -> u64 {
    if !gb.is_finite() || gb <= 0.0 {
        return 0;
    }
    ((gb * 1_000_000_000.0) / 1_048_576.0).round() as u64
}

fn gpu_display_tag(node_cfg: &NodeConfig) -> String {
    if let Some(idx) = node_cfg.gpu_index {
        format!("GPU {idx}")
    } else if let Some(bus) = node_cfg
        .gpu_pci_bus_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        format!("GPU {bus}")
    } else {
        "GPU".to_string()
    }
}

/// Detect external/manual CUDA activity from either unleased visible compute-app PIDs OR
/// per-GPU VRAM exceeding `external_gpu_mem_mb` when no active Keel GPU lease owns the node
/// (defeats Linux `hidepid` cross-user PID hiding).
pub fn detect_nvidia_external_busy(
    node_cfg: &NodeConfig,
    apps: &[ComputeApp],
    mem_used_mib: Option<u64>,
    mem_total_mib: Option<u64>,
    lease: Option<&ActiveLeaseSummary>,
    pause_window_open: bool,
) -> Option<String> {
    if let Some(a) = apps.iter().find(|a| !a.leased) {
        return Some(match node_cfg.gpu_index {
            Some(idx) => format!(
                "external/manual CUDA job {} (GPU {idx}, pid {}, {:.1} GB)",
                a.process_name, a.pid, a.memory_gb
            ),
            None => match node_cfg
                .gpu_pci_bus_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                Some(bus) => format!(
                    "external/manual CUDA job {} (GPU {bus}, pid {}, {:.1} GB)",
                    a.process_name, a.pid, a.memory_gb
                ),
                None => format!(
                    "external/manual CUDA job {} (pid {}, {:.1} GB)",
                    a.process_name, a.pid, a.memory_gb
                ),
            },
        });
    }

    let threshold_mib = node_cfg.effective_external_gpu_mem_mb();
    if threshold_mib == 0 {
        return None;
    }
    let used_mib = mem_used_mib?;
    let has_gpu_lease = lease.is_some_and(|l| l.gpu_mode != GpuMode::None);
    if has_gpu_lease {
        return None;
    }

    let resident_allowance_mib = if !pause_window_open {
        let visible_resident_gb: f64 = apps
            .iter()
            .filter(|a| a.leased && a.attribution == "resident/service")
            .map(|a| a.memory_gb)
            .sum();
        gb_to_mib_approx(visible_resident_gb)
    } else {
        0
    };
    let unaccounted_mib = used_mib.saturating_sub(resident_allowance_mib);
    if unaccounted_mib <= threshold_mib {
        return None;
    }

    let gpu_tag = gpu_display_tag(node_cfg);
    let used_str = format_decimal_vram_from_mib(used_mib);
    let thresh_str = format_decimal_vram_from_mib(threshold_mib);
    let total_part = mem_total_mib
        .filter(|&t| t > 0)
        .map(|t| format!(" / {}", format_decimal_vram_from_mib(t)))
        .unwrap_or_default();
    if resident_allowance_mib > 0 {
        let unacc_str = format_decimal_vram_from_mib(unaccounted_mib);
        Some(format!(
            "external/manual {gpu_tag} VRAM in use ({used_str}{total_part}, {unacc_str} unattributed > threshold {thresh_str}; no active Keel lease)"
        ))
    } else {
        Some(format!(
            "external/manual {gpu_tag} VRAM in use ({used_str}{total_part}, threshold {thresh_str}; no active Keel lease)"
        ))
    }
}

/// Accurate per-PID CUDA attribution distinguishing resident services, leased jobs (local PID/tree or remote scope),
/// and concurrent unleased/manual jobs. Pass `is_remote = true` for nodes probed over SSH: remote PID numbers
/// never coincide with the local lease-holder PIDs, and GPU work is typically dockerized (opaque cgroup + PID
/// namespaces), so remote attribution additionally falls back to lease policy — a verified active exclusive/shared
/// GPU lease on that node covers its non-resident compute apps — while `gpu_mode == None` leases and unleased
/// nodes still hard-fail to `external/manual`.
pub fn parse_nvidia_apps_csv(
    csv: &str,
    resident_patterns: &[&str],
    pause_window_open: bool,
    lease: Option<&ActiveLeaseSummary>,
    pid_cgroups: &HashMap<u32, String>,
    is_remote: bool,
) -> Vec<ComputeApp> {
    parse_nvidia_apps_csv_with_pids(
        csv,
        resident_patterns,
        pause_window_open,
        lease,
        pid_cgroups,
        None,
        is_remote,
    )
}

/// Same as `parse_nvidia_apps_csv`, accepting an optional pre-expanded set of local leased PIDs
/// (supervisor + setsid child + descendants) for standalone local Linux NVIDIA machines.
pub fn parse_nvidia_apps_csv_with_pids(
    csv: &str,
    resident_patterns: &[&str],
    pause_window_open: bool,
    lease: Option<&ActiveLeaseSummary>,
    pid_cgroups: &HashMap<u32, String>,
    local_leased_pids: Option<&HashSet<u32>>,
    is_remote: bool,
) -> Vec<ComputeApp> {
    let mut raw_rows = Vec::new();
    for line in csv.lines().map(str::trim) {
        if line.is_empty() || line.starts_with('[') || line.contains("No running") {
            continue;
        }
        let cols: Vec<&str> = line.split(',').map(str::trim).collect();
        if cols.len() < 3 {
            continue;
        }
        let Ok(pid) = cols[0].parse::<u32>() else {
            continue;
        };
        let proc_name = cols[1].to_string();
        let mem_gb = (mib_to_gb(cols[2].parse::<u64>().unwrap_or(0)) * 100.0).round() / 100.0;
        raw_rows.push((pid, proc_name, mem_gb));
    }

    let expected_scopes: Vec<String> = lease
        .and_then(|l| l.lease_id.as_ref())
        .map(|id| vec![format!("keel-{id}.scope"), format!("fleet-{id}.scope")])
        .unwrap_or_default();

    let mut apps = Vec::with_capacity(raw_rows.len());
    for (pid, proc_name, memory_gb) in raw_rows {
        let is_resident = !pause_window_open
            && !resident_patterns.is_empty()
            && resident_patterns.iter().any(|pat| proc_name.contains(pat));

        let (leased, attribution) = if is_resident {
            (true, "resident/service".to_string())
        } else if let Some(l) = lease {
            // Only match local PIDs/trees on standalone local Linux hosts (never match local PIDs against remote nodes).
            let pid_matches_local = !is_remote
                && local_leased_pids.is_some_and(|set| {
                    set.contains(&pid)
                        || l.active_pids.contains(&pid)
                        || l.pid == Some(pid)
                        || l.child_pid == Some(pid)
                });
            let cgroup = pid_cgroups.get(&pid).map(String::as_str).unwrap_or("");
            let scope_confirmed =
                !cgroup.is_empty() && expected_scopes.iter().any(|sc| cgroup.contains(sc));
            let cmd_hint_confirmed = {
                let proc_base = proc_name.rsplit('/').next().unwrap_or(&proc_name);
                !proc_base.is_empty()
                    && l.cmd_hint.as_deref().is_some_and(|h| {
                        h.split_whitespace().any(|tok| {
                            let tok_base = tok.rsplit('/').next().unwrap_or(tok);
                            tok_base == proc_base
                        })
                    })
            };
            // Positive local PID/cgroup-scope matches always win. The cmd-hint match stays a
            // legacy fallback for id-less leases only; modern (id-bearing) leases use PID/scope
            // attribution locally and the remote lease policy on SSH-probed nodes.
            let is_confirmed_leased = pid_matches_local
                || scope_confirmed
                || (expected_scopes.is_empty() && cmd_hint_confirmed)
                || (is_remote && l.gpu_mode != GpuMode::None);
            if is_confirmed_leased {
                (true, l.owner.clone())
            } else {
                (false, "external/manual".to_string())
            }
        } else {
            (false, "external/manual".to_string())
        };

        apps.push(ComputeApp {
            pid,
            process_name: proc_name,
            memory_gb,
            leased,
            attribution,
        });
    }
    apps
}

pub fn parse_prometheus_metrics(text: &str) -> HashMap<String, f64> {
    let mut m = HashMap::new();
    for line in text.lines().map(str::trim) {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut p = line.split_whitespace();
        let Some(k) = p.next() else { continue };
        let Some(v) = p
            .next()
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0 && *v <= i64::MAX as f64)
        else {
            continue;
        };
        m.insert(k.to_string(), v);
    }
    m
}

/// Expand leased root PIDs (supervisors + spawned children) across process groups and `ppid` descendants.
pub fn collect_descendant_pids(roots: &[u32], pid_ppid_pgid: &[(u32, u32, u32)]) -> HashSet<u32> {
    let mut leased: HashSet<u32> = roots.iter().copied().filter(|&p| p > 1).collect();
    while !leased.is_empty() {
        let mut added = false;
        for &(pid, ppid, pgid) in pid_ppid_pgid {
            if pid > 1
                && !leased.contains(&pid)
                && (leased.contains(&ppid) || (pgid > 1 && leased.contains(&pgid)))
            {
                leased.insert(pid);
                added = true;
            }
        }
        if !added {
            break;
        }
    }
    leased
}

/// Detect unleased Metal/GPU processes on macOS (`ps -axo pid=,pgid=,rss=,args=`).
#[allow(clippy::too_many_arguments)]
pub fn detect_mac_external_gpu_apps(
    ps_out: &str,
    resident_patterns: &[&str],
    gpu_hints: &[String],
    lease: Option<&ActiveLeaseSummary>,
    gpu_util_pct: Option<f64>,
    metal_alloc_gb: Option<f64>,
    resident_baseline_gb: f64,
    any_mac_service_running: bool,
) -> (Vec<ComputeApp>, Option<String>) {
    detect_mac_external_gpu_apps_impl(
        ps_out,
        false,
        resident_patterns,
        gpu_hints,
        lease,
        gpu_util_pct,
        metal_alloc_gb,
        resident_baseline_gb,
        any_mac_service_running,
    )
}

/// Detect unleased Metal/GPU processes on macOS with `ppid` tree (`ps -axo pid=,ppid=,pgid=,rss=,args=`).
#[allow(clippy::too_many_arguments)]
pub fn detect_mac_external_gpu_apps_with_tree(
    ps_out: &str,
    resident_patterns: &[&str],
    gpu_hints: &[String],
    lease: Option<&ActiveLeaseSummary>,
    gpu_util_pct: Option<f64>,
    metal_alloc_gb: Option<f64>,
    resident_baseline_gb: f64,
    any_mac_service_running: bool,
) -> (Vec<ComputeApp>, Option<String>) {
    detect_mac_external_gpu_apps_impl(
        ps_out,
        true,
        resident_patterns,
        gpu_hints,
        lease,
        gpu_util_pct,
        metal_alloc_gb,
        resident_baseline_gb,
        any_mac_service_running,
    )
}

#[allow(clippy::too_many_arguments)]
fn detect_mac_external_gpu_apps_impl(
    ps_out: &str,
    has_ppid: bool,
    resident_patterns: &[&str],
    gpu_hints: &[String],
    lease: Option<&ActiveLeaseSummary>,
    gpu_util_pct: Option<f64>,
    metal_alloc_gb: Option<f64>,
    resident_baseline_gb: f64,
    any_mac_service_running: bool,
) -> (Vec<ComputeApp>, Option<String>) {
    let mut rows: Vec<(u32, u32, u32, u64, String)> = Vec::new();
    for line in ps_out.lines().map(str::trim).filter(|l| !l.is_empty()) {
        let mut p = line.split_whitespace();
        let Some(pid) = p.next().and_then(|s| s.parse().ok()) else {
            continue;
        };
        let ppid = if has_ppid {
            let Some(v) = p.next().and_then(|s| s.parse().ok()) else {
                continue;
            };
            v
        } else {
            0
        };
        let Some(pgid) = p.next().and_then(|s| s.parse().ok()) else {
            continue;
        };
        let Some(rss_kib) = p.next().and_then(|s| s.parse().ok()) else {
            continue;
        };
        rows.push((pid, ppid, pgid, rss_kib, p.collect::<Vec<_>>().join(" ")));
    }
    let roots: Vec<u32> = lease
        .map(|l| {
            l.active_pids
                .iter()
                .copied()
                .chain(l.pid)
                .chain(l.child_pid)
                .filter(|&p| p > 1)
                .collect()
        })
        .unwrap_or_default();
    let tree: Vec<(u32, u32, u32)> = rows
        .iter()
        .map(|&(pid, ppid, pgid, _, _)| (pid, ppid, pgid))
        .collect();
    let leased_pids = collect_descendant_pids(&roots, &tree);

    let mut apps = Vec::new();
    let my_pid = std::process::id();
    for &(pid, _, pgid, rss_kib, ref args) in &rows {
        if pid == my_pid || resident_patterns.iter().any(|p| args.contains(p)) {
            continue;
        }
        let low = args.to_ascii_lowercase();
        if !gpu_hints
            .iter()
            .any(|h| low.contains(&h.to_ascii_lowercase()))
        {
            continue;
        }
        let short = command_name(args).to_string();
        let is_leased = lease.is_some()
            && (leased_pids.contains(&pid) || (pgid > 1 && leased_pids.contains(&pgid)));
        // Leased rows keep their attribution. An unleased row only counts as external when its
        // own command line is local GPU work, not Keel itself, a remote client or a reference to
        // work that runs elsewhere.
        if !is_leased && runs_only_remote_work(pid, args, &low, gpu_hints, has_ppid, &rows) {
            continue;
        }
        let attribution = if is_leased {
            lease
                .map(|l| l.owner.clone())
                .unwrap_or_else(|| "leased".into())
        } else {
            "external/manual".into()
        };
        apps.push(ComputeApp {
            pid,
            process_name: short,
            memory_gb: (kib_to_gb(rss_kib) * 100.0).round() / 100.0,
            leased: is_leased,
            attribution,
        });
    }

    if let Some(u) = apps.iter().find(|a| !a.leased) {
        return (
            apps.clone(),
            Some(format!(
                "external/manual GPU process {} (pid {}, {:.1} GB)",
                u.process_name, u.pid, u.memory_gb
            )),
        );
    }
    if lease.is_none() {
        if !any_mac_service_running {
            if let Some(util) = gpu_util_pct.filter(|&u| u >= 35.0) {
                return (
                    apps,
                    Some(format!(
                        "external/manual GPU utilization {util:.0}% (no active lease)"
                    )),
                );
            }
        }
        if let Some(alloc) = metal_alloc_gb
            .filter(|&a| resident_baseline_gb > 0.0 && a > resident_baseline_gb + 40.0)
        {
            return (apps, Some(format!("external/manual GPU memory {alloc:.1} GB above baseline {resident_baseline_gb:.0} GB")));
        }
    }
    (apps, None)
}

/// One `ps -axo pid,ppid,pgid,rss,args` row.
type PsRow = (u32, u32, u32, u64, String);

/// argv[0] names of the Keel CLI itself (`fleet` is its legacy symlink alias). Keel only
/// supervises — local jobs run under its lease, remote jobs elsewhere — so an unleased Keel
/// process is never an external GPU workload.
const KEEL_CLI_NAMES: &[&str] = &["keel", "fleet"];
/// Remote-shell and file-transfer clients: their command line only names remote commands or paths.
const REMOTE_CLIENT_NAMES: &[&str] = &["ssh", "scp", "sftp", "rsync"];
/// Shells whose `-c` argument is a command line.
const SHELL_NAMES: &[&str] = &[
    "sh", "bash", "zsh", "dash", "ksh", "ash", "fish", "csh", "tcsh",
];
/// Wrappers that pass the rest of the command line through to the program they start.
const PASS_THROUGH_NAMES: &[&str] = &[
    "env",
    "nohup",
    "nice",
    "sudo",
    "time",
    "exec",
    "command",
    "builtin",
    "noglob",
    "caffeinate",
    "setsid",
];
/// Agent CLIs that only run GPU work through the child commands they start.
const AGENT_NAMES: &[&str] = &["omp", "claude", "codex", "agy"];
/// Shell control operators and reserved words after which the next word starts a new command.
const COMMAND_SEPARATORS: &[&str] = &[
    "&&", "||", ";", ";;", "|", "|&", "&", "(", ")", "{", "}", "!", "if", "then", "elif", "else",
    "while", "until", "for", "do", "done", "case", "esac", "fi",
];

fn is_keel_or_remote_client(name: &str) -> bool {
    KEEL_CLI_NAMES.contains(&name) || REMOTE_CLIENT_NAMES.contains(&name)
}

/// Basename of the first word of a `ps` command line.
fn command_name(args: &str) -> &str {
    args.split_whitespace()
        .next()
        .unwrap_or("gpu-proc")
        .rsplit('/')
        .next()
        .unwrap_or("gpu-proc")
}

fn is_launcher(name: &str) -> bool {
    SHELL_NAMES.contains(&name) || PASS_THROUGH_NAMES.contains(&name) || AGENT_NAMES.contains(&name)
}

/// Whether an unleased row that matches a GPU hint still runs nothing on the local GPU: it is
/// Keel, a remote client or an agent CLI itself (each only starts other processes, which are
/// judged on their own rows), every hint sits inside a Keel or remote-client command line
/// embedded in its arguments, or it is a shell or wrapper whose live descendants are only those.
fn runs_only_remote_work(
    pid: u32,
    args: &str,
    low: &str,
    gpu_hints: &[String],
    has_ppid: bool,
    rows: &[PsRow],
) -> bool {
    let name = command_name(args);
    if is_keel_or_remote_client(name) || AGENT_NAMES.contains(&name) {
        return true;
    }
    // Blank out the embedded Keel / remote-client command lines and look for a surviving hint.
    let mut masked = low.as_bytes().to_vec();
    for (start, end) in remote_command_spans(args) {
        masked[start..end].fill(b' ');
    }
    let hint_survives = gpu_hints.iter().any(|h| {
        let h = h.to_ascii_lowercase();
        h.is_empty() || masked.windows(h.len()).any(|w| w == h.as_bytes())
    });
    !hint_survives || (has_ppid && launcher_runs_only_remote_work(pid, args, rows))
}

/// Byte spans of a flat `ps` command line (`ps -o args=`) that are Keel or remote-client
/// command lines.
///
/// `ps` joins arguments with single spaces, so quoting is lost and the line is traced word by
/// word: a command starts at the first word, after a shell separator, after a launcher's `--`
/// or after a shell's `-c`, skipping `NAME=value` prefixes and pass-through wrappers. A Keel or
/// remote-client command then extends to the next separator. Words behind a separator that was
/// quoted on the remote side (`ssh host 'cd x && serve --gpu 0'`) stay outside every span.
fn remote_command_spans(args: &str) -> Vec<(usize, usize)> {
    let mut words: Vec<(usize, usize)> = Vec::new(); // [start, end) of each word
    let mut start = None;
    for (i, ch) in args.char_indices() {
        if ch.is_whitespace() {
            if let Some(s) = start.take() {
                words.push((s, i));
            }
        } else if start.is_none() {
            start = Some(i);
        }
    }
    if let Some(s) = start {
        words.push((s, args.len()));
    }
    let word = |k: usize| &args[words[k].0..words[k].1];

    let mut spans = Vec::new();
    let mut k = 0; // first word of the command being traced
    while k < words.len() {
        let first = k;
        k = command_word(args, &words, k);
        if k >= words.len() {
            break;
        }
        let name = command_name(word(k));
        if is_keel_or_remote_client(name) {
            let end = (k + 1..words.len())
                .find(|&j| COMMAND_SEPARATORS.contains(&word(j)))
                .unwrap_or(words.len());
            let stop = if end < words.len() {
                words[end].0
            } else {
                args.len()
            };
            spans.push((words[first].0, stop));
            k = end + 1;
            continue;
        }
        let is_boundary = |j: usize| {
            COMMAND_SEPARATORS.contains(&word(j))
                || (is_launcher(name) && word(j) == "--")
                || (SHELL_NAMES.contains(&name) && is_shell_command_flag(word(j)))
        };
        let Some(next) = (k + 1..words.len()).find(|&j| is_boundary(j)) else {
            break;
        };
        k = next + 1;
    }
    spans
}

/// Index of the word commanding the command that starts at `k`, behind `NAME=value` prefixes
/// and pass-through wrappers together with their options.
fn command_word(args: &str, words: &[(usize, usize)], mut k: usize) -> usize {
    let word = |k: usize| &args[words[k].0..words[k].1];
    while k < words.len() {
        if is_env_assignment(word(k)) {
            k += 1;
        } else if PASS_THROUGH_NAMES.contains(&command_name(word(k))) {
            k += 1;
            while k < words.len() && word(k).starts_with('-') && word(k) != "--" {
                k += 1;
            }
            if k < words.len() && word(k) == "--" {
                k += 1;
            }
        } else {
            break;
        }
    }
    k
}

/// `NAME=value` prefix of a command.
fn is_env_assignment(word: &str) -> bool {
    match word.split_once('=') {
        Some((name, _)) => {
            let mut bytes = name.bytes();
            matches!(bytes.next(), Some(b) if b.is_ascii_alphabetic() || b == b'_')
                && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
        }
        None => false,
    }
}

/// A shell's command-line flag, also clustered with others (`bash -lc`).
fn is_shell_command_flag(word: &str) -> bool {
    word.strip_prefix('-').is_some_and(|flags| {
        !flags.starts_with('-')
            && flags.contains('c')
            && flags.bytes().all(|b| b.is_ascii_alphabetic())
    })
}

/// Whether a launcher (shell, wrapper or agent CLI) is running nothing but remote work right
/// now: every live descendant is a Keel process, a remote client or another such launcher, with
/// at least one Keel or remote client among them. Settles hint text that `ps` flattened behind
/// a quoted `&&`.
fn launcher_runs_only_remote_work(pid: u32, args: &str, rows: &[PsRow]) -> bool {
    if !is_launcher(command_name(args)) {
        return false;
    }
    let mut pending = vec![pid];
    let mut seen: HashSet<u32> = [pid].into_iter().collect();
    let mut saw_remote = false;
    while let Some(parent) = pending.pop() {
        for &(child, child_ppid, _, _, ref child_args) in rows {
            if child_ppid != parent || !seen.insert(child) {
                continue;
            }
            let name = command_name(child_args);
            let is_keel = KEEL_CLI_NAMES.contains(&name);
            if REMOTE_CLIENT_NAMES.contains(&name) {
                saw_remote = true;
            } else if is_keel || is_launcher(name) {
                // Keel only supervises, so keep walking into whatever it or a launcher started.
                saw_remote |= is_keel;
                pending.push(child);
            } else {
                return false;
            }
        }
    }
    saw_remote
}

async fn http_get_text(
    client: &Client<HttpConnector, Empty<Bytes>>,
    url: &str,
    timeout_ms: u64,
) -> Option<String> {
    let req = hyper::Request::builder()
        .method("GET")
        .uri(url.parse::<hyper::Uri>().ok()?)
        .body(Empty::<Bytes>::new())
        .ok()?;
    let resp = tokio::time::timeout(Duration::from_millis(timeout_ms), client.request(req))
        .await
        .ok()?
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let body = tokio::time::timeout(
        Duration::from_millis(timeout_ms),
        resp.into_body().collect(),
    )
    .await
    .ok()?
    .ok()?;
    Some(String::from_utf8_lossy(&body.to_bytes()).to_string())
}

pub fn parse_v1_models_id(raw: &str) -> Option<String> {
    serde_json::from_str::<serde_json::Value>(raw)
        .ok()?
        .get("data")?
        .as_array()?
        .first()?
        .get("id")?
        .as_str()
        .map(str::to_string)
}

pub fn parse_service_snapshot(
    svc: &ServiceConfig,
    metric_keys: &MetricKeyConfig,
    health_raw: Option<&str>,
    models_raw: Option<&str>,
    metrics_raw: Option<&str>,
    gw_raw: Option<&str>,
) -> ModelServiceSnapshot {
    let mut snap = ModelServiceSnapshot {
        name: svc.name.clone(),
        node: svc.node.clone(),
        port: svc.port,
        healthy: false,
        model_id: None,
        max_batch_size: None,
        running: 0,
        waiting: 0,
        decode_tok_s: 0.0,
        prefill_tok_s: 0.0,
        prompt_tokens_total: None,
        cached_tokens_total: None,
        generation_tokens_total: None,
        cache_hit_pct: None,
        memory_active_gb: None,
        gateway_stats: gw_raw.and_then(|s| serde_json::from_str::<GatewayStats>(s).ok()),
    };

    if let Some(v) = health_raw.and_then(|r| serde_json::from_str::<serde_json::Value>(r).ok()) {
        snap.healthy = matches!(
            v.get("status").and_then(|x| x.as_str()),
            Some("ok" | "healthy")
        ) || v.get("ok").and_then(|x| x.as_bool()) == Some(true);
        snap.model_id = v
            .get("model")
            .and_then(|x| x.as_str())
            .map(str::to_string)
            .or_else(|| {
                v.get("model_ids")
                    .and_then(|a| a.as_array())
                    .and_then(|a| a.first())
                    .and_then(|x| x.as_str())
                    .map(str::to_string)
            });
        snap.max_batch_size = v
            .get("max_batch_size")
            .and_then(|x| x.as_u64())
            .map(|n| n as usize);
        let bounded_u64 = |k: &str| {
            v.get(k)
                .and_then(|x| x.as_u64())
                .filter(|&n| n <= i64::MAX as u64)
        };
        snap.prompt_tokens_total = bounded_u64("prompt_tokens_total");
        snap.cached_tokens_total = bounded_u64("cached_tokens_total");
        snap.generation_tokens_total = bounded_u64("generation_tokens_total");
        let active_mem = v
            .get("memory")
            .and_then(|m| m.get("active"))
            .and_then(|x| x.as_u64())
            .filter(|&n| n > 0)
            .or_else(|| {
                // Engine-pool resident-model memory (oMLX /health shape).
                v.get("engine_pool")
                    .and_then(|m| m.get("current_model_memory"))
                    .and_then(|x| x.as_u64())
                    .filter(|&n| n > 0)
            });
        if let Some(mem) = active_mem {
            snap.memory_active_gb = Some((bytes_to_gb(mem) * 100.0).round() / 100.0);
        }
        if let Some(live) = v.get("live") {
            snap.running = live
                .get("connections")
                .and_then(|x| x.as_u64())
                .unwrap_or(0) as usize;
            snap.waiting = live.get("waiting").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
            snap.decode_tok_s = live
                .get("decode_tokens_per_second")
                .and_then(|x| x.as_f64())
                .filter(|n| n.is_finite())
                .unwrap_or(0.0);
            snap.prefill_tok_s = live
                .get("prefill_tokens_per_second")
                .and_then(|x| x.as_f64())
                .filter(|n| n.is_finite())
                .unwrap_or(0.0);
        }
    }

    if let Some(discovered) = models_raw.and_then(parse_v1_models_id) {
        if snap.model_id.is_none() {
            snap.model_id = Some(discovered);
        }
        snap.healthy = true;
    }

    if snap.healthy {
        if let Some(mraw) = metrics_raw {
            let m = parse_prometheus_metrics(mraw);
            let lookup = |keys: &[String]| -> Option<f64> {
                keys.iter().find_map(|k| {
                    m.get(k).copied().or_else(|| {
                        m.iter()
                            .find(|(mk, _)| mk.ends_with(&format!(":{k}")))
                            .map(|(_, v)| *v)
                    })
                })
            };
            if let Some(r) = lookup(&metric_keys.requests_running) {
                snap.running = r as usize;
            }
            if let Some(w) = lookup(&metric_keys.requests_waiting) {
                snap.waiting = w as usize;
            }
            if let Some(pt) = lookup(&metric_keys.prompt_tokens_total) {
                snap.prompt_tokens_total = Some(pt as u64);
            }
            if let Some(ct) = lookup(&metric_keys.cached_tokens_total) {
                snap.cached_tokens_total = Some(ct as u64);
            }
            if let Some(gt) = lookup(&metric_keys.generation_tokens_total) {
                snap.generation_tokens_total = Some(gt as u64);
            }
        }
    }

    if let (Some(pt), Some(ct)) = (snap.prompt_tokens_total, snap.cached_tokens_total) {
        if pt > 0 && ct <= pt {
            snap.cache_hit_pct = Some(((ct as f64 / pt as f64) * 1000.0).round() / 10.0);
        }
    }
    snap
}

/// Live local macOS memory + Metal + external-process snapshot.
pub fn probe_mac_hardware_inline(
    node_cfg: &NodeConfig,
    resident_patterns: &[&str],
    gpu_hints: &[String],
    lease: Option<&ActiveLeaseSummary>,
    any_service_running: bool,
) -> NodeSnapshot {
    let run_stdout = |prog: &str, args: &[&str]| -> Option<String> {
        Command::new(prog)
            .env("LC_ALL", "C")
            .args(args)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).to_string())
    };
    let total_bytes =
        run_stdout("sysctl", &["-n", "hw.memsize"]).and_then(|s| s.trim().parse::<u64>().ok());
    let vm_out = run_stdout("vm_stat", &[]).unwrap_or_default();
    let (ram_total_gb, ram_used_gb, ram_available_gb) = match total_bytes {
        Some(tb) => match parse_mac_vm_stat(&vm_out, tb) {
            Some((u, a)) => (
                Some((bytes_to_gb(tb) * 100.0).round() / 100.0),
                Some((u * 100.0).round() / 100.0),
                Some((a * 100.0).round() / 100.0),
            ),
            None => (Some((bytes_to_gb(tb) * 100.0).round() / 100.0), None, None),
        },
        None => (None, None, None),
    };
    let (gpu_util, metal_alloc) = parse_mac_ioreg_metal(
        &run_stdout("ioreg", &["-r", "-d", "1", "-c", "IOAccelerator"]).unwrap_or_default(),
    );
    let ps_out =
        run_stdout("/bin/ps", &["-axo", "pid=,ppid=,pgid=,rss=,args="]).unwrap_or_default();
    let (apps, ext_reason) = detect_mac_external_gpu_apps_with_tree(
        &ps_out,
        resident_patterns,
        gpu_hints,
        lease,
        gpu_util,
        metal_alloc,
        node_cfg.resident_baseline_gb,
        any_service_running,
    );
    let effective_total =
        ram_total_gb.map(|total| total.min(node_cfg.ram_total_gb.unwrap_or(total)));
    let effective_avail = match (ram_available_gb, effective_total) {
        (Some(a), Some(t)) => Some(a.min(t)),
        (a, _) => a,
    };
    let reachable = effective_total.is_some() && effective_avail.is_some();
    NodeSnapshot {
        name: node_cfg.name.clone(),
        lock_target: node_cfg.lock_target.clone(),
        short_name: node_cfg.short_name.clone(),
        role: node_cfg.role.clone(),
        reachable,
        ram_total_gb: effective_total,
        ram_used_gb,
        ram_available_gb: effective_avail,
        gpu_util_pct: gpu_util,
        gpu_temp_c: None,
        gpu_power_w: None,
        gpu_vram_used_gb: None,
        gpu_vram_total_gb: None,
        gpu_index: node_cfg.gpu_index,
        host_group: None,
        cpu: None,
        metal_alloc_gb: metal_alloc.map(|g| (g * 100.0).round() / 100.0),
        compute_apps: apps,
        external_manual_busy: ext_reason.is_some(),
        external_manual_reason: ext_reason,
        active_lease: lease.cloned(),
        notes: if reachable {
            vec![]
        } else {
            vec!["sysctl/vm_stat probe failed".into()]
        },
    }
}

/// Live local Linux NVIDIA (`/proc/meminfo` + `nvidia-smi` + `/proc/<pid>/cgroup`) snapshot.
/// Allows Keel to run standalone on any Linux NVIDIA GPU host without SSH.
pub fn probe_linux_hardware_inline(
    node_cfg: &NodeConfig,
    resident_patterns: &[&str],
    lease: Option<&ActiveLeaseSummary>,
    pause_window_open: bool,
) -> NodeSnapshot {
    let mem_raw = fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let mem = parse_proc_meminfo(&mem_raw);
    let run_checked = |prog: &str, args: &[String]| -> Option<String> {
        Command::new(prog)
            .env("LC_ALL", "C")
            .args(args)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).to_string())
    };
    let gpu_args = nvidia_smi_gpu_args(node_cfg);
    let apps_args = nvidia_smi_apps_args(node_cfg);
    let gpu_out = run_checked("nvidia-smi", &gpu_args);
    let apps_out = run_checked("nvidia-smi", &apps_args);
    let gpu_probe_ok = gpu_out.as_deref().is_some_and(complete_gpu_probe);
    let apps_probe_ok = apps_out.is_some();
    let gpu_csv = gpu_out.unwrap_or_default();
    let apps_csv = apps_out.unwrap_or_default();
    let gpu = parse_nvidia_gpu_csv_full(&gpu_csv);
    let mut pid_cgroups = HashMap::new();
    for line in apps_csv.lines().map(str::trim) {
        if let Some(pid) = line
            .split(',')
            .next()
            .and_then(|s| s.trim().parse::<u32>().ok())
        {
            if let Ok(cg) = fs::read_to_string(format!("/proc/{pid}/cgroup")) {
                pid_cgroups.insert(pid, cg.replace('\n', " "));
            }
        }
    }
    let local_leased_pids: HashSet<u32> = lease
        .map(|l| {
            let roots: Vec<u32> = l
                .active_pids
                .iter()
                .copied()
                .chain(l.pid)
                .chain(l.child_pid)
                .filter(|&p| p > 1)
                .collect();
            let ps_tree = run_checked(
                "/bin/ps",
                &["-axo".to_string(), "pid=,ppid=,pgid=".to_string()],
            )
            .unwrap_or_default();
            let tree: Vec<(u32, u32, u32)> = ps_tree
                .lines()
                .filter_map(|line| {
                    let mut p = line.split_whitespace();
                    Some((
                        p.next()?.parse().ok()?,
                        p.next()?.parse().ok()?,
                        p.next()?.parse().ok()?,
                    ))
                })
                .collect();
            collect_descendant_pids(&roots, &tree)
        })
        .unwrap_or_default();
    let apps = parse_nvidia_apps_csv_with_pids(
        &apps_csv,
        resident_patterns,
        pause_window_open,
        lease,
        &pid_cgroups,
        Some(&local_leased_pids),
        false,
    );
    let ext_reason = detect_nvidia_external_busy(
        node_cfg,
        &apps,
        gpu.mem_used_mib,
        gpu.mem_total_mib,
        lease,
        pause_window_open,
    );
    let probed_ram =
        mem.map(|(t, _, a)| ((t * 100.0).round() / 100.0, (a * 100.0).round() / 100.0));
    let adjusted_ram = apply_ram_total_override(probed_ram, node_cfg.ram_total_gb);
    let gpu_selector = node_cfg.gpu_selector();
    let apps_failed_on_nvidia = gpu_probe_ok && !apps_probe_ok;
    let gpu_ready = gpu_probe_ok && apps_probe_ok;
    let reachable = gpu_ready || (gpu_selector.is_none() && mem.is_some());
    let ext_reason =
        ext_reason.or_else(|| (!gpu_ready).then(|| "GPU preflight unavailable".into()));
    let notes = if gpu_ready {
        vec![]
    } else if let Some(sel) = gpu_selector {
        vec![format!("nvidia-smi probe failed for GPU {sel}")]
    } else if apps_failed_on_nvidia {
        vec!["nvidia-smi compute-app probe failed".into()]
    } else {
        vec!["local nvidia-smi probe failed".into()]
    };
    NodeSnapshot {
        name: node_cfg.name.clone(),
        lock_target: node_cfg.lock_target.clone(),
        short_name: node_cfg.short_name.clone(),
        role: node_cfg.role.clone(),
        reachable,
        ram_total_gb: adjusted_ram.map(|(t, _)| t),
        ram_used_gb: mem.map(|(_, u, _)| (u * 100.0).round() / 100.0),
        ram_available_gb: adjusted_ram.map(|(_, a)| a),
        gpu_util_pct: gpu.util_pct,
        gpu_temp_c: gpu.temp_c,
        gpu_power_w: gpu.power_w,
        gpu_vram_used_gb: gpu
            .mem_used_mib
            .map(|m| (mib_to_gb(m) * 100.0).round() / 100.0),
        gpu_vram_total_gb: gpu
            .mem_total_mib
            .map(|m| (mib_to_gb(m) * 100.0).round() / 100.0),
        gpu_index: node_cfg.gpu_index,
        host_group: None,
        cpu: None,
        metal_alloc_gb: None,
        external_manual_busy: ext_reason.is_some(),
        external_manual_reason: ext_reason,
        compute_apps: apps,
        active_lease: lease.cloned(),
        notes,
    }
}

/// Apply an optional configured `ram_total_gb` ceiling to a live RAM probe.
/// Fails closed (`None`) whenever the live OS probe failed, so unavailable probes never invent free RAM.
pub fn apply_ram_total_override(
    probed: Option<(f64, f64)>,
    cfg_total_gb: Option<f64>,
) -> Option<(f64, f64)> {
    let (probed_total, probed_avail) = probed?;
    let total = cfg_total_gb
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(probed_total)
        .min(probed_total);
    Some((total, probed_avail.min(total)))
}

/// Lightweight live RAM measurement for a local node (decimal GB).
/// Respects optional explicit `node_cfg.ram_total_gb` while failing closed if the OS probe fails.
pub fn probe_local_ram_gb(node_cfg: &NodeConfig) -> Option<(f64, f64)> {
    let probed: Option<(f64, f64)> = match node_cfg.effective_kind() {
        NodeKind::Macos => {
            let total_bytes = Command::new("sysctl")
                .args(["-n", "hw.memsize"])
                .output()
                .ok()
                .filter(|o| o.status.success())
                .and_then(|o| {
                    String::from_utf8_lossy(&o.stdout)
                        .trim()
                        .parse::<u64>()
                        .ok()
                });
            let vm_out = Command::new("vm_stat")
                .output()
                .ok()
                .filter(|o| o.status.success())
                .map(|o| String::from_utf8_lossy(&o.stdout).to_string())
                .unwrap_or_default();
            total_bytes.and_then(|tb| {
                parse_mac_vm_stat(&vm_out, tb).map(|(_, a)| {
                    (
                        (bytes_to_gb(tb) * 100.0).round() / 100.0,
                        (a * 100.0).round() / 100.0,
                    )
                })
            })
        }
        NodeKind::LinuxNvidia | NodeKind::Auto => fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|raw| parse_proc_meminfo(&raw))
            .map(|(t, _, a)| ((t * 100.0).round() / 100.0, (a * 100.0).round() / 100.0)),
    };

    apply_ram_total_override(probed, node_cfg.ram_total_gb)
}

/// Dispatch local inline hardware probe based on `NodeConfig::effective_kind()`.
pub fn probe_local_hardware_inline(
    node_cfg: &NodeConfig,
    resident_patterns: &[&str],
    gpu_hints: &[String],
    lease: Option<&ActiveLeaseSummary>,
    any_service_running: bool,
) -> NodeSnapshot {
    match node_cfg.effective_kind() {
        NodeKind::Macos => probe_mac_hardware_inline(
            node_cfg,
            resident_patterns,
            gpu_hints,
            lease,
            any_service_running,
        ),
        NodeKind::LinuxNvidia | NodeKind::Auto => {
            probe_linux_hardware_inline(node_cfg, resident_patterns, lease, false)
        }
    }
}

async fn collect_local_node_and_services(
    cfg: &KeelConfig,
    node_cfg: &NodeConfig,
    leases: &HashMap<String, ActiveLeaseSummary>,
) -> (NodeSnapshot, Vec<ModelServiceSnapshot>) {
    let mut connector = HttpConnector::new();
    connector.set_connect_timeout(Some(Duration::from_secs(2)));
    let client: Client<HttpConnector, Empty<Bytes>> =
        Client::builder(TokioExecutor::new()).build(connector);

    let mut snaps = Vec::new();
    for svc in cfg
        .services
        .iter()
        .filter(|s| s.via_ssh_host.is_none() && s.node == node_cfg.name)
    {
        let (h, m, met, gw) = tokio::join!(
            http_get_text(&client, &svc.health_url, 2000),
            async {
                match &svc.models_url {
                    Some(u) => http_get_text(&client, u, 2000).await,
                    None => None,
                }
            },
            async {
                match &svc.metrics_url {
                    Some(u) => http_get_text(&client, u, 2000).await,
                    None => None,
                }
            },
            async {
                match &svc.gateway_stats_url {
                    Some(u) => http_get_text(&client, u, 1500).await,
                    None => None,
                }
            },
        );
        snaps.push(parse_service_snapshot(
            svc,
            &cfg.metric_keys,
            h.as_deref(),
            m.as_deref(),
            met.as_deref(),
            gw.as_deref(),
        ));
    }

    let any_running = snaps.iter().any(|s| s.running > 0);
    let lease = leases.get(&node_cfg.lock_target);
    let patterns = cfg.resident_patterns_for_node(&node_cfg.name);
    let node = probe_local_hardware_inline(
        node_cfg,
        &patterns,
        &cfg.gpu_process_hints,
        lease,
        any_running,
    );
    (node, snaps)
}

fn ensure_private_dir(dir: &Path, uid: u32) -> bool {
    match fs::symlink_metadata(dir) {
        Ok(meta) => {
            if !meta.file_type().is_dir() || meta.uid() != uid {
                return false;
            }
            let mode = meta.permissions().mode() & 0o777;
            if mode & 0o077 != 0
                && fs::set_permissions(dir, fs::Permissions::from_mode(0o700)).is_err()
            {
                return false;
            }
            fs::symlink_metadata(dir).is_ok_and(|m| {
                m.file_type().is_dir() && m.uid() == uid && (m.permissions().mode() & 0o077) == 0
            })
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            if fs::create_dir(dir).is_err() {
                return false;
            }
            let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
            fs::symlink_metadata(dir).is_ok_and(|m| {
                m.file_type().is_dir() && m.uid() == uid && (m.permissions().mode() & 0o077) == 0
            })
        }
        Err(_) => false,
    }
}

pub fn ssh_mux_control_path() -> Option<PathBuf> {
    let uid = unsafe { libc::getuid() };
    if let Some(runtime) = std::env::var_os("XDG_RUNTIME_DIR").filter(|v| !v.is_empty()) {
        let base = PathBuf::from(runtime);
        if fs::symlink_metadata(&base).is_ok_and(|m| {
            m.file_type().is_dir() && m.uid() == uid && (m.permissions().mode() & 0o077) == 0
        }) {
            let dir = base.join("keel-ssh-mux");
            if ensure_private_dir(&dir, uid) {
                return Some(dir.join("%r@%h-%p"));
            }
        }
    }
    let dir = PathBuf::from(format!("/tmp/keel-ssh-mux-{uid}"));
    ensure_private_dir(&dir, uid).then(|| dir.join("%r@%h-%p"))
}

/// Probe remote nodes & services per independent direct SSH entry host (peers within each jump host run in parallel).
async fn collect_remote_nodes_and_services(
    cfg: &KeelConfig,
    leases: &HashMap<String, ActiveLeaseSummary>,
) -> (
    Vec<NodeSnapshot>,
    Vec<ModelServiceSnapshot>,
    HashMap<String, String>,
    HashMap<String, i64>,
) {
    let remote_nodes: Vec<&NodeConfig> =
        cfg.nodes.iter().filter(|n| n.ssh_host.is_some()).collect();
    if remote_nodes.is_empty() {
        return (vec![], vec![], HashMap::new(), HashMap::new());
    }

    let mut entry_hosts: Vec<String> = Vec::new();
    for n in &remote_nodes {
        let Some(entry) = n.via_ssh_host.as_deref().or(n.ssh_host.as_deref()) else {
            continue;
        };
        if is_safe_ssh_host_token(entry) && !entry_hosts.iter().any(|h| h == entry) {
            entry_hosts.push(entry.to_string());
        }
    }

    let mut all_nodes = Vec::new();
    let mut all_svcs = Vec::new();
    let mut all_wins = HashMap::new();
    let mut all_until = HashMap::new();

    for entry in &entry_hosts {
        let group_nodes: Vec<&NodeConfig> = remote_nodes
            .iter()
            .copied()
            .filter(|n| n.via_ssh_host.as_deref().or(n.ssh_host.as_deref()) == Some(entry.as_str()))
            .collect();
        let group_svcs: Vec<&ServiceConfig> = cfg
            .services
            .iter()
            .filter(|s| s.via_ssh_host.as_deref() == Some(entry.as_str()))
            .collect();
        let (ns, ss, ws, us) =
            probe_ssh_entry_group(cfg, entry, &group_nodes, &group_svcs, leases).await;
        all_nodes.extend(ns);
        all_svcs.extend(ss);
        all_wins.extend(ws);
        all_until.extend(us);
    }
    (all_nodes, all_svcs, all_wins, all_until)
}

fn posix_single_quote(raw: &str) -> String {
    let clean: String = raw
        .chars()
        .filter(|c| !matches!(c, '\0' | '\r' | '\n'))
        .collect();
    format!("'{}'", clean.replace('\'', "'\\''"))
}

/// Capture the entire probe, including the successful `cat`, in its section file.
pub fn pause_window_probe_snippet(window_file: &str, sec: &str) -> String {
    let cmd = if let Some(rest) = window_file.strip_prefix("~/") {
        format!(
            "cat \"$HOME/\"{} 2>/dev/null || echo '{{}}'",
            posix_single_quote(rest)
        )
    } else {
        format!(
            "cat {} 2>/dev/null || echo '{{}}'",
            posix_single_quote(window_file)
        )
    };
    format!("( {{ {cmd}; }} > \"$tmp/{sec}\" ) </dev/null &\n")
}

async fn probe_ssh_entry_group(
    cfg: &KeelConfig,
    jump_host: &str,
    group_nodes: &[&NodeConfig],
    group_svcs: &[&ServiceConfig],
    leases: &HashMap<String, ActiveLeaseSummary>,
) -> (
    Vec<NodeSnapshot>,
    Vec<ModelServiceSnapshot>,
    HashMap<String, String>,
    HashMap<String, i64>,
) {
    let mut window_files: Vec<String> = Vec::new();
    for n in group_nodes {
        if let Some(wf) = &n.pause_window_file {
            if !window_files.contains(wf) {
                window_files.push(wf.clone());
            }
        }
    }

    let mut script = String::from("tmp=$(mktemp -d)\ntrap 'rm -rf \"$tmp\"' EXIT\n");
    let mut sections_list = Vec::new();

    for (idx, n) in group_nodes.iter().enumerate() {
        let sec = format!("node_{idx}");
        sections_list.push(sec.clone());
        let inner_probe = linux_nvidia_remote_probe_cmd(n.gpu_selector().as_deref());
        if let Some(peer) = n
            .peer_alias
            .as_deref()
            .filter(|p| is_safe_ssh_host_token(p))
        {
            script.push_str(&format!(
                "( timeout 5 ssh -n -o BatchMode=yes -o ConnectTimeout=4 -- '{peer}' '{inner_probe}' > \"$tmp/{sec}\" 2>/dev/null || true ) </dev/null &\n"
            ));
        } else {
            script.push_str(&format!(
                "( timeout 5 bash -c '{inner_probe}' > \"$tmp/{sec}\" 2>/dev/null || true ) </dev/null &\n"
            ));
        }
    }

    for (idx, wf) in window_files.iter().enumerate() {
        let sec = format!("win_{idx}");
        sections_list.push(sec.clone());
        script.push_str(&pause_window_probe_snippet(wf, &sec));
    }

    for (idx, svc) in group_svcs.iter().enumerate() {
        let (h, m, met, gw) = (
            format!("s{idx}_h"),
            format!("s{idx}_m"),
            format!("s{idx}_met"),
            format!("s{idx}_gw"),
        );
        sections_list.extend([h.clone(), m.clone(), met.clone(), gw.clone()]);
        let safe_h = posix_single_quote(&svc.health_url);
        script.push_str(&format!(
            "(\n  curl -sS --max-time 3 -- {safe_h} > \"$tmp/{h}\" 2>/dev/null || true\n"
        ));
        if let Some(u) = &svc.models_url {
            let safe_u = posix_single_quote(u);
            script.push_str(&format!(
                "  curl -sS --max-time 3 -- {safe_u} > \"$tmp/{m}\" 2>/dev/null || true\n"
            ));
        }
        if let Some(u) = &svc.metrics_url {
            let safe_u = posix_single_quote(u);
            script.push_str(&format!(
                "  curl -sS --max-time 3 -- {safe_u} | grep -E '^[a-zA-Z0-9_:]+\\s+[0-9]' > \"$tmp/{met}\" 2>/dev/null || true\n"
            ));
        }
        if let Some(u) = &svc.gateway_stats_url {
            let safe_u = posix_single_quote(u);
            script.push_str(&format!(
                "  curl -sS --max-time 1 -- {safe_u} > \"$tmp/{gw}\" 2>/dev/null || true\n"
            ));
        }
        script.push_str(") </dev/null &\n");
    }

    script.push_str("wait\n");
    for sec in &sections_list {
        script.push_str(&format!(
            "echo \"\"\necho \"===SEC:{sec}===\"\ncat \"$tmp/{sec}\" 2>/dev/null || true\n"
        ));
    }

    let mut ssh_args: Vec<String> = vec![
        "-o".into(),
        "BatchMode=yes".into(),
        "-o".into(),
        "ConnectTimeout=5".into(),
    ];
    if let Some(ctrl_path) = ssh_mux_control_path() {
        ssh_args.extend([
            "-o".into(),
            "ControlMaster=auto".into(),
            "-o".into(),
            "ControlPersist=10m".into(),
            "-o".into(),
            format!("ControlPath={}", ctrl_path.display()),
        ]);
    }
    ssh_args.extend(["--".into(), jump_host.into(), "bash".into(), "-s".into()]);
    let probed_at = Utc::now().timestamp();
    let spawn_res = tokio::process::Command::new("/usr/bin/ssh")
        .args(&ssh_args)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true)
        .spawn();

    let raw = match spawn_res {
        Ok(mut child) => {
            let fut = async move {
                use tokio::io::AsyncWriteExt;
                if let Some(mut stdin) = child.stdin.take() {
                    let _ = stdin.write_all(script.as_bytes()).await;
                    let _ = stdin.shutdown().await;
                }
                child.wait_with_output().await
            };
            match tokio::time::timeout(Duration::from_secs(12), fut).await {
                Ok(Ok(out)) if out.status.success() => {
                    Some(String::from_utf8_lossy(&out.stdout).to_string())
                }
                _ => None,
            }
        }
        Err(_) => None,
    };

    let mut host_counts: HashMap<String, usize> = HashMap::new();
    let host_key_for = |n: &NodeConfig| -> String {
        format!("ssh:{jump_host}:{}", n.peer_alias.as_deref().unwrap_or(""))
    };
    for n in group_nodes {
        *host_counts.entry(host_key_for(n)).or_insert(0) += 1;
    }

    let Some(raw_text) = raw else {
        let offline_nodes = group_nodes
            .iter()
            .map(|n| {
                let hk = host_key_for(n);
                let host_group = (host_counts.get(&hk).copied().unwrap_or(0) > 1).then_some(hk);
                NodeSnapshot {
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
                    host_group,
                    cpu: None,
                    metal_alloc_gb: None,
                    compute_apps: vec![],
                    external_manual_busy: false,
                    external_manual_reason: None,
                    active_lease: leases.get(&n.lock_target).cloned(),
                    notes: vec![if n.via_ssh_host.is_some() {
                        format!("unreachable via jump host {jump_host} (single telemetry hop)")
                    } else {
                        format!("SSH probe to {jump_host} unreachable")
                    }],
                }
            })
            .collect();
        let offline_svcs = group_svcs
            .iter()
            .map(|s| parse_service_snapshot(s, &cfg.metric_keys, None, None, None, None))
            .collect();
        let wins = window_files
            .into_iter()
            .map(|wf| (wf, "unknown".into()))
            .collect();
        return (offline_nodes, offline_svcs, wins, HashMap::new());
    };

    let sections = split_sections(&raw_text);
    let mut pause_windows = HashMap::new();
    let mut pause_until = HashMap::new();
    for (idx, wf) in window_files.iter().enumerate() {
        let (st, until) =
            parse_pause_window_section(sections.get(&format!("win_{idx}")).map(String::as_str));
        if let Some(until) = until {
            pause_until.insert(wf.clone(), until);
        }
        pause_windows.insert(wf.clone(), st);
    }

    let mut nodes_out = Vec::new();
    for (idx, n) in group_nodes.iter().enumerate() {
        let body = sections
            .get(&format!("node_{idx}"))
            .map(String::as_str)
            .unwrap_or("");
        let (body, cpu_s) = body.split_once("@@CPU@@").unwrap_or((body, ""));
        let (gpu_s, apps_s, cg_s, mem_s) = split_peer_probe(body);
        let mem = parse_proc_meminfo(mem_s);
        let gpu = parse_nvidia_gpu_csv_full(gpu_s);
        let gpu_selector = n.gpu_selector();
        let gpu_ready = body.contains("@@CGROUPS@@") && complete_gpu_probe(gpu_s);
        let reachable = gpu_ready || (gpu_selector.is_none() && mem.is_some());
        let lease = leases.get(&n.lock_target);
        let win_open = n
            .pause_window_file
            .as_ref()
            .and_then(|wf| pause_windows.get(wf))
            .is_some_and(|s| s == "open");
        let pid_cgroups = parse_pid_cgroups(cg_s);
        let patterns = cfg.resident_patterns_for_node(&n.name);
        // SSH-probed remote node: attribution falls back to lease policy for verified active GPU leases.
        let apps = parse_nvidia_apps_csv(apps_s, &patterns, win_open, lease, &pid_cgroups, true);
        let ext_reason = detect_nvidia_external_busy(
            n,
            &apps,
            gpu.mem_used_mib,
            gpu.mem_total_mib,
            lease,
            win_open,
        )
        .or_else(|| (!gpu_ready).then(|| "GPU preflight unavailable".into()));
        let hk = host_key_for(n);
        let host_group = (host_counts.get(&hk).copied().unwrap_or(0) > 1).then_some(hk);
        nodes_out.push(NodeSnapshot {
            name: n.name.clone(),
            lock_target: n.lock_target.clone(),
            short_name: n.short_name.clone(),
            role: n.role.clone(),
            reachable,
            ram_total_gb: mem.map(|(t, _, _)| (t * 100.0).round() / 100.0),
            ram_used_gb: mem.map(|(_, u, _)| (u * 100.0).round() / 100.0),
            ram_available_gb: mem.map(|(_, _, a)| (a * 100.0).round() / 100.0),
            gpu_util_pct: gpu.util_pct,
            gpu_temp_c: gpu.temp_c,
            gpu_power_w: gpu.power_w,
            gpu_vram_used_gb: gpu
                .mem_used_mib
                .map(|m| (mib_to_gb(m) * 100.0).round() / 100.0),
            gpu_vram_total_gb: gpu
                .mem_total_mib
                .map(|m| (mib_to_gb(m) * 100.0).round() / 100.0),
            gpu_index: n.gpu_index,
            host_group,
            cpu: cpu::parse_remote_reading(cpu_s, probed_at)
                .and_then(|reading| cpu::snapshot(cfg, n, reading)),
            metal_alloc_gb: None,
            external_manual_busy: ext_reason.is_some(),
            external_manual_reason: ext_reason,
            compute_apps: apps,
            active_lease: lease.cloned(),
            notes: if reachable {
                vec![]
            } else if let Some(sel) = gpu_selector {
                vec![format!("remote nvidia-smi probe failed for GPU {sel}")]
            } else {
                vec!["peer probe timed out or offline".into()]
            },
        });
    }

    let mut svcs_out = Vec::new();
    for (idx, svc) in group_svcs.iter().enumerate() {
        let get = |k: String| {
            sections
                .get(&k)
                .map(String::as_str)
                .filter(|s| !s.trim().is_empty())
        };
        svcs_out.push(parse_service_snapshot(
            svc,
            &cfg.metric_keys,
            get(format!("s{idx}_h")),
            get(format!("s{idx}_m")),
            get(format!("s{idx}_met")),
            get(format!("s{idx}_gw")),
        ));
    }

    (nodes_out, svcs_out, pause_windows, pause_until)
}

/// Parse one pause-window probe section into `(state, closing epoch)`. A missing or unreadable
/// file reads as `closed`; only an open window carries a closing time.
pub fn parse_pause_window_section(section: Option<&str>) -> (String, Option<i64>) {
    let val = section.and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok());
    let state = val
        .as_ref()
        .and_then(|v| v.get("state")?.as_str())
        .unwrap_or("closed")
        .to_string();
    let until = val
        .as_ref()
        .filter(|_| state == "open")
        .and_then(|v| v.get("until")?.as_i64())
        .filter(|epoch| *epoch > 0);
    (state, until)
}

pub fn split_sections(raw: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let mut cur: Option<String> = None;
    let mut buf = String::new();
    for line in raw.lines() {
        if let Some(name) = line
            .strip_prefix("===SEC:")
            .and_then(|r| r.strip_suffix("==="))
        {
            let body = std::mem::take(&mut buf);
            if let Some(prev) = cur.take() {
                map.insert(prev, body);
            }
            cur = Some(name.to_string());
            continue;
        }
        buf.push_str(line);
        buf.push('\n');
    }
    if let Some(prev) = cur {
        map.insert(prev, buf);
    }
    map
}

fn split_peer_probe(raw: &str) -> (&str, &str, &str, &str) {
    let (gpu, r1) = raw.split_once("@@APPS@@").unwrap_or((raw, ""));
    let (apps, r2) = r1.split_once("@@CGROUPS@@").unwrap_or((r1, ""));
    let (cg, mem) = if r2.is_empty() {
        let (a2, m2) = apps.split_once("@@MEM@@").unwrap_or((apps, ""));
        return (gpu.trim(), a2.trim(), "", m2.trim());
    } else {
        r2.split_once("@@MEM@@").unwrap_or((r2, ""))
    };
    (gpu.trim(), apps.trim(), cg.trim(), mem.trim())
}

fn parse_pid_cgroups(raw: &str) -> HashMap<u32, String> {
    let mut map = HashMap::new();
    for line in raw.lines().map(str::trim).filter(|l| !l.is_empty()) {
        if let Some((pid_s, rest)) = line.split_once(' ') {
            if let Ok(pid) = pid_s.parse::<u32>() {
                map.insert(pid, rest.trim().to_string());
            }
        }
    }
    map
}

pub fn record_and_score(
    conn: &Connection,
    cfg: &KeelConfig,
    state: &mut KeelState,
) -> Result<(), String> {
    let ts = state.timestamp_epoch;
    for node in state.nodes.iter().filter(|n| n.reachable) {
        let (mut active_reqs, mut queued_reqs, mut idle_ram) = (0usize, 0usize, 0.0f64);
        for svc in state.services.iter().filter(|s| s.healthy) {
            let hosted = cfg
                .services
                .iter()
                .find(|c| c.name == svc.name)
                .map(|c| c.node == node.name || c.nodes.iter().any(|x| x == &node.name))
                .unwrap_or(svc.node == node.name);
            if hosted {
                active_reqs += svc.running;
                queued_reqs += svc.waiting;
                if svc.running == 0 {
                    idle_ram += svc.memory_active_gb.unwrap_or(0.0);
                }
            }
        }
        conn.execute(
            "INSERT INTO telemetry_samples (ts_epoch,node,ram_used_gb,ram_avail_gb,ram_total_gb,gpu_util_pct,gpu_power_w,gpu_temp_c,active_requests,queued_requests,active_lease,external_busy,idle_model_ram_gb) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13)",
            params![
                ts, node.name, node.ram_used_gb, node.ram_available_gb, node.ram_total_gb,
                node.gpu_util_pct, node.gpu_power_w, node.gpu_temp_c,
                active_reqs as i64, queued_reqs as i64,
                i64::from(node.active_lease.is_some()), i64::from(node.external_manual_busy), idle_ram,
            ],
        )
        .map_err(|e| format!("insert telemetry: {e}"))?;
    }
    for svc in state.services.iter().filter(|s| s.healthy) {
        if svc.generation_tokens_total.is_some() || svc.prompt_tokens_total.is_some() {
            conn.execute(
                "INSERT INTO service_counters (ts_epoch,service,healthy,gen_tokens_total,prompt_tokens_total,cached_tokens_total) VALUES (?1,?2,1,?3,?4,?5)",
                params![
                    ts,
                    svc.name,
                    svc.generation_tokens_total.and_then(|v| i64::try_from(v).ok()),
                    svc.prompt_tokens_total.and_then(|v| i64::try_from(v).ok()),
                    svc.cached_tokens_total.and_then(|v| i64::try_from(v).ok()),
                ],
            )
            .map_err(|e| format!("insert counters: {e}"))?;
        }
    }
    let cutoff = ts - 30 * 86_400;
    let _ = conn.execute(
        "DELETE FROM telemetry_samples WHERE ts_epoch < ?1",
        params![cutoff],
    );
    let _ = conn.execute(
        "DELETE FROM service_counters WHERE ts_epoch < ?1",
        params![cutoff],
    );
    state.worth_it_24h = compute_worth_it_24h(conn, ts)?;
    Ok(())
}

pub fn compute_worth_it_24h(conn: &Connection, now_ts: i64) -> Result<WorthItSummary, String> {
    let since = now_ts - 86_400;
    let mut stmt = conn
        .prepare("SELECT ts_epoch,node,gpu_power_w,active_requests,active_lease,external_busy,idle_model_ram_gb FROM telemetry_samples WHERE ts_epoch >= ?1 ORDER BY node, ts_epoch ASC")
        .map_err(|e| format!("worth-it query: {e}"))?;

    struct Acc {
        samples: usize,
        useful_h: f64,
        cov_h: f64,
        last_ts: Option<i64>,
        idle_gbh: f64,
        p_sum: f64,
        p_n: usize,
        kwh: f64,
    }
    let mut per_node: HashMap<String, Acc> = HashMap::new();
    let mut order = Vec::new();
    let rows = stmt
        .query_map(params![since], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, Option<f64>>(2)?,
                r.get::<_, i64>(3)?,
                r.get::<_, i64>(4)?,
                r.get::<_, i64>(5)?,
                r.get::<_, f64>(6)?,
            ))
        })
        .map_err(|e| format!("worth-it rows: {e}"))?;

    for (ts, node, power, reqs, lease, ext, idle_ram) in rows.flatten() {
        if !per_node.contains_key(&node) {
            order.push(node.clone());
        }
        let a = per_node.entry(node).or_insert(Acc {
            samples: 0,
            useful_h: 0.0,
            cov_h: 0.0,
            last_ts: None,
            idle_gbh: 0.0,
            p_sum: 0.0,
            p_n: 0,
            kwh: 0.0,
        });
        let dt_h = match a.last_ts {
            Some(prev) if ts > prev && (ts - prev) <= 120 => (ts - prev) as f64 / 3600.0,
            Some(_) => 0.0,
            None => 15.0 / 3600.0,
        };
        a.last_ts = Some(ts);
        a.samples += 1;
        a.cov_h += dt_h;
        if reqs > 0 || lease > 0 || ext > 0 {
            a.useful_h += dt_h;
        }
        a.idle_gbh += idle_ram.max(0.0) * dt_h;
        if let Some(w) = power.filter(|w| w.is_finite() && *w >= 0.0) {
            a.p_sum += w;
            a.p_n += 1;
            a.kwh += (w / 1000.0) * dt_h;
        }
    }

    let mut c_stmt = conn
        .prepare("SELECT service,gen_tokens_total,prompt_tokens_total,cached_tokens_total FROM service_counters WHERE ts_epoch >= ?1 AND healthy = 1 ORDER BY service, ts_epoch ASC")
        .map_err(|e| format!("counter query: {e}"))?;
    #[derive(Default)]
    struct Cnt {
        pg: Option<u64>,
        pp: Option<u64>,
        pc: Option<u64>,
        dg: u64,
        dp: u64,
        dc: u64,
    }
    let mut by_svc: HashMap<String, Cnt> = HashMap::new();
    let acc_delta = |prev: &mut Option<u64>, cur: Option<i64>, delta: &mut u64| {
        let Some(v) = cur.filter(|&x| x >= 0).map(|x| x as u64) else {
            return;
        };
        if let Some(p) = *prev {
            *delta = delta.saturating_add(if v >= p { v - p } else { v });
        }
        *prev = Some(v);
    };
    for (svc, g, p, c) in c_stmt
        .query_map(params![since], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, Option<i64>>(1)?,
                r.get::<_, Option<i64>>(2)?,
                r.get::<_, Option<i64>>(3)?,
            ))
        })
        .map_err(|e| format!("counter rows: {e}"))?
        .flatten()
    {
        let e = by_svc.entry(svc).or_default();
        acc_delta(&mut e.pg, g, &mut e.dg);
        acc_delta(&mut e.pp, p, &mut e.dp);
        acc_delta(&mut e.pc, c, &mut e.dc);
    }

    let tokens_24h: u64 = by_svc.values().map(|v| v.dg).sum();
    let dp: u64 = by_svc.values().map(|v| v.dp).sum();
    let dc: u64 = by_svc.values().map(|v| v.dc).sum();
    let cache_hit_pct_24h =
        (dp > 0).then(|| (((dc as f64 / dp as f64) * 1000.0).round() / 10.0).clamp(0.0, 100.0));

    let (mut by_node, mut total_idle, mut total_kwh, mut max_cov) = (Vec::new(), 0.0, 0.0, 0.0f64);
    for name in order {
        if let Some(a) = per_node.get(&name) {
            total_idle += a.idle_gbh;
            total_kwh += a.kwh;
            max_cov = max_cov.max(a.cov_h);
            by_node.push(WorthItNodeScore {
                node: name,
                useful_pct_24h: if a.cov_h > 0.0 {
                    (((a.useful_h / a.cov_h) * 1000.0).round() / 10.0).clamp(0.0, 100.0)
                } else {
                    0.0
                },
                idle_ram_gb_hours_24h: (a.idle_gbh * 10.0).round() / 10.0,
                avg_power_w_24h: (a.p_n > 0)
                    .then(|| ((a.p_sum / a.p_n as f64) * 10.0).round() / 10.0),
                coverage_hours: (a.cov_h * 100.0).round() / 100.0,
                samples_24h: a.samples,
            });
        }
    }

    Ok(WorthItSummary {
        window_hours: 24.0,
        coverage_hours: (max_cov * 100.0).round() / 100.0,
        tokens_24h,
        cache_hit_pct_24h,
        total_idle_ram_gb_hours_24h: (total_idle * 10.0).round() / 10.0,
        tokens_per_kwh: (total_kwh > 0.001 && tokens_24h > 0)
            .then(|| (tokens_24h as f64 / total_kwh).round()),
        by_node,
    })
}

static ATOMIC_TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

pub fn atomic_write(path: &Path, content: &[u8], mode: u32) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    let seq = ATOMIC_TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("keel.tmp");
    let tmp = path.with_file_name(format!(".{fname}.tmp.{}.{seq}.{nanos}", std::process::id()));
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .custom_flags(libc::O_NOFOLLOW)
        .mode(mode)
        .open(&tmp)
        .map_err(|e| format!("create tmp {}: {e}", tmp.display()))?;
    if let Err(e) = f.write_all(content).and_then(|_| f.sync_all()) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("write tmp {}: {e}", tmp.display()));
    }
    drop(f);
    let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(mode));
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("rename {} -> {}: {e}", tmp.display(), path.display())
    })
}

/// Compact 6-line Markdown status card that adapts cleanly to 1, 2, or N machines.
pub fn format_status_card(state: &KeelState) -> String {
    let status_word = if state.nodes.iter().any(|n| n.external_manual_busy) {
        "external-busy"
    } else if state
        .thermal
        .values()
        .any(|t| t.level == ThermalLevel::Hold)
    {
        "thermal-hold"
    } else if state.nodes.iter().all(|n| n.reachable) {
        "healthy"
    } else {
        "degraded"
    };
    let fmt_ram = |n: &NodeSnapshot| match (n.ram_available_gb, n.ram_total_gb) {
        (Some(a), Some(t)) => {
            let cores = n.cpu.as_ref().map(|c| format!(", {}", c.label()));
            format!("{a:.0}/{t:.0} GB free{}", cores.unwrap_or_default())
        }
        _ => "offline".into(),
    };
    let line_primary = state
        .nodes
        .first()
        .map(|n| {
            let gpu = n
                .gpu_util_pct
                .map(|u| format!("{u:.0}% GPU"))
                .unwrap_or_else(|| "GPU —".into());
            let ext = if n.external_manual_busy {
                ", external/manual!"
            } else {
                ""
            };
            format!("{} {} ({gpu}{ext})", n.name, fmt_ram(n))
        })
        .unwrap_or_else(|| "no nodes configured".into());

    let line_secondary = if state.nodes.len() > 1 {
        let summaries: Vec<String> = state
            .nodes
            .iter()
            .skip(1)
            .map(|n| {
                let holder = if n.external_manual_busy {
                    "external/manual".into()
                } else if let Some(l) = &n.active_lease {
                    format!("leased: {}", l.owner)
                } else if !n.reachable {
                    "offline".into()
                } else {
                    "free".into()
                };
                format!("{} {} ({holder})", n.name, fmt_ram(n))
            })
            .collect();
        summaries.join(" · ")
    } else {
        "Single-machine mode".into()
    };

    let line_services = if state.services.is_empty() {
        "Services: none configured".into()
    } else {
        let parts: Vec<String> = state
            .services
            .iter()
            .map(|s| {
                let lbl = s.model_id.as_deref().unwrap_or(&s.name);
                if s.healthy {
                    format!(
                        "{lbl} {}/{} slots (wait {})",
                        s.running,
                        s.max_batch_size.unwrap_or(1),
                        s.waiting
                    )
                } else {
                    format!("{lbl} down")
                }
            })
            .collect();
        format!("Services: {}", parts.join(" · "))
    };

    let cache_str = state
        .worth_it_24h
        .cache_hit_pct_24h
        .or_else(|| state.services.first().and_then(|s| s.cache_hit_pct))
        .map(|p| format!("{p:.1}%"))
        .unwrap_or_else(|| "—".into());

    format!(
        "# Keel Status ({status_word})\n- Updated: {}\n- {line_primary}\n- {line_secondary}\n- {line_services}\n- Queue: {} waiting · Pause window: {} · Cache hit: {cache_str}\n",
        state.timestamp_utc,
        state.queue_total,
        state.primary_pause_window()
    )
}

pub fn maybe_update_status_card(path: &Path, state: &KeelState) -> Result<bool, String> {
    let next = format_status_card(state);
    let strip = |s: &str| {
        s.lines()
            .filter(|l| !l.starts_with("- Updated:"))
            .collect::<Vec<_>>()
            .join("\n")
    };
    if fs::read_to_string(path).is_ok_and(|prev| strip(&prev) == strip(&next)) {
        return Ok(false);
    }
    atomic_write(path, next.as_bytes(), 0o644)?;
    Ok(true)
}

/// Evaluate the thermal guard for every node from this snapshot's readings and the previous
/// snapshot's levels. Nodes that are neither warm nor held are left out.
pub fn evaluate_thermal(
    cfg: &KeelConfig,
    nodes: &[NodeSnapshot],
    prev: Option<&KeelState>,
    now: i64,
) -> HashMap<String, ThermalStatus> {
    let mut out = HashMap::new();
    for n in nodes {
        let Some(th) = cfg.thermal.thresholds_for(&n.name) else {
            continue;
        };
        let label = n
            .short_name
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or(&n.name);
        let status = thermal::evaluate(
            prev.and_then(|p| p.thermal.get(&n.name)),
            n.gpu_temp_c.filter(|_| n.reachable),
            &th,
            cfg.thermal.advice.as_deref(),
            label,
            now,
        );
        if let Some(st) = status {
            out.insert(n.name.clone(), st);
        }
    }
    out
}

pub async fn collect_once(cfg: &KeelConfig, persist: bool) -> Result<KeelState, String> {
    let targets: Vec<String> = cfg.nodes.iter().map(|n| n.lock_target.clone()).collect();
    let (leases, ticket_waiting) = read_lock_holders(
        cfg.effective_lock_dir(),
        &targets,
        &cfg.private_caller_patterns,
    );
    let local_ncs: Vec<&NodeConfig> = cfg.nodes.iter().filter(|n| n.ssh_host.is_none()).collect();
    let shared_local_host = local_ncs.len() > 1;

    let ((local_nodes, local_svcs), (remote_nodes, remote_svcs, pause_windows, pause_window_until)) = tokio::join!(
        async {
            let mut l_nodes = Vec::with_capacity(local_ncs.len());
            let mut l_svcs = Vec::new();
            // Measured before the probes below, which are busy themselves.
            let cores = (!local_ncs.is_empty())
                .then(|| cpu::LocalMeter::default().read())
                .flatten();
            for nc in &local_ncs {
                let (mut ln, ls) = collect_local_node_and_services(cfg, nc, &leases).await;
                ln.cpu = cores.and_then(|reading| cpu::snapshot(cfg, nc, reading));
                if shared_local_host {
                    ln.host_group = Some("local".into());
                }
                l_nodes.push(ln);
                l_svcs.extend(ls);
            }
            (l_nodes, l_svcs)
        },
        collect_remote_nodes_and_services(cfg, &leases),
    );

    let mut by_key: HashMap<(String, String), NodeSnapshot> =
        HashMap::with_capacity(local_nodes.len() + remote_nodes.len());
    for n in local_nodes.into_iter().chain(remote_nodes) {
        by_key.insert((n.name.clone(), n.lock_target.clone()), n);
    }
    let mut nodes = Vec::with_capacity(cfg.nodes.len());
    for nc in &cfg.nodes {
        if let Some(snap) = by_key.remove(&(nc.name.clone(), nc.lock_target.clone())) {
            nodes.push(snap);
        }
    }
    let mut services = remote_svcs;
    services.extend(local_svcs);

    let now = Utc::now();
    let mut state = KeelState {
        timestamp_utc: now.to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
        timestamp_epoch: now.timestamp(),
        pause_windows,
        pause_window_until,
        thermal: HashMap::new(),
        nodes,
        services,
        queue_total: ticket_waiting + cpu::waiting_without_gpu(cfg),
        worth_it_24h: WorthItSummary::default(),
    };
    if cfg
        .nodes
        .iter()
        .any(|n| cfg.thermal.thresholds_for(&n.name).is_some())
    {
        let prev = fs::read_to_string(cfg.state_json_path())
            .ok()
            .and_then(|raw| serde_json::from_str::<KeelState>(&raw).ok());
        state.thermal = evaluate_thermal(cfg, &state.nodes, prev.as_ref(), state.timestamp_epoch);
    }

    if persist {
        ensure_state_dir(&cfg.state_dir, cfg.lock_group.as_deref())?;
        let conn = open_keel_db(&cfg.db_path(), cfg.lock_group.as_deref())?;
        record_and_score(&conn, cfg, &mut state)?;
        let json = serde_json::to_string_pretty(&state).map_err(|e| format!("state.json: {e}"))?;
        atomic_write(&cfg.state_json_path(), json.as_bytes(), 0o644)?;
        atomic_write(
            &cfg.dashboard_html_path(),
            crate::web::render_snapshot_html(cfg, &state).as_bytes(),
            0o644,
        )?;
        if let Some(card_path) = &cfg.status_card_path {
            let _ = maybe_update_status_card(card_path, &state);
        }
    } else if cfg.db_path().exists() {
        if let Ok(conn) = open_keel_db(&cfg.db_path(), cfg.lock_group.as_deref()) {
            if let Ok(score) = compute_worth_it_24h(&conn, state.timestamp_epoch) {
                state.worth_it_24h = score;
            }
        }
    }
    Ok(state)
}

pub fn load_fresh_state(cfg: &KeelConfig, max_age_secs: i64) -> Option<KeelState> {
    let st: KeelState =
        serde_json::from_str(&fs::read_to_string(cfg.state_json_path()).ok()?).ok()?;
    (0..=max_age_secs)
        .contains(&Utc::now().timestamp().saturating_sub(st.timestamp_epoch))
        .then_some(st)
}

pub async fn load_or_collect(
    cfg: &KeelConfig,
    max_age_secs: i64,
    live: bool,
) -> Result<KeelState, String> {
    if !live {
        if let Some(fresh) = load_fresh_state(cfg, max_age_secs) {
            return Ok(fresh);
        }
    }
    collect_once(cfg, false).await
}

pub async fn run_collector(cfg: &KeelConfig, interval_secs: u64, once: bool) -> Result<(), String> {
    if cfg.lock_group.is_some() {
        unsafe { libc::umask(0o002) };
    }
    let interval = interval_secs.max(5);
    // Keep the 5 s safety sampler off the dashboard/SSH/SQLite collection path.
    let mut memory_tasks = tokio::task::JoinSet::new();
    if !once {
        let cfg = std::sync::Arc::new(cfg.clone());
        for (i, node) in cfg.nodes.iter().enumerate() {
            if cfg.nodes[..i]
                .iter()
                .any(|other| crate::memory::same_host(other, node))
            {
                continue;
            }
            let cfg = cfg.clone();
            memory_tasks.spawn(async move {
                if let Err(e) = crate::memory::monitor(&cfg, &cfg.nodes[i]).await {
                    eprintln!("[keel memory] sampler stopped: {e}");
                }
            });
        }
    }
    let mut sigterm = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        .map_err(|e| format!("sigterm handler: {e}"))?;
    loop {
        match collect_once(cfg, true).await {
            Ok(st) if once => {
                eprintln!(
                    "[keel collect] snapshot saved ({} nodes, {} services)",
                    st.nodes.len(),
                    st.services.len()
                );
                return Ok(());
            }
            Ok(_) => {}
            Err(e) => {
                eprintln!("[keel collect] error: {e}");
                if once {
                    return Err(e);
                }
            }
        }
        tokio::select! {
            _ = tokio::time::sleep(Duration::from_secs(interval)) => {}
            _ = tokio::signal::ctrl_c() => return Ok(()),
            _ = sigterm.recv() => return Ok(()),
        }
    }
}
