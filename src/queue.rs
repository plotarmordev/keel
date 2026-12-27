use crate::config::{
    is_safe_ssh_host_token, is_safe_target_token, mask_caller_label, sanitize_notify_token,
    KeelConfig, NodeConfig, NodeKind, Priority,
};
use crate::cpu::{self, CpuClaim, CpuRequest};
use crate::job_key::{self, KeyGuard};
use crate::jobs::{
    lock_shared_file, plan_recovery, waiter_is_dead, waiter_liveness, waiter_looks_gone, JobRecord,
    JobState, JobStore, JobSummary, Liveness, RecoveryAction, MAX_JOB_ATTEMPTS, RECORD_VERSION,
};
use crate::memory;
pub use crate::notify::NotifyHook;
use crate::notify::{self, NoticeContext};
pub use crate::scheduler::{
    check_pause_window_fit, decide, decide_single_request, effective_priority, verify_ram_budget,
    Action, ActiveLease, ClusterSnapshot, DeferReason, FatalReason, FenceReason, GpuMode,
    LeaseState, NodeState, NotifyEvent, PauseWindowState, QueuedRequest, RamBudgetCheck,
    RemoteFence, RemoteScopeSnapshot, SingleDecision, PAUSE_WINDOW_STOP_BUFFER_SECS,
};
use crate::telemetry::{
    atomic_write, detect_nvidia_external_busy, is_lease_pid_alive,
    linux_nvidia_remote_preflight_cmd, load_fresh_state, parse_nvidia_apps_csv,
    parse_nvidia_gpu_csv_full, probe_file_flocked, probe_linux_hardware_inline,
    probe_local_hardware_inline, read_live_lease_entries, read_lock_holders, resolve_lock_gid,
    safe_group_perms, ActiveLeaseEntry, ActiveLeaseSummary, KeelState,
};
pub use crate::telemetry::{proc_birth, proc_identity};
use crate::thermal::{active_hold, THERMAL_LATCH_MAX_AGE_SECS};
use chrono::{TimeZone, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::os::unix::io::{AsRawFd, RawFd};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[path = "guest/mod.rs"]
pub mod guest;

pub const EXIT_TIMEOUT: i32 = 124;
pub const EXIT_SIGNAL: i32 = 130;
pub const EXIT_YIELD: i32 = 143;

const REMOTE_CMD_TIMEOUT_SECS: u64 = 12;
const PAUSE_STOP_BUFFER_I64: i64 = PAUSE_WINDOW_STOP_BUFFER_SECS as i64;
const MAX_REMOTE_PAUSE_PROBE_FAILURES: u32 = 3;
const SSH_BASE_OPTS: &[&str] = &["-o", "BatchMode=yes", "-o", "ConnectTimeout=5"];

static ID_COUNTER: AtomicU64 = AtomicU64::new(1);
static STOP_REQUESTED: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_stop_signal(_sig: libc::c_int) {
    STOP_REQUESTED.store(true, Ordering::SeqCst);
}

fn install_signal_handlers() {
    STOP_REQUESTED.store(false, Ordering::SeqCst);
    unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = handle_stop_signal as *const () as usize;
        sa.sa_flags = libc::SA_RESTART;
        libc::sigemptyset(&mut sa.sa_mask);
        for sig in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP] {
            libc::sigaction(sig, &sa, std::ptr::null_mut());
        }
    }
}

fn flock_retry(fd: RawFd, op: libc::c_int) -> Result<bool, std::io::Error> {
    loop {
        if unsafe { libc::flock(fd, op) } == 0 {
            return Ok(true);
        }
        let err = std::io::Error::last_os_error();
        if err.kind() == std::io::ErrorKind::Interrupted {
            continue;
        }
        if err.kind() == std::io::ErrorKind::WouldBlock {
            return Ok(false);
        }
        return Err(err);
    }
}

pub fn parse_duration_secs(raw: &str) -> Result<u64, String> {
    let s = raw.trim().to_ascii_lowercase();
    if s.is_empty() {
        return Err("empty duration".into());
    }
    if let Ok(secs) = s.parse::<u64>() {
        return Ok(secs);
    }
    let (num, mult) = if let Some(n) = s.strip_suffix('s') {
        (n, 1u64)
    } else if let Some(n) = s.strip_suffix('m') {
        (n, 60)
    } else if let Some(n) = s.strip_suffix('h') {
        (n, 3600)
    } else if let Some(n) = s.strip_suffix('d') {
        (n, 86_400)
    } else {
        return Err(format!("invalid duration '{raw}' (use e.g. 30s, 15m, 2h)"));
    };
    num.trim()
        .parse::<u64>()
        .map(|v| v.saturating_mul(mult))
        .map_err(|_| format!("invalid duration number in '{raw}'"))
}

pub fn generate_lease_id() -> String {
    let mut buf = [0u8; 8];
    let val = if File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut buf))
        .is_ok()
    {
        u64::from_be_bytes(buf)
    } else {
        let ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        ns ^ ((std::process::id() as u64) << 16)
            ^ ID_COUNTER
                .fetch_add(1, Ordering::Relaxed)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
    };
    format!("keel-{val:016x}")
}

/// Strict lease ID validator (`^(keel|flt)-[0-9a-f]{16}$`).
pub fn is_valid_lease_id(id: &str) -> bool {
    let Some(hex) = id.strip_prefix("keel-").or_else(|| id.strip_prefix("flt-")) else {
        return false;
    };
    hex.len() == 16
        && hex
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

pub fn is_valid_remote_unit(unit: &str) -> bool {
    let Some(mid) = unit
        .strip_prefix("keel-")
        .or_else(|| unit.strip_prefix("fleet-"))
        .and_then(|s| s.strip_suffix(".scope"))
    else {
        return false;
    };
    (8..=48).contains(&mid.len())
        && mid
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

pub fn validate_remote_host(cfg: &KeelConfig, host: &str) -> Result<(), String> {
    if !is_safe_ssh_host_token(host) {
        return Err(format!("rejected unsafe remote_host '{host}'"));
    }
    if !cfg.allowlisted_ssh_hosts().iter().any(|h| h == host) {
        return Err(format!("rejected non-allowlisted remote_host '{host}'"));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Target Lock Directory Layout & Kernel Flock Ticket Queue
// ---------------------------------------------------------------------------

pub struct TargetLayout {
    pub target: String,
    pub target_dir: PathBuf,
    pub tickets_dir: PathBuf,
    pub state_dir: PathBuf,
    pub active_lock: PathBuf,
    pub register_lock: PathBuf,
}

fn mkdir_idempotent(
    path: &Path,
    mode: u32,
    gid: Option<u32>,
    group_shared: bool,
) -> Result<(), String> {
    match fs::create_dir(path) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && path.is_dir() => return Ok(()),
        Err(_) => fs::create_dir_all(path).map_err(|e| format!("mkdir {}: {e}", path.display()))?,
    }
    if group_shared {
        safe_group_perms(path, mode, gid);
    } else {
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(mode));
    }
    Ok(())
}

pub fn ensure_target_layout(
    lock_root: &Path,
    lock_group: Option<&str>,
    target: &str,
) -> Result<TargetLayout, String> {
    if !is_safe_target_token(target) {
        return Err(format!("invalid target name '{target}'"));
    }
    let gid = resolve_lock_gid(lock_group);
    mkdir_idempotent(lock_root, 0o755, gid, true)?;
    let target_dir = lock_root.join(target);
    mkdir_idempotent(&target_dir, 0o755, gid, true)?;
    let (tickets_dir, state_dir) = (target_dir.join("tickets"), target_dir.join("state"));
    mkdir_idempotent(&tickets_dir, 0o2775, gid, true)?;
    mkdir_idempotent(&state_dir, 0o2775, gid, true)?;
    let (active_lock, register_lock) = (
        target_dir.join("active.lock"),
        target_dir.join("register.lock"),
    );
    for lf in [&active_lock, &register_lock] {
        if !lf.exists()
            && OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .mode(0o664)
                .open(lf)
                .is_ok()
        {
            safe_group_perms(lf, 0o664, gid);
        }
        if !fs::symlink_metadata(lf).is_ok_and(|m| m.is_file()) {
            return Err(format!("invalid lock file {}", lf.display()));
        }
    }
    Ok(TargetLayout {
        target: target.into(),
        target_dir,
        tickets_dir,
        state_dir,
        active_lock,
        register_lock,
    })
}

pub(crate) fn ensure_subdir(
    root: &Path,
    lock_group: Option<&str>,
    name: &str,
    mode: u32,
    group_shared: bool,
) -> Result<PathBuf, String> {
    let dir = root.join(name);
    mkdir_idempotent(&dir, mode, resolve_lock_gid(lock_group), group_shared)?;
    Ok(dir)
}

fn inode_matches(file: &File, path: &Path) -> bool {
    matches!((file.metadata(), fs::symlink_metadata(path)), (Ok(a), Ok(b)) if a.ino() == b.ino() && a.dev() == b.dev())
}

pub(crate) fn lock_registers(layouts: &[TargetLayout]) -> Result<Vec<File>, String> {
    // Public gang callers need not supply sorted layouts. Never block on
    // a second open of a lock already held by this gang.
    let mut locked = Vec::with_capacity(layouts.len());
    let lock = |l: &TargetLayout| -> Result<(), String> {
        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&l.register_lock)
            .map_err(|e| format!("open {}: {e}", l.register_lock.display()))?;
        if locked
            .iter()
            .any(|held| inode_matches(held, &l.register_lock))
        {
            return Err(format!(
                "duplicate gang register {}",
                l.register_lock.display()
            ));
        }
        flock_retry(f.as_raw_fd(), libc::LOCK_EX)
            .map_err(|e| format!("flock {}: {e}", l.register_lock.display()))?;
        if !inode_matches(&f, &l.register_lock) {
            return Err(format!("register changed: {}", l.register_lock.display()));
        }
        locked.push(f);
        Ok(())
    };
    if layouts.is_sorted_by_key(|l| &l.register_lock) {
        layouts.iter().try_for_each(lock)?;
    } else {
        let mut order: Vec<_> = layouts.iter().collect();
        order.sort_unstable_by_key(|l| &l.register_lock);
        order.into_iter().try_for_each(lock)?;
    }
    Ok(locked)
}

fn read_seq(f: &mut File) -> u64 {
    let _ = f.seek(SeekFrom::Start(0));
    let mut s = String::new();
    let _ = f.read_to_string(&mut s);
    s.trim().parse().unwrap_or(0)
}

fn write_seq(f: &mut File, seq: u64) -> Result<(), String> {
    f.set_len(0)
        .and_then(|_| f.seek(SeekFrom::Start(0)))
        .and_then(|_| writeln!(f, "{seq:020}"))
        .and_then(|_| f.sync_all())
        .map_err(|e| format!("write register.lock: {e}"))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TicketMeta {
    pub ticket: String,
    pub seq: u64,
    pub target: String,
    pub owner: String,
    #[serde(default)]
    pub priority: Option<Priority>,
    #[serde(default)]
    pub ram_gb: f64,
    #[serde(default)]
    pub gpu_mode: GpuMode,
    #[serde(default)]
    pub interruptible: bool,
    pub pid: u32,
    #[serde(default)]
    pub child_pid: Option<u32>,
    pub uid: u32,
    pub user: String,
    #[serde(default)]
    pub birth: String,
    pub created_at: f64,
    #[serde(default)]
    pub lease_id: Option<String>,
    /// Set when the lease may run on any one of the targets it is queued on (`--node auto`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub auto_place: bool,
    /// Requested cores; in a host's CPU queue, always a number.
    #[serde(default, skip_serializing_if = "CpuRequest::is_none")]
    pub cpu: CpuRequest,
    pub cmd: Vec<String>,
    /// When the CPU queue granted `cpu` (epoch seconds); unset while the lease waits in it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_since: Option<i64>,
}

pub struct HeldTicket {
    pub path: PathBuf,
    pub file: File,
    pub meta: TicketMeta,
}

impl HeldTicket {
    /// Replace the ticket's content in place: the flock belongs to this very file. One write that
    /// never shortens it, so a failure cannot leave a live ticket empty.
    pub(crate) fn rewrite(&self, meta: &TicketMeta) -> Result<(), String> {
        let mut body = serde_json::to_vec(meta).map_err(|e| format!("json ticket: {e}"))?;
        let len = self.file.metadata().map_err(|e| format!("ticket: {e}"))?;
        body.resize(body.len().max(len.len() as usize), b' ');
        self.file
            .write_all_at(&body, 0)
            .map_err(|e| format!("write ticket: {e}"))
    }
}

impl Drop for HeldTicket {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

pub(crate) fn is_valid_ticket_filename(name: &str) -> bool {
    let Some(stem) = name.strip_suffix(".json").filter(|s| !s.starts_with('.')) else {
        return false;
    };
    let p: Vec<&str> = stem.split('-').collect();
    p.len() == 4
        && p[0].len() == 20
        && p[0].bytes().all(|b| b.is_ascii_digit())
        && p[1].bytes().all(|b| b.is_ascii_digit())
        && p[2].bytes().all(|b| b.is_ascii_digit())
        && p[3].len() == 8
        && p[3].bytes().all(|b| b.is_ascii_hexdigit())
}

#[derive(Clone, Copy)]
pub struct TicketSpec<'a> {
    pub owner: &'a str,
    pub priority: Priority,
    pub ram_gb: f64,
    pub gpu_mode: GpuMode,
    pub interruptible: bool,
    pub cpu: CpuRequest,
    pub lease_id: &'a str,
    pub cmd: &'a [String],
    pub lock_group: Option<&'a str>,
    pub private_patterns: &'a [String],
}

/// Create tickets across all gang targets with one shared monotonic `seq` under sorted `register.lock`s.
pub fn create_gang_tickets(
    layouts: &[TargetLayout],
    spec: &TicketSpec<'_>,
) -> Result<Vec<HeldTicket>, String> {
    create_gang_tickets_at(layouts, spec, None, false)
}

/// As `create_gang_tickets`, optionally re-entering the queue at the `(seq, created_at)` position
/// a restarted durable job held before its waiter died. A position from the future is ignored.
/// `auto_place` tickets queue one lease on several targets that it needs only one of.
pub(crate) fn create_gang_tickets_at(
    layouts: &[TargetLayout],
    spec: &TicketSpec<'_>,
    restore: Option<(u64, f64)>,
    auto_place: bool,
) -> Result<Vec<HeldTicket>, String> {
    let gid = resolve_lock_gid(spec.lock_group);
    let pid = std::process::id();
    let uid = unsafe { libc::getuid() };
    let user = std::env::var("USER").unwrap_or_else(|_| uid.to_string());
    let birth = proc_birth(pid);
    let (safe_owner, _) = mask_caller_label(spec.owner, spec.private_patterns);

    let mut reg_files = lock_registers(layouts)?;
    let max_prev = reg_files.iter_mut().map(read_seq).max().unwrap_or(0);
    let now_dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let fresh_seq = (now_dur.as_nanos() as u64).max(max_prev.saturating_add(1));
    let (shared_seq, created_at) = match restore {
        Some((seq, at)) if seq > 0 && seq <= fresh_seq && at.is_finite() && at > 0.0 => (seq, at),
        _ => (fresh_seq, now_dur.as_secs_f64()),
    };
    for rf in &mut reg_files {
        write_seq(rf, max_prev.max(shared_seq))?;
    }

    let mut held = Vec::with_capacity(layouts.len());
    for layout in layouts {
        let tag_n =
            now_dur.subsec_nanos() ^ pid ^ (ID_COUNTER.fetch_add(1, Ordering::Relaxed) as u32);
        let tag = format!("{tag_n:08x}");
        let ticket_name = format!("{shared_seq:020}-{pid}-{uid}-{tag}.json");
        let tmp_path = layout.tickets_dir.join(format!(".tmp-{pid}-{tag}"));
        let final_path = layout.tickets_dir.join(&ticket_name);

        let meta = TicketMeta {
            ticket: ticket_name,
            seq: shared_seq,
            target: layout.target.clone(),
            owner: safe_owner.clone(),
            priority: Some(spec.priority),
            ram_gb: spec.ram_gb,
            gpu_mode: spec.gpu_mode,
            interruptible: spec.interruptible,
            pid,
            child_pid: None,
            uid,
            user: user.clone(),
            birth: birth.clone(),
            created_at,
            lease_id: Some(spec.lease_id.into()),
            auto_place,
            cpu: spec.cpu,
            cmd: spec.cmd.iter().take(16).cloned().collect(),
            cpu_since: None,
        };

        let mut tf = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .custom_flags(libc::O_NOFOLLOW)
            .mode(0o664)
            .open(&tmp_path)
            .map_err(|e| format!("create tmp ticket: {e}"))?;
        safe_group_perms(&tmp_path, 0o664, gid);
        if unsafe { libc::flock(tf.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            let _ = fs::remove_file(&tmp_path);
            return Err("flock new ticket failed".into());
        }
        let payload = serde_json::to_string(&meta).map_err(|e| format!("json ticket: {e}"))?;
        if let Err(e) = tf
            .write_all(payload.as_bytes())
            .and_then(|_| tf.write_all(b"\n"))
            .and_then(|_| tf.sync_all())
        {
            let _ = fs::remove_file(&tmp_path);
            return Err(format!("write ticket: {e}"));
        }
        if let Err(e) = fs::rename(&tmp_path, &final_path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(format!("rename ticket: {e}"));
        }
        held.push(HeldTicket {
            path: final_path,
            file: tf,
            meta,
        });
    }
    Ok(held)
}

pub fn create_ticket(layout: &TargetLayout, spec: &TicketSpec<'_>) -> Result<HeldTicket, String> {
    Ok(create_gang_tickets(std::slice::from_ref(layout), spec)?.remove(0))
}

fn probe_and_reap_ticket(path: &Path, reap: bool) -> Option<(TicketMeta, u32)> {
    let mut file = OpenOptions::new().read(true).open(path).ok()?;
    let file_uid = file.metadata().ok()?.uid();
    let fd = file.as_raw_fd();
    if unsafe { libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) } == 0 {
        if reap && inode_matches(&file, path) {
            let _ = fs::remove_file(path);
        }
        unsafe { libc::flock(fd, libc::LOCK_UN) };
        return None;
    }
    let mut raw = String::new();
    let _ = file.read_to_string(&mut raw);
    let meta = serde_json::from_str::<TicketMeta>(&raw).unwrap_or_else(|_| {
        let name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown")
            .to_string();
        let seq = name
            .split('-')
            .next()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        TicketMeta {
            ticket: name,
            seq,
            target: String::new(),
            owner: "legacy-flock".into(),
            priority: None,
            ram_gb: 0.0,
            gpu_mode: GpuMode::Exclusive,
            interruptible: false,
            pid: 0,
            child_pid: None,
            uid: file_uid,
            user: String::new(),
            birth: String::new(),
            created_at: 0.0,
            lease_id: None,
            auto_place: false,
            cpu: CpuRequest::default(),
            cmd: vec![],
            cpu_since: None,
        }
    });
    Some((meta, file_uid))
}

pub(crate) fn list_raw_live_tickets(tickets_dir: &Path) -> Result<Vec<(TicketMeta, u32)>, String> {
    let mut live = Vec::new();
    for entry in fs::read_dir(tickets_dir)
        .map_err(|e| format!("read tickets {}: {e}", tickets_dir.display()))?
        .flatten()
    {
        if entry
            .file_name()
            .to_str()
            .is_some_and(is_valid_ticket_filename)
        {
            if let Some(pair) = probe_and_reap_ticket(&entry.path(), true) {
                live.push(pair);
            }
        }
    }
    Ok(live)
}

fn discover_lock_targets(lock_root: &Path, configured: &[String]) -> Vec<String> {
    let mut targets = configured.to_vec();
    if let Ok(entries) = fs::read_dir(lock_root) {
        for e in entries.flatten() {
            if e.path().join("tickets").is_dir() {
                if let Some(name) = e.file_name().to_str().filter(|n| is_safe_target_token(n)) {
                    if !targets.iter().any(|t| t == name) {
                        targets.push(name.to_string());
                    }
                }
            }
        }
    }
    targets.sort();
    targets.dedup();
    targets
}

fn lock_root_has_any_legacy_ticket(lock_root: &Path) -> bool {
    discover_lock_targets(lock_root, &[])
        .into_iter()
        .any(|target| {
            let td = lock_root.join(&target).join("tickets");
            td.exists()
                && list_raw_live_tickets(&td)
                    .is_ok_and(|live| live.iter().any(|(m, _)| m.priority.is_none()))
        })
}

/// Global-mode ticket ordering: any live legacy ticket forces pure monotonic `seq` FIFO everywhere.
pub fn list_live_tickets_ordered(tickets_dir: &Path) -> Result<Vec<TicketMeta>, String> {
    let mut live: Vec<TicketMeta> = list_raw_live_tickets(tickets_dir)?
        .into_iter()
        .map(|(m, _)| m)
        .collect();
    let global_legacy = tickets_dir
        .parent()
        .and_then(|p| p.parent())
        .is_some_and(lock_root_has_any_legacy_ticket)
        || live.iter().any(|t| t.priority.is_none());
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    live.sort_by(|a, b| {
        if global_legacy {
            a.seq.cmp(&b.seq).then_with(|| a.ticket.cmp(&b.ticket))
        } else {
            effective_priority(a.priority, a.created_at as u64, now, false)
                .cmp(&effective_priority(
                    b.priority,
                    b.created_at as u64,
                    now,
                    false,
                ))
                .then_with(|| a.seq.cmp(&b.seq))
                .then_with(|| a.ticket.cmp(&b.ticket))
        }
    });
    Ok(live)
}

fn write_holder_json(
    state_dir: &Path,
    lock_group: Option<&str>,
    meta: &TicketMeta,
    child_pid: Option<u32>,
) -> Result<(), String> {
    let holder = state_dir.join("holder.json");
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);
    let mut updated = meta.clone();
    updated.child_pid = child_pid;
    let mut val = serde_json::to_value(&updated).map_err(|e| format!("holder json: {e}"))?;
    if let Some(obj) = val.as_object_mut() {
        obj.insert("acquired_at".into(), serde_json::json!(now));
    }
    let body = serde_json::to_string_pretty(&val).map_err(|e| format!("holder json: {e}"))?;
    atomic_write(&holder, format!("{body}\n").as_bytes(), 0o664)?;
    safe_group_perms(&holder, 0o664, resolve_lock_gid(lock_group));
    Ok(())
}

fn clear_holder_json(state_dir: &Path, ticket_name: &str) {
    let holder = state_dir.join("holder.json");
    if let Ok(raw) = fs::read_to_string(&holder) {
        let matched = serde_json::from_str::<serde_json::Value>(&raw)
            .ok()
            .and_then(|v| v.get("ticket")?.as_str().map(|s| s == ticket_name))
            .unwrap_or(false);
        if matched {
            let _ = fs::remove_file(&holder);
        }
    }
}

// ---------------------------------------------------------------------------
// Atomic Node RAM Reservations & Active Lease Registry
// ---------------------------------------------------------------------------

pub struct RamReservationGuard {
    lock_root: PathBuf,
    lock_group: Option<String>,
    target: String,
    lease_id: String,
}

impl Drop for RamReservationGuard {
    fn drop(&mut self) {
        let _ = release_ram_reservation(
            &self.lock_root,
            self.lock_group.as_deref(),
            &self.target,
            &self.lease_id,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub fn reserve_ram_atomic(
    cfg: &KeelConfig,
    target: &str,
    lease_id: &str,
    owner: &str,
    ram_gb: f64,
    uses_gpu: bool,
    live_total_and_avail: Option<(f64, f64)>,
) -> Result<RamReservationGuard, String> {
    let mode = if uses_gpu {
        GpuMode::Shared
    } else {
        GpuMode::None
    };
    register_active_lease_atomic(
        cfg,
        target,
        lease_id,
        owner,
        ram_gb,
        mode,
        live_total_and_avail,
    )
}

pub(crate) fn read_reservation_entries(
    lock_root: &Path,
    target: &str,
) -> Result<Vec<ActiveLeaseEntry>, String> {
    let path = lock_root.join(target).join("state/ram-reservations.json");
    match fs::read(&path) {
        Ok(raw) => serde_json::from_slice(&raw)
            .map_err(|_| format!("invalid RAM reservations on {target}")),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(format!("could not read RAM reservations on {target}: {e}")),
    }
}

fn register_active_lease_atomic(
    cfg: &KeelConfig,
    target: &str,
    lease_id: &str,
    owner: &str,
    ram_gb: f64,
    gpu_mode: GpuMode,
    live_total_and_avail: Option<(f64, f64)>,
) -> Result<RamReservationGuard, String> {
    if !ram_gb.is_finite() || ram_gb < 0.0 {
        return Err("invalid RAM reservation".into());
    }
    let lock_root = cfg.effective_lock_dir();
    let host_lock = if ram_gb > 0.0 {
        let node = cfg
            .node_by_lock_target(target)
            .ok_or_else(|| format!("unknown node config for {target}"))?;
        let first = memory::host_nodes(cfg, node)
            .next()
            .ok_or("unknown memory host")?;
        let host_layout =
            ensure_target_layout(lock_root, cfg.lock_group.as_deref(), &first.lock_target)?;
        let lock = memory::locked_file(
            &host_layout.state_dir.join("host-memory.lock"),
            false,
            0o664,
        )
        .map_err(|e| format!("could not serialize host RAM admission: {e}"))?;
        memory::check_admission(
            cfg,
            node,
            memory::Admission::Reserve(lease_id),
            ram_gb,
            gpu_mode != GpuMode::None,
            live_total_and_avail,
        )?;
        Some(lock)
    } else {
        None
    };
    let _host_lock = host_lock;
    let layout = ensure_target_layout(lock_root, cfg.lock_group.as_deref(), target)?;
    let _regs = lock_registers(std::slice::from_ref(&layout))?;
    let res_path = layout.state_dir.join("ram-reservations.json");
    let mut entries = read_reservation_entries(lock_root, target)?;
    entries.retain(reservation_alive);
    if entries.iter().any(|e| e.lease_id == lease_id) {
        return Err(format!("lease {lease_id} already active on {target}"));
    }

    let uses_gpu = gpu_mode != GpuMode::None;

    let pid = std::process::id();
    entries.push(ActiveLeaseEntry {
        lease_id: lease_id.into(),
        owner: owner.into(),
        ram_gb,
        gpu_mode,
        uses_gpu,
        pid,
        birth: proc_birth(pid),
        child_pid: None,
        child_birth: None,
        created_at: Utc::now().timestamp(),
    });
    let payload = serde_json::to_string_pretty(&entries).map_err(|e| format!("ram json: {e}"))?;
    atomic_write(&res_path, format!("{payload}\n").as_bytes(), 0o664)?;
    safe_group_perms(
        &res_path,
        0o664,
        resolve_lock_gid(cfg.lock_group.as_deref()),
    );

    Ok(RamReservationGuard {
        lock_root: lock_root.to_path_buf(),
        lock_group: cfg.lock_group.clone(),
        target: target.into(),
        lease_id: lease_id.into(),
    })
}

pub(crate) fn reservation_alive(e: &ActiveLeaseEntry) -> bool {
    is_lease_pid_alive(e.pid, &e.birth)
        || e.child_pid
            .zip(e.child_birth.as_deref())
            .is_some_and(|(pid, birth)| is_lease_pid_alive(pid, birth))
}

/// Record the spawned child's PID/birth into each active lease record so telemetry recognizes
/// the setsid child and its descendants as leased rather than external/manual.
fn record_lease_child_pid(
    lock_root: &Path,
    lock_group: Option<&str>,
    targets: &[String],
    lease_id: &str,
    child_pid: u32,
) {
    let child_birth = proc_birth(child_pid);
    let gid = resolve_lock_gid(lock_group);
    for target in targets {
        let Ok(layout) = ensure_target_layout(lock_root, lock_group, target) else {
            continue;
        };
        let Ok(_regs) = lock_registers(std::slice::from_ref(&layout)) else {
            continue;
        };
        let res_path = layout.state_dir.join("ram-reservations.json");
        let Ok(mut entries) = fs::read_to_string(&res_path)
            .ok()
            .and_then(|s| serde_json::from_str::<Vec<ActiveLeaseEntry>>(&s).ok())
            .ok_or(())
        else {
            continue;
        };
        let mut changed = false;
        for entry in entries.iter_mut().filter(|e| e.lease_id == lease_id) {
            entry.child_pid = Some(child_pid);
            entry.child_birth = Some(child_birth.clone());
            changed = true;
        }
        if changed {
            if let Ok(body) = serde_json::to_string_pretty(&entries) {
                let _ = atomic_write(&res_path, format!("{body}\n").as_bytes(), 0o664);
                safe_group_perms(&res_path, 0o664, gid);
            }
        }
    }
}

fn release_ram_reservation(
    lock_root: &Path,
    lock_group: Option<&str>,
    target: &str,
    lease_id: &str,
) -> Result<(), String> {
    let layout = ensure_target_layout(lock_root, lock_group, target)?;
    let _regs = lock_registers(std::slice::from_ref(&layout))?;
    let res_path = layout.state_dir.join("ram-reservations.json");
    if let Ok(mut entries) = fs::read_to_string(&res_path)
        .ok()
        .and_then(|s| serde_json::from_str::<Vec<ActiveLeaseEntry>>(&s).ok())
        .ok_or(())
    {
        entries.retain(|e| e.lease_id != lease_id);
        let body = serde_json::to_string_pretty(&entries).unwrap_or_else(|_| "[]".into());
        let _ = atomic_write(&res_path, format!("{body}\n").as_bytes(), 0o664);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Crash-Proof Remote Scopes
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RemoteScopeRecord {
    pub lease_id: String,
    pub host: String,
    pub unit: String,
    pub targets: Vec<String>,
    pub owner: String,
    pub local_pid: u32,
    pub local_birth: String,
    pub max_until: i64,
    pub orphaned: bool,
}

impl RemoteScopeRecord {
    pub fn needs_fence_or_reap(&self) -> bool {
        self.orphaned || !is_lease_pid_alive(self.local_pid, &self.local_birth)
    }

    fn expired(&self, now: i64) -> bool {
        now >= self.max_until
    }

    fn matches_id(&self, id: &str) -> bool {
        self.lease_id == id
            && (self.unit == format!("keel-{id}.scope") || self.unit == format!("fleet-{id}.scope"))
    }
}

fn remote_scopes_dir(lock_root: &Path, lock_group: Option<&str>) -> Result<PathBuf, String> {
    ensure_subdir(lock_root, lock_group, "remote-scopes", 0o1775, true)
}

pub fn write_remote_scope_record(
    lock_root: &Path,
    lock_group: Option<&str>,
    rec: &RemoteScopeRecord,
) -> Result<(), String> {
    let dir = remote_scopes_dir(lock_root, lock_group)?;
    let body = serde_json::to_string_pretty(rec).map_err(|e| format!("scope json: {e}"))?;
    let p = dir.join(format!("{}.json", rec.lease_id));
    atomic_write(&p, format!("{body}\n").as_bytes(), 0o644)?;
    safe_group_perms(&p, 0o644, resolve_lock_gid(lock_group));
    Ok(())
}

fn remove_remote_scope_record(lock_root: &Path, lock_group: Option<&str>, lease_id: &str) {
    if let Ok(dir) = remote_scopes_dir(lock_root, lock_group) {
        let _ = fs::remove_file(dir.join(format!("{lease_id}.json")));
    }
}

/// Validate that a `remote-scopes/` directory entry basename is strictly `<valid_lease_id>.json`
/// with no path separators or traversal components.
fn validated_scope_entry_stem(file_name: &str) -> Option<&str> {
    if file_name.contains('/') || file_name.contains('\\') || file_name.contains("..") {
        return None;
    }
    let stem = file_name.strip_suffix(".json")?;
    is_valid_lease_id(stem).then_some(stem)
}

/// Inspect remote scope records for `target`. Fails closed on unreadable, malformed, or mismatched
/// records for remote targets so forged `lease_id` fields can never cause path traversal or silent bypass.
pub fn unverified_remote_scope_for_target(
    cfg: &KeelConfig,
    target: &str,
) -> Result<Option<RemoteScopeRecord>, String> {
    guest::check_fence(cfg, target)?;
    let dir = cfg.effective_lock_dir().join("remote-scopes");
    let is_remote = cfg
        .node_by_lock_target(target)
        .is_some_and(NodeConfig::is_remote);
    let now_ts = Utc::now().timestamp();
    let entries = match fs::read_dir(&dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            return if is_remote {
                Err(format!(
                    "{target} fenced: remote-scopes directory unreadable ({e}); failing closed"
                ))
            } else {
                Ok(None)
            }
        }
    };
    for entry in entries {
        let Ok(e) = entry else {
            if is_remote {
                return Err(format!(
                    "{target} fenced: failed reading remote-scopes entry (failing closed)"
                ));
            }
            continue;
        };
        let p = e.path();
        if p.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        let fname = e.file_name();
        let fname_str = fname.to_string_lossy();
        let Some(expected_stem) = validated_scope_entry_stem(&fname_str) else {
            if is_remote {
                return Err(format!(
                    "{target} fenced: invalid remote-scope filename {fname_str}; failing closed"
                ));
            }
            continue;
        };
        let raw = match fs::read_to_string(&p) {
            Ok(s) => s,
            Err(err) if is_remote => return Err(format!("{target} fenced: unreadable remote-scope record {fname_str} ({err}); failing closed")),
            Err(_) => continue,
        };
        let rec = match serde_json::from_str::<RemoteScopeRecord>(&raw) {
            Ok(r) => r,
            Err(err) if is_remote => return Err(format!("{target} fenced: malformed remote-scope record {fname_str} ({err}); failing closed")),
            Err(_) => continue,
        };
        if !rec.matches_id(expected_stem) {
            if is_remote {
                return Err(format!("{target} fenced: mismatched lease_id in remote-scope record {fname_str}; failing closed"));
            }
            continue;
        }
        if rec.targets.iter().any(|t| t == target) {
            if rec.expired(now_ts) || rec.needs_fence_or_reap() {
                return Ok(Some(rec));
            }
            if rec.local_birth.is_empty() {
                return Err(format!(
                    "{target} fenced: missing remote scope owner identity"
                ));
            }
        }
    }
    Ok(None)
}

fn collect_remote_fences(cfg: &KeelConfig, targets: &[String], now_ts: u64) -> Vec<RemoteFence> {
    targets
        .iter()
        .filter_map(
            |target| match unverified_remote_scope_for_target(cfg, target) {
                Ok(Some(rec)) => {
                    let reason = if rec.orphaned {
                        FenceReason::Orphaned {
                            lease_id: rec.lease_id,
                            host: rec.host,
                            unit: rec.unit,
                        }
                    } else if u64::try_from(rec.max_until).is_ok_and(|u| now_ts >= u) {
                        FenceReason::Expired {
                            lease_id: rec.lease_id,
                            host: rec.host,
                            unit: rec.unit,
                        }
                    } else {
                        FenceReason::DeadOwner {
                            lease_id: rec.lease_id,
                            host: rec.host,
                            unit: rec.unit,
                        }
                    };
                    Some(RemoteFence {
                        target: target.clone(),
                        reason,
                    })
                }
                Err(detail) => Some(RemoteFence {
                    target: target.clone(),
                    reason: FenceReason::UnreadableOrCorrupt { detail },
                }),
                Ok(None) => None,
            },
        )
        .collect()
}

fn run_cmd_with_timeout(
    program: &str,
    args: &[&str],
    timeout: Duration,
) -> Result<std::process::Output, String> {
    run_cmd_with_timeout_env(program, args, timeout, &[])
}

/// Run `program` with a deadline, first removing `env_remove` variables from its environment.
pub(crate) fn run_cmd_with_timeout_env(
    program: &str,
    args: &[&str],
    timeout: Duration,
    env_remove: &[String],
) -> Result<std::process::Output, String> {
    let mut command = Command::new(program);
    command
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for key in env_remove {
        command.env_remove(key);
    }
    let mut child = command
        .spawn()
        .map_err(|e| format!("spawn {program}: {e}"))?;
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => {
                return child
                    .wait_with_output()
                    .map_err(|e| format!("output {program}: {e}"))
            }
            Ok(None) if Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("{program} timed out after {}s", timeout.as_secs()));
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(50)),
            Err(e) => return Err(format!("wait {program}: {e}")),
        }
    }
}

/// Stop a validated remote scope on an allowlisted host and prove it stopped.
pub fn stop_and_verify_remote_scope(
    cfg: &KeelConfig,
    host: &str,
    unit: &str,
) -> Result<bool, String> {
    validate_remote_host(cfg, host)?;
    if !is_valid_remote_unit(unit) {
        return Err(format!("refusing to stop invalid unit '{unit}'"));
    }
    let stop_cmd = format!("systemctl --user stop {unit}");
    let check_cmd = format!("systemctl --user is-active {unit}");
    let extra = [
        "-o",
        "ServerAliveInterval=5",
        "-o",
        "ServerAliveCountMax=2",
        "--",
        host,
    ];
    let stop_args: Vec<&str> = SSH_BASE_OPTS
        .iter()
        .chain(&extra)
        .copied()
        .chain([stop_cmd.as_str()])
        .collect();
    let _ = run_cmd_with_timeout(
        "/usr/bin/ssh",
        &stop_args,
        Duration::from_secs(REMOTE_CMD_TIMEOUT_SECS),
    );

    let check_args: Vec<&str> = SSH_BASE_OPTS
        .iter()
        .chain(&extra)
        .copied()
        .chain([check_cmd.as_str()])
        .collect();
    let out = run_cmd_with_timeout(
        "/usr/bin/ssh",
        &check_args,
        Duration::from_secs(REMOTE_CMD_TIMEOUT_SECS),
    )?;
    verified_scope_state(
        host,
        unit,
        out.status.code().unwrap_or(255),
        &String::from_utf8_lossy(&out.stdout),
    )
}

fn verified_scope_state(host: &str, unit: &str, code: i32, state: &str) -> Result<bool, String> {
    if code == 255 {
        return Err(format!(
            "ssh transport failed verifying {unit} on {host} (failing closed)"
        ));
    }
    match state.trim() {
        "inactive" | "failed" | "unknown" => Ok(true),
        "active" | "activating" | "deactivating" | "reloading" => Ok(false),
        other => Err(format!(
            "unrecognized remote scope state '{other}' (rc={code}) on {host}"
        )),
    }
}

// ---------------------------------------------------------------------------
// Pause-Window Probing & Shared Preflight Snapshot Builder
// ---------------------------------------------------------------------------

fn parse_pause_window_json(raw: &str) -> Result<PauseWindowState, String> {
    let val = serde_json::from_str::<serde_json::Value>(raw)
        .map_err(|e| format!("invalid pause-window JSON: {e}"))?;
    let state = val
        .get("state")
        .and_then(|x| x.as_str())
        .unwrap_or("closed");
    Ok(PauseWindowState::from_raw(
        state,
        val.get("until").and_then(|x| x.as_i64()),
    ))
}

fn probe_pause_window_live(
    cfg: &KeelConfig,
    ssh_host: Option<&str>,
    window_file: &str,
    timeout: Duration,
) -> Result<PauseWindowState, String> {
    if let Some(host) = ssh_host {
        validate_remote_host(cfg, host)?;
        let clean = window_file.replace(['\'', '"', '$', '`'], "");
        let cmd = match clean.strip_prefix("~/") {
            Some(rest) => format!("cat \"$HOME/{rest}\" 2>/dev/null || echo '{{}}'"),
            None => format!("cat '{clean}' 2>/dev/null || echo '{{}}'"),
        };
        let args: Vec<&str> = SSH_BASE_OPTS
            .iter()
            .copied()
            .chain(["--", host, cmd.as_str()])
            .collect();
        let out = run_cmd_with_timeout("/usr/bin/ssh", &args, timeout)?;
        if !out.status.success() {
            return Err(format!("pause-window probe unreachable on {host}"));
        }
        parse_pause_window_json(&String::from_utf8_lossy(&out.stdout))
    } else {
        let expanded = window_file
            .strip_prefix("~/")
            .and_then(|r| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(r)))
            .unwrap_or_else(|| PathBuf::from(window_file));
        let raw = fs::read_to_string(&expanded)
            .map_err(|e| format!("pause-window file {} unreadable: {e}", expanded.display()))?;
        parse_pause_window_json(&raw)
    }
}

/// Parse remote `linux_nvidia_remote_preflight_cmd` output and fail closed on either unleased
/// visible compute apps or cross-user VRAM usage above `external_gpu_mem_mb`.
pub fn evaluate_remote_nvidia_preflight(
    nc: &NodeConfig,
    stdout: &str,
    resident_patterns: &[&str],
    live_lease: Option<&ActiveLeaseSummary>,
    pause_window_open: bool,
) -> Result<(), String> {
    let (gpu_s, apps_s) = stdout
        .split_once("@@APPS@@")
        .filter(|(gpu, _)| crate::telemetry::complete_gpu_probe(gpu))
        .ok_or("incomplete remote GPU preflight")?;
    let gpu = parse_nvidia_gpu_csv_full(gpu_s);
    let empty_cgroups = HashMap::new();
    let apps = parse_nvidia_apps_csv(
        apps_s,
        resident_patterns,
        pause_window_open,
        live_lease,
        &empty_cgroups,
        true,
    );
    if let Some(reason) = detect_nvidia_external_busy(
        nc,
        &apps,
        gpu.mem_used_mib,
        gpu.mem_total_mib,
        live_lease,
        pause_window_open,
    ) {
        return Err(reason);
    }
    Ok(())
}

fn probe_remote_nvidia_unleased_live(
    cfg: &KeelConfig,
    target: &str,
    live_lease: Option<&ActiveLeaseSummary>,
) -> Result<(), String> {
    let nc = cfg
        .node_by_lock_target(target)
        .ok_or_else(|| format!("unknown node {target}"))?;
    let jump = nc
        .via_ssh_host
        .as_deref()
        .or(nc.ssh_host.as_deref())
        .ok_or_else(|| format!("no ssh_host for {target}"))?;
    validate_remote_host(cfg, jump)?;
    let nvsmi = linux_nvidia_remote_preflight_cmd(nc.gpu_selector().as_deref());
    let cmd = match nc
        .peer_alias
        .as_deref()
        .filter(|p| is_safe_ssh_host_token(p))
    {
        Some(peer) => {
            format!("timeout 6 ssh -n -o BatchMode=yes -o ConnectTimeout=5 -- '{peer}' '{nvsmi}'")
        }
        None => format!("timeout 6 bash -c '{nvsmi}'"),
    };
    let args: Vec<&str> = SSH_BASE_OPTS
        .iter()
        .copied()
        .chain(["--", jump, cmd.as_str()])
        .collect();
    let out = run_cmd_with_timeout(
        "/usr/bin/ssh",
        &args,
        Duration::from_secs(REMOTE_CMD_TIMEOUT_SECS),
    )?;
    if !out.status.success() {
        return Err(format!("preflight unreachable checking {target}"));
    }
    let patterns = cfg.resident_patterns_for_node(&nc.name);
    let pause_open = nc.pause_window_file.is_some();
    evaluate_remote_nvidia_preflight(
        nc,
        &String::from_utf8_lossy(&out.stdout),
        &patterns,
        live_lease,
        pause_open,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_target_node_state(
    cfg: &KeelConfig,
    nc: &NodeConfig,
    target: &str,
    gpu_mode: GpuMode,
    ram_gb: f64,
    no_preflight: bool,
    fresh_state: Option<&KeelState>,
    thermal_state: Option<&KeelState>,
    state_override: Option<&KeelState>,
    live_lease: Option<&ActiveLeaseSummary>,
    active_lock_exclusive: bool,
    active_lock_shared: bool,
) -> (NodeState, Option<i64>) {
    let (reachable, mut ram_total, mut ram_avail, ext_busy, ext_reason) = if no_preflight {
        (true, nc.ram_total_gb, None, false, None)
    } else if let Some(st) = fresh_state {
        match st
            .nodes
            .iter()
            .find(|n| n.name == nc.name || n.lock_target == target)
        {
            Some(node) => {
                let tot = node
                    .ram_total_gb
                    .map(|total| total.min(nc.ram_total_gb.unwrap_or(total)));
                let avail = match (node.ram_available_gb, tot) {
                    (Some(a), Some(t)) => Some(a.min(t)),
                    (a, _) => a,
                };
                (
                    node.reachable,
                    tot,
                    avail,
                    node.external_manual_busy,
                    node.external_manual_reason.clone(),
                )
            }
            None => (false, None, None, false, None),
        }
    } else if !nc.is_remote() {
        let pats = cfg.resident_patterns_for_node(&nc.name);
        let live =
            probe_local_hardware_inline(nc, &pats, &cfg.gpu_process_hints, live_lease, false);
        (
            live.reachable,
            live.ram_total_gb,
            live.ram_available_gb,
            live.external_manual_busy,
            live.external_manual_reason,
        )
    } else if gpu_mode != GpuMode::None {
        match probe_remote_nvidia_unleased_live(cfg, target, live_lease) {
            Ok(()) => (true, nc.ram_total_gb, nc.ram_total_gb, false, None),
            Err(e) if e.contains("unreachable") => (false, None, None, false, None),
            Err(e) => (true, nc.ram_total_gb, nc.ram_total_gb, true, Some(e)),
        }
    } else {
        (true, nc.ram_total_gb, nc.ram_total_gb, false, None)
    };
    if ram_gb > 0.0 && state_override.is_none() {
        (ram_total, ram_avail) = memory::budget_sample(cfg, nc)
            .map_or((None, None), |(total, available)| {
                (Some(total), Some(available))
            });
    }

    let thermal_hold = if no_preflight {
        None
    } else {
        active_hold(
            &cfg.thermal,
            &nc.name,
            thermal_state.and_then(|st| st.thermal.get(&nc.name)),
            Utc::now().timestamp(),
        )
        .map(str::to_owned)
    };

    let mut pause_until = None;
    let pause_window = if !no_preflight {
        if let Some(wf) = &nc.pause_window_file {
            let win = if let Some(st) = state_override {
                let s = st
                    .pause_windows
                    .get(wf)
                    .map(String::as_str)
                    .unwrap_or("closed");
                PauseWindowState::from_raw(s, st.pause_window_until.get(wf).copied())
            } else {
                let host = nc
                    .pause_window_ssh_host
                    .as_deref()
                    .or(nc.via_ssh_host.as_deref());
                probe_pause_window_live(cfg, host, wf, Duration::from_secs(REMOTE_CMD_TIMEOUT_SECS))
                    .unwrap_or(PauseWindowState::Unknown)
            };
            if let PauseWindowState::Open { until_epoch } = win {
                pause_until = until_epoch.map(|u| u as i64);
            }
            win
        } else {
            PauseWindowState::NoneConfigured
        }
    } else {
        PauseWindowState::NoneConfigured
    };

    (
        NodeState {
            target: target.to_string(),
            is_remote: nc.is_remote(),
            reachable,
            ram_total_gb: ram_total,
            ram_available_gb: ram_avail,
            ram_safety_margin_gb: ram_total.map_or(0.0, |total| memory::host_floor(cfg, nc, total)),
            resident_baseline_gb: memory::host_nodes(cfg, nc)
                .map(|n| n.resident_baseline_gb)
                .fold(0.0, f64::max),
            gpu_wired_limit_gb: nc.gpu_wired_limit_gb,
            external_manual_busy: ext_busy,
            external_manual_reason: ext_reason,
            pause_window,
            active_lock_exclusive,
            active_lock_shared,
            thermal_hold,
        },
        pause_until,
    )
}

pub fn preflight_check(
    cfg: &KeelConfig,
    targets: &[String],
    ram_gb: f64,
    gpu_mode: GpuMode,
    state_override: Option<&KeelState>,
) -> Result<(), String> {
    let lock_root = cfg.effective_lock_dir();
    let loaded;
    let fresh_state = match state_override {
        Some(s) => Some(s),
        None => {
            loaded = load_fresh_state(cfg, 30);
            loaded.as_ref()
        }
    };
    let recent_thermal = if fresh_state.is_none()
        && gpu_mode != GpuMode::None
        && targets.iter().any(|t| {
            cfg.node_by_lock_target(t)
                .is_some_and(|nc| cfg.thermal.thresholds_for(&nc.name).is_some())
        }) {
        load_fresh_state(cfg, THERMAL_LATCH_MAX_AGE_SECS)
    } else {
        None
    };
    let thermal_state = fresh_state.or(recent_thermal.as_ref());
    let (live_leases, _) = read_lock_holders(lock_root, targets, &cfg.private_caller_patterns);
    let now = Utc::now().timestamp().max(0) as u64;
    // Fences are absolute; never probe a fenced machine to explain a wait.
    if let Some(AcquireOutcome::Wait { reason, .. }) = fence_check(cfg, targets) {
        return Err(reason);
    }

    let mut nodes = Vec::with_capacity(targets.len());
    let mut active_leases = Vec::new();
    for target in targets {
        let nc = cfg
            .node_by_lock_target(target)
            .ok_or_else(|| format!("unknown target '{target}'"))?;
        if ram_gb > 0.0 && state_override.is_none() {
            memory::check_admission(
                cfg,
                nc,
                memory::Admission::Reserve(""),
                ram_gb,
                gpu_mode != GpuMode::None,
                None,
            )?;
        }
        for e in read_live_lease_entries(lock_root, target) {
            active_leases.push(ActiveLease {
                lease_id: e.lease_id,
                ticket: None,
                targets: vec![target.clone()],
                owner: e.owner,
                priority: Priority::P1,
                gpu_mode: GpuMode::None,
                ram_gb: e.ram_gb,
                interruptible: false,
                started_at: e.created_at.max(0) as u64,
                max_until: None,
                owner_alive: true,
                remote_scope: None,
            });
        }
        let (ns, _) = build_target_node_state(
            cfg,
            nc,
            target,
            gpu_mode,
            ram_gb,
            false,
            fresh_state,
            thermal_state,
            state_override,
            live_leases.get(target),
            false,
            false,
        );
        nodes.push(ns);
    }

    let snap = ClusterSnapshot {
        nodes,
        active_leases,
        queued: vec![QueuedRequest {
            lease_id: "preflight".into(),
            ticket: "preflight".into(),
            seq: 0,
            targets: targets.to_vec(),
            owner: "preflight".into(),
            priority: Some(Priority::P1),
            gpu_mode,
            ram_gb,
            interruptible: false,
            created_at: now,
            max_secs: 60,
            no_preflight: false,
            notify_target: None,
        }],
        remote_fences: Vec::new(),
        legacy_fifo_mode: false,
    };
    match decide_single_request(&snap, "preflight", now) {
        SingleDecision::Grant { .. } => Ok(()),
        SingleDecision::Defer { reason, .. } => Err(reason.to_string()),
        SingleDecision::Fatal(reason) => Err(reason.to_string()),
    }
}

// ---------------------------------------------------------------------------
// Core `keel run` Execution Engine (Thin Shell Around Pure `scheduler::decide`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct RunOptions {
    pub targets: Vec<String>,
    /// Run on whichever one of `targets` can take the lease first (`--node auto`).
    pub auto_place: bool,
    pub ram_gb: f64,
    pub cpu: CpuRequest,
    pub gpu_mode: GpuMode,
    pub priority: Priority,
    pub max_secs: u64,
    pub timeout_secs: u64,
    pub yield_grace_secs: u64,
    pub owner: String,
    pub job_key: Option<String>,
    pub lease_id: Option<String>,
    pub notify: Option<String>,
    pub remote: bool,
    pub interruptible: bool,
    pub no_preflight: bool,
    pub cmd: Vec<String>,
}

struct PreparedRun {
    non_preempting: bool,
    /// The lease's targets; for `auto_place` the candidates until one is selected.
    targets: Vec<String>,
    auto_place: bool,
    remote: bool,
    lease_id: String,
    job_key: Option<KeyGuard>,
    safe_owner: String,
    notify_owner: String,
    notify_target: Option<String>,
    remote_host: Option<String>,
    remote_unit: Option<String>,
    pause_watchers: Vec<(Option<String>, String)>,
    ram_gb: f64,
    cpu: CpuRequest,
    gpu_mode: GpuMode,
    priority: Priority,
    max_secs: u64,
    timeout_secs: u64,
    yield_grace_secs: u64,
    interruptible: bool,
    no_preflight: bool,
    cmd: Vec<String>,
    queued_at: Instant,
    durable: Option<DurableJob>,
}

/// This process's claim on a durable `keel enqueue` job record.
struct DurableJob {
    store: JobStore,
    id: String,
    /// Queue position to re-enter at when this waiter replaces one that died.
    restore: Option<(u64, f64)>,
    /// The job's original `--timeout`; a restarted waiter only gets what is left of it.
    queue_timeout_secs: u64,
    expires_at: Option<i64>,
}

impl PreparedRun {
    /// Point the run at `targets`: the remote host and pause-window watchers follow them.
    fn bind_targets(&mut self, cfg: &KeelConfig, targets: Vec<String>) -> Result<(), String> {
        self.remote_host = if self.remote {
            let h = targets
                .iter()
                .find_map(|t| cfg.node_by_lock_target(t).and_then(|n| n.ssh_host.clone()))
                .ok_or_else(|| "no allowlisted remote ssh_host for --remote target".to_string())?;
            validate_remote_host(cfg, &h)?;
            Some(h)
        } else {
            None
        };
        self.pause_watchers = if self.no_preflight {
            Vec::new()
        } else {
            targets
                .iter()
                .filter_map(|t| {
                    let nc = cfg.node_by_lock_target(t)?;
                    let wf = nc.pause_window_file.clone()?;
                    Some((
                        nc.pause_window_ssh_host
                            .clone()
                            .or_else(|| nc.via_ssh_host.clone()),
                        wf,
                    ))
                })
                .collect()
        };
        self.targets = targets;
        Ok(())
    }

    /// True once `keel release` asked this durable job to stop.
    fn release_requested(&self) -> bool {
        self.durable
            .as_ref()
            .is_some_and(|job| job.store.cancel_requested(&job.id))
    }

    fn queue_exit(&self) -> Option<i32> {
        if STOP_REQUESTED.load(Ordering::SeqCst) || self.release_requested() {
            return Some(EXIT_SIGNAL);
        }
        let expired = self.timeout_secs > 0
            && self.queued_at.elapsed().as_secs() >= self.timeout_secs
            || self
                .durable
                .as_ref()
                .and_then(|job| job.expires_at)
                .is_some_and(|t| Utc::now().timestamp() >= t);
        expired.then_some(EXIT_TIMEOUT)
    }

    fn sleep_queued(&self, delay: Duration) {
        let delay = if self.timeout_secs == 0 {
            delay
        } else {
            delay.min(
                Duration::from_secs(self.timeout_secs).saturating_sub(self.queued_at.elapsed()),
            )
        };
        std::thread::sleep(delay);
    }

    fn ticket_spec<'a>(&'a self, cfg: &'a KeelConfig) -> TicketSpec<'a> {
        TicketSpec {
            owner: &self.safe_owner,
            priority: self.priority,
            ram_gb: self.ram_gb,
            gpu_mode: self.gpu_mode,
            interruptible: self.interruptible,
            cpu: self.cpu,
            lease_id: &self.lease_id,
            cmd: &self.cmd,
            lock_group: cfg.lock_group.as_deref(),
            private_patterns: &cfg.private_caller_patterns,
        }
    }

    /// Remember where a durable job lines up, for the waiter that may have to replace this one.
    fn save_position(&self, (seq, at): (u64, f64)) {
        let Some(job) = self.durable.as_ref().filter(|job| job.restore.is_none()) else {
            return;
        };
        if let Err(e) = job.store.update(&job.id, |rec| {
            rec.ticket_seq = Some(seq);
            rec.ticket_created_at = Some(at);
            Ok(())
        }) {
            eprintln!("[keel] {}: warning: queue position not saved ({e})", job.id);
        }
    }

    /// `(seq, created_at)` for this lease in every CPU queue: that of its GPU ticket if it has one.
    fn cpu_position(&self, tickets: &[HeldTicket]) -> (u64, f64) {
        if let Some(t) = tickets.first() {
            return (t.meta.seq, t.meta.created_at);
        }
        if let Some(position) = self.durable.as_ref().and_then(|job| job.restore) {
            return position;
        }
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        let position = (now.as_nanos() as u64, now.as_secs_f64());
        if !self.cpu.is_none() {
            self.save_position(position);
        }
        position
    }

    /// Record the final outcome of a durable job (no-op for a plain `keel run`).
    fn close_job(&self, state: JobState, exit_code: Option<i32>, detail: &str) {
        if let Some(job) = &self.durable {
            if let Err(e) = job.store.finalize(&job.id, state, exit_code, detail) {
                eprintln!("[keel] {}: warning: job record not closed ({e})", job.id);
            }
        }
    }
}

struct AcquiredLease {
    active_files: Vec<File>,
    _ram_guards: Vec<RamReservationGuard>,
    cpu: CpuClaim,
    effective_max_secs: u64,
    pause_until_cap: Option<i64>,
}

enum AcquireOutcome {
    Ready(AcquiredLease),
    Wait { reason: String, backoff: Duration },
    Fatal(String),
}

impl From<cpu::Denied> for AcquireOutcome {
    fn from(denied: cpu::Denied) -> Self {
        match denied {
            cpu::Denied::Wait(reason) => AcquireOutcome::Wait {
                reason,
                backoff: Duration::from_secs(1),
            },
            cpu::Denied::Never(reason) => AcquireOutcome::Fatal(reason),
        }
    }
}

enum AcquireExit {
    ExitCode(i32),
    Error(String),
}

fn prepare_run(cfg: &KeelConfig, opts: &RunOptions) -> Result<PreparedRun, String> {
    if opts.cmd.is_empty() {
        return Err("missing command after --".into());
    }
    if !opts.ram_gb.is_finite() || opts.ram_gb < 0.0 {
        return Err(format!("invalid --ram value ({})", opts.ram_gb));
    }
    let mut targets = opts.targets.clone();
    targets.sort();
    targets.dedup();
    if targets.is_empty() {
        return Err("run requires at least one target".into());
    }
    for t in &targets {
        if !cfg.is_known_target(t) {
            return Err(format!("unknown target '{t}'"));
        }
    }
    if let Some(nt) = &opts.notify {
        if !cfg.is_allowed_notify_target(nt) {
            return Err(format!("rejected non-allowlisted notify target '{nt}'"));
        }
    }
    let lease_id = match &opts.lease_id {
        Some(id) if is_valid_lease_id(id) => id.clone(),
        Some(id) => return Err(format!("invalid --lease-id '{id}'")),
        None => generate_lease_id(),
    };
    let remote_unit = opts.remote.then(|| format!("keel-{lease_id}.scope"));
    let (safe_owner, _) = mask_caller_label(&opts.owner, &cfg.private_caller_patterns);
    let notify_owner = sanitize_notify_token(&opts.owner, &cfg.private_caller_patterns);

    let mut prep = PreparedRun {
        non_preempting: opts.auto_place,
        targets: Vec::new(),
        auto_place: opts.auto_place,
        remote: opts.remote,
        lease_id,
        job_key: None,
        safe_owner,
        notify_owner,
        notify_target: opts.notify.clone(),
        remote_host: None,
        remote_unit,
        pause_watchers: Vec::new(),
        ram_gb: opts.ram_gb,
        cpu: opts.cpu,
        gpu_mode: opts.gpu_mode,
        priority: opts.priority,
        max_secs: opts.max_secs,
        timeout_secs: opts.timeout_secs,
        yield_grace_secs: opts.yield_grace_secs,
        interruptible: opts.interruptible,
        no_preflight: opts.no_preflight,
        cmd: opts.cmd.clone(),
        queued_at: Instant::now(),
        durable: None,
    };
    if prep.auto_place {
        // Each candidate is bound in turn while the lease waits; one is kept once it wins.
        prep.targets = targets;
    } else {
        prep.bind_targets(cfg, targets)?;
    }
    Ok(prep)
}

fn build_run_snapshot(
    cfg: &KeelConfig,
    prep: &PreparedRun,
    layouts: &[TargetLayout],
    tickets: &[HeldTicket],
    now: u64,
) -> Result<(ClusterSnapshot, Option<i64>), String> {
    let lock_root = cfg.effective_lock_dir();
    let fresh_state = (!prep.no_preflight)
        .then(|| load_fresh_state(cfg, 30))
        .flatten();
    let recent_thermal = if fresh_state.is_none()
        && !prep.no_preflight
        && prep.gpu_mode != GpuMode::None
        && prep.targets.iter().any(|t| {
            cfg.node_by_lock_target(t)
                .is_some_and(|nc| cfg.thermal.thresholds_for(&nc.name).is_some())
        }) {
        load_fresh_state(cfg, THERMAL_LATCH_MAX_AGE_SECS)
    } else {
        None
    };
    let thermal_state = fresh_state.as_ref().or(recent_thermal.as_ref());
    let (live_leases, _) =
        read_lock_holders(lock_root, &prep.targets, &cfg.private_caller_patterns);
    let remote_fences = collect_remote_fences(cfg, &prep.targets, now);
    let legacy_fifo_mode = lock_root_has_any_legacy_ticket(lock_root);

    let mut nodes = Vec::with_capacity(prep.targets.len());
    let mut active_leases = Vec::new();
    let mut min_pause_until: Option<i64> = None;

    for target in &prep.targets {
        let nc = cfg
            .node_by_lock_target(target)
            .ok_or_else(|| format!("unknown target '{target}'"))?;
        let live_entries = read_live_lease_entries(lock_root, target);
        for e in &live_entries {
            active_leases.push(ActiveLease {
                lease_id: e.lease_id.clone(),
                ticket: None,
                targets: vec![target.clone()],
                owner: e.owner.clone(),
                priority: Priority::P1,
                gpu_mode: e.gpu_mode,
                ram_gb: e.ram_gb,
                interruptible: false,
                started_at: e.created_at.max(0) as u64,
                max_until: None,
                owner_alive: true,
                remote_scope: None,
            });
        }
        let tdir = lock_root.join(target);
        let is_flocked = tdir.join("active.lock").exists()
            && probe_file_flocked(&tdir.join("active.lock")).unwrap_or(false);
        if is_flocked {
            if let Some(hm) = fs::read_to_string(tdir.join("state/holder.json"))
                .ok()
                .and_then(|s| serde_json::from_str::<TicketMeta>(&s).ok())
                // A killed supervisor leaves holder.json; an unlocked ticket cannot hold the GPU.
                .filter(|hm| {
                    is_valid_ticket_filename(&hm.ticket)
                        && probe_file_flocked(&tdir.join("tickets").join(&hm.ticket)) == Some(true)
                })
            {
                let lid = hm.lease_id.clone().unwrap_or_else(|| hm.ticket.clone());
                if let Some(ex) = active_leases
                    .iter_mut()
                    .find(|a| a.lease_id == lid && a.targets.contains(target))
                {
                    ex.ticket = Some(hm.ticket);
                    ex.priority = hm.priority.unwrap_or(Priority::P1);
                    ex.interruptible = hm.interruptible;
                } else {
                    active_leases.push(ActiveLease {
                        lease_id: lid,
                        ticket: Some(hm.ticket),
                        targets: vec![target.clone()],
                        owner: hm.owner,
                        priority: hm.priority.unwrap_or(Priority::P1),
                        gpu_mode: hm.gpu_mode,
                        ram_gb: hm.ram_gb,
                        interruptible: hm.interruptible,
                        started_at: hm.created_at.max(0.0) as u64,
                        max_until: None,
                        owner_alive: true,
                        remote_scope: None,
                    });
                }
            }
        }
        let any_shared = live_entries.iter().any(|e| e.gpu_mode == GpuMode::Shared);
        let any_excl = live_entries
            .iter()
            .any(|e| e.gpu_mode == GpuMode::Exclusive);
        let active_excl = any_excl || (!any_shared && is_flocked);
        let (ns, pu) = build_target_node_state(
            cfg,
            nc,
            target,
            prep.gpu_mode,
            prep.ram_gb,
            prep.no_preflight,
            fresh_state.as_ref(),
            thermal_state,
            None,
            live_leases.get(target),
            active_excl,
            any_shared,
        );
        if let Some(u) = pu {
            min_pause_until = Some(min_pause_until.map_or(u, |prev| prev.min(u)));
        }
        nodes.push(ns);
    }

    let active_tickets: Vec<String> = active_leases
        .iter()
        .filter_map(|a| a.ticket.clone())
        .collect();
    let active_ids: Vec<String> = active_leases.iter().map(|a| a.lease_id.clone()).collect();
    let mut queued_by_id: HashMap<String, QueuedRequest> = HashMap::new();
    for layout in layouts {
        for (meta, _) in list_raw_live_tickets(&layout.tickets_dir)? {
            let lid = meta.lease_id.clone().unwrap_or_else(|| meta.ticket.clone());
            if lid != prep.lease_id
                && (active_tickets.contains(&meta.ticket) || active_ids.contains(&lid))
            {
                continue;
            }
            let entry = queued_by_id
                .entry(lid.clone())
                .or_insert_with(|| QueuedRequest {
                    lease_id: lid.clone(),
                    ticket: meta.ticket.clone(),
                    seq: meta.seq,
                    targets: Vec::new(),
                    owner: meta.owner.clone(),
                    priority: meta.priority,
                    gpu_mode: meta.gpu_mode,
                    ram_gb: meta.ram_gb,
                    interruptible: meta.interruptible,
                    created_at: meta.created_at.max(0.0) as u64,
                    max_secs: if lid == prep.lease_id {
                        prep.max_secs
                    } else {
                        0
                    },
                    no_preflight: lid == prep.lease_id && prep.no_preflight,
                    notify_target: None,
                });
            if !entry.targets.iter().any(|t| t == &layout.target) {
                entry.targets.push(layout.target.clone());
            }
        }
    }
    queued_by_id
        .entry(prep.lease_id.clone())
        .or_insert_with(|| QueuedRequest {
            lease_id: prep.lease_id.clone(),
            ticket: tickets
                .first()
                .map(|t| t.meta.ticket.clone())
                .unwrap_or_else(|| prep.lease_id.clone()),
            seq: tickets.first().map(|t| t.meta.seq).unwrap_or(0),
            targets: prep.targets.clone(),
            owner: prep.safe_owner.clone(),
            priority: Some(prep.priority),
            gpu_mode: prep.gpu_mode,
            ram_gb: prep.ram_gb,
            interruptible: prep.interruptible,
            created_at: now,
            max_secs: prep.max_secs,
            no_preflight: prep.no_preflight,
            notify_target: prep.notify_target.clone(),
        });

    Ok((
        ClusterSnapshot {
            nodes,
            active_leases,
            queued: queued_by_id.into_values().collect(),
            remote_fences,
            legacy_fifo_mode,
        },
        min_pause_until,
    ))
}

fn acquire_kernel_flocks(
    layouts: &[TargetLayout],
    gpu_mode: GpuMode,
) -> Result<Option<Vec<File>>, String> {
    if gpu_mode == GpuMode::None {
        return Ok(Some(Vec::new()));
    }
    let flag = if gpu_mode == GpuMode::Exclusive {
        libc::LOCK_EX | libc::LOCK_NB
    } else {
        libc::LOCK_SH | libc::LOCK_NB
    };
    let mut files = Vec::with_capacity(layouts.len());
    for layout in layouts {
        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&layout.active_lock)
            .or_else(|_| OpenOptions::new().read(true).open(&layout.active_lock))
            .map_err(|e| format!("open {}: {e}", layout.active_lock.display()))?;
        if !flock_retry(f.as_raw_fd(), flag).unwrap_or(false)
            || !inode_matches(&f, &layout.active_lock)
        {
            return Ok(None);
        }
        files.push(f);
    }
    Ok(Some(files))
}

fn send_yield_signals(
    cfg: &KeelConfig,
    prep: &PreparedRun,
    layouts: &[TargetLayout],
    snapshot: &ClusterSnapshot,
    signals: &[(String, Option<String>)],
) {
    // The scheduler sees only the requested GPUs. Check the same host-wide budget
    // used at admission, including pending reservations on sibling GPUs.
    if prep.ram_gb > 0.0 && !signals.is_empty() {
        let holders: Vec<_> = snapshot
            .active_leases
            .iter()
            .filter(|a| {
                a.ticket.is_some()
                    && signals
                        .iter()
                        .any(|(t, ticket)| a.ticket == *ticket && a.targets.contains(t))
            })
            .map(|a| a.lease_id.as_str())
            .collect();
        if !prep.targets.iter().all(|t| {
            cfg.node_by_lock_target(t).is_some_and(|node| {
                memory::check_admission(
                    cfg,
                    node,
                    memory::Admission::AfterYield(&holders),
                    prep.ram_gb,
                    true,
                    None,
                )
                .is_ok()
            })
        }) {
            return;
        }
    }
    for (target, ticket) in signals {
        if let (Some(name), Some(layout)) = (ticket, layouts.iter().find(|l| l.target == *target)) {
            let _ = write_yield_signal(&layout.state_dir, name);
        }
    }
}

fn fence_check(cfg: &KeelConfig, targets: &[String]) -> Option<AcquireOutcome> {
    for target in targets {
        match unverified_remote_scope_for_target(cfg, target) {
            Ok(Some(rec)) => {
                return Some(AcquireOutcome::Wait {
                    reason: format!(
                        "{target} fenced by unverified remote scope {} on {} (lease {})",
                        rec.unit, rec.host, rec.lease_id
                    ),
                    backoff: Duration::from_secs(1),
                });
            }
            Err(detail) => {
                return Some(AcquireOutcome::Wait {
                    reason: format!("{target} fenced by {detail}"),
                    backoff: Duration::from_secs(1),
                });
            }
            Ok(None) => {}
        }
    }
    None
}

/// Check contention before running hardware probes.
fn cheap_contention_check(
    cfg: &KeelConfig,
    prep: &PreparedRun,
    layouts: &[TargetLayout],
    tickets: &[HeldTicket],
) -> Option<AcquireOutcome> {
    if let Some(wait) = fence_check(cfg, &prep.targets) {
        return Some(wait);
    }
    let lock_root = cfg.effective_lock_dir();
    if prep.gpu_mode == GpuMode::None {
        return None;
    }

    let flag = if prep.gpu_mode == GpuMode::Exclusive {
        libc::LOCK_EX | libc::LOCK_NB
    } else {
        libc::LOCK_SH | libc::LOCK_NB
    };
    let global_legacy = lock_root_has_any_legacy_ticket(lock_root);
    for (layout, ticket) in layouts.iter().zip(tickets.iter()) {
        // 1. Check active.lock availability without forking any hardware probes.
        if let Ok(f) = OpenOptions::new().read(true).open(&layout.active_lock) {
            if flock_retry(f.as_raw_fd(), flag).unwrap_or(false) {
                unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_UN) };
            } else {
                // An auto-placed lease never preempts: it would stop work on every busy candidate.
                if !global_legacy
                    && !prep.non_preempting
                    && matches!(prep.priority, Priority::P0 | Priority::P1)
                {
                    if let Ok(raw) = fs::read_to_string(layout.state_dir.join("holder.json")) {
                        if let Ok(hm) = serde_json::from_str::<TicketMeta>(&raw) {
                            if hm.priority == Some(Priority::P2) && hm.interruptible {
                                // Only the scheduler can check whether yielding would free
                                // enough memory on every target before signalling the holder.
                                return None;
                            }
                        }
                    }
                }
                return Some(AcquireOutcome::Wait {
                    reason: format!("{} GPU lock is busy", layout.target),
                    backoff: Duration::from_millis(200),
                });
            }
        }

        // 2. Check ticket queue order cheaply before running hardware preflight.
        if let Ok(ordered) = list_live_tickets_ordered(&layout.tickets_dir) {
            for ahead in ordered {
                if ahead.ticket == ticket.meta.ticket {
                    break;
                }
                let can_share = !global_legacy
                    && prep.gpu_mode == GpuMode::Shared
                    && ahead.gpu_mode == GpuMode::Shared
                    && ahead.priority.is_some();
                if !can_share {
                    // A queued ticket is not a running holder. A yield written
                    // here would kill an aged P2 as soon as it finally starts.
                    return Some(AcquireOutcome::Wait {
                        reason: format!("{} queued behind {}", layout.target, ahead.owner),
                        backoff: Duration::from_millis(200),
                    });
                }
            }
        }
    }
    None
}

fn memory_hold(cfg: &KeelConfig, prep: &PreparedRun) -> Option<AcquireOutcome> {
    if prep.ram_gb > 0.0 {
        for node in prep
            .targets
            .iter()
            .filter_map(|target| cfg.node_by_lock_target(target))
        {
            if let Err(reason) = memory::check_hold(cfg, node) {
                return Some(AcquireOutcome::Wait {
                    reason,
                    backoff: Duration::from_secs(2),
                });
            }
        }
    }
    None
}

fn try_acquire_once(
    cfg: &KeelConfig,
    prep: &PreparedRun,
    layouts: &[TargetLayout],
    tickets: &[HeldTicket],
) -> AcquireOutcome {
    if let Some(early_wait) =
        memory_hold(cfg, prep).or_else(|| cheap_contention_check(cfg, prep, layouts, tickets))
    {
        return early_wait;
    }

    let now = Utc::now().timestamp().max(0) as u64;
    let (snapshot, mut pause_until_cap) = match build_run_snapshot(cfg, prep, layouts, tickets, now)
    {
        Ok(pair) => pair,
        Err(e) => return AcquireOutcome::Fatal(e),
    };
    let actions = crate::scheduler::decide_with_hosts(&snapshot, now, &|a, b| {
        cfg.node_by_lock_target(&a.target)
            .zip(cfg.node_by_lock_target(&b.target))
            .is_some_and(|(a, b)| memory::same_host(a, b))
    });
    let mut effective_max_secs = match crate::scheduler::decision_for(actions, &prep.lease_id) {
        SingleDecision::Grant {
            effective_max_secs,
            yield_signals,
        } => {
            if !prep.non_preempting {
                send_yield_signals(cfg, prep, layouts, &snapshot, &yield_signals);
            }
            effective_max_secs
        }
        SingleDecision::Defer {
            reason,
            backoff_ms,
            yield_signals,
        } => {
            if !prep.non_preempting {
                send_yield_signals(cfg, prep, layouts, &snapshot, &yield_signals);
            }
            return AcquireOutcome::Wait {
                reason: reason.to_string(),
                backoff: Duration::from_millis(backoff_ms),
            };
        }
        SingleDecision::Fatal(reason) => return AcquireOutcome::Fatal(reason.to_string()),
    };

    let active_files = match acquire_kernel_flocks(layouts, prep.gpu_mode) {
        Ok(Some(files)) => files,
        Ok(None) => {
            return AcquireOutcome::Wait {
                reason: "GPU lock busy".into(),
                backoff: Duration::from_millis(150),
            }
        }
        Err(e) => return AcquireOutcome::Fatal(e),
    };

    // Eliminate TOCTOU / stale state.json windows on local Linux NVIDIA exclusive leases:
    // re-probe each locked GPU live before registering the lease or spawning the child.
    if !prep.no_preflight && prep.gpu_mode == GpuMode::Exclusive {
        for target in &prep.targets {
            let Some(nc) = cfg.node_by_lock_target(target) else {
                continue;
            };
            if !nc.is_remote() && nc.effective_kind() == NodeKind::LinuxNvidia {
                let pats = cfg.resident_patterns_for_node(&nc.name);
                let live = probe_linux_hardware_inline(nc, &pats, None, false);
                if !live.reachable {
                    return AcquireOutcome::Wait {
                        reason: format!("{target} is unreachable"),
                        backoff: Duration::from_secs(1),
                    };
                }
                if live.external_manual_busy {
                    return AcquireOutcome::Wait {
                        reason: live
                            .external_manual_reason
                            .unwrap_or_else(|| format!("external/manual GPU activity on {target}")),
                        backoff: Duration::from_secs(1),
                    };
                }
            }
        }
    }

    // Atomically budget all declared RAM per physical host, including remote CPU-only leases.
    let mut ram_guards = Vec::new();
    for target in &prep.targets {
        if prep.gpu_mode == GpuMode::None && prep.ram_gb == 0.0 {
            continue;
        }
        match register_active_lease_atomic(
            cfg,
            target,
            &prep.lease_id,
            &prep.safe_owner,
            prep.ram_gb,
            prep.gpu_mode,
            None,
        ) {
            Ok(g) => ram_guards.push(g),
            Err(reason) => {
                return AcquireOutcome::Wait {
                    reason,
                    backoff: Duration::from_secs(1),
                }
            }
        }
    }

    if !prep.pause_watchers.is_empty() {
        for (host, wf) in &prep.pause_watchers {
            let res = probe_pause_window_live(
                cfg,
                host.as_deref(),
                wf,
                Duration::from_secs(REMOTE_CMD_TIMEOUT_SECS),
            )
            .and_then(|w| {
                let until = match w {
                    PauseWindowState::Open { until_epoch } => until_epoch.map(|u| u as i64),
                    _ => None,
                };
                check_pause_window_fit(&w, Utc::now().timestamp().max(0) as u64, effective_max_secs)
                    .map(|cap| (until, cap))
            });
            match res {
                Ok((until, cap)) => {
                    effective_max_secs = cap;
                    if let Some(u) = until {
                        pause_until_cap = Some(pause_until_cap.map_or(u, |prev| prev.min(u)));
                    }
                }
                Err(reason) => {
                    return AcquireOutcome::Wait {
                        reason,
                        backoff: Duration::from_secs(2),
                    }
                }
            }
        }
    }

    // A previous owner may have crashed between the snapshot and our
    // flock. Slow gang probes can also outlive a sample or a pause window.
    if let Some(wait) = fence_check(cfg, &prep.targets).or_else(|| memory_hold(cfg, prep)) {
        return wait;
    }
    if let Some(until) = pause_until_cap {
        let win = PauseWindowState::Open {
            until_epoch: Some(until as u64),
        };
        match check_pause_window_fit(
            &win,
            Utc::now().timestamp().max(0) as u64,
            effective_max_secs,
        ) {
            Ok(cap) => effective_max_secs = cap,
            Err(reason) => {
                return AcquireOutcome::Wait {
                    reason,
                    backoff: Duration::from_secs(1),
                }
            }
        }
    }

    AcquireOutcome::Ready(AcquiredLease {
        active_files,
        _ram_guards: ram_guards,
        cpu: CpuClaim::default(),
        effective_max_secs,
        pause_until_cap,
    })
}

/// A remote job that outlived its lease on one GPU still uses the cores of the whole host.
fn sibling_fence(cfg: &KeelConfig, prep: &PreparedRun) -> Option<AcquireOutcome> {
    if prep.cpu.is_none() {
        return None;
    }
    prep.targets
        .iter()
        .filter_map(|t| cfg.node_by_lock_target(t))
        .flat_map(|n| memory::host_nodes(cfg, n))
        .filter(|n| !prep.targets.contains(&n.lock_target))
        .find_map(|n| {
            let rec = unverified_remote_scope_for_target(cfg, &n.lock_target).ok()??;
            Some(AcquireOutcome::Wait {
                reason: format!(
                    "cores on {} may still be used by remote scope {} (lease {})",
                    rec.host, rec.unit, rec.lease_id
                ),
                backoff: Duration::from_secs(1),
            })
        })
}

/// Pass every gate, cores last: a lease that anything else holds back never reserves cores, and
/// one that waits for cores holds neither GPU locks nor RAM.
fn try_acquire(
    cfg: &KeelConfig,
    prep: &PreparedRun,
    layouts: &[TargetLayout],
    tickets: &[HeldTicket],
    claim: &mut CpuClaim,
) -> AcquireOutcome {
    let check_load = !prep.no_preflight;
    if let Err(denied) = claim.peek(cfg, &prep.targets, prep.cpu, check_load) {
        return denied.into();
    }
    let outcome =
        sibling_fence(cfg, prep).unwrap_or_else(|| try_acquire_once(cfg, prep, layouts, tickets));
    let AcquireOutcome::Ready(mut acquired) = outcome else {
        claim.blocked_elsewhere();
        return outcome;
    };
    let spec = prep.ticket_spec(cfg);
    match claim.commit(cfg, &prep.targets, &spec, prep.auto_place, check_load) {
        Ok(()) => {
            acquired.cpu = std::mem::take(claim);
            AcquireOutcome::Ready(acquired)
        }
        Err(denied) => denied.into(),
    }
}

fn acquire_loop(
    cfg: &KeelConfig,
    prep: &PreparedRun,
    layouts: &[TargetLayout],
    tickets: &[HeldTicket],
) -> Result<AcquiredLease, AcquireExit> {
    let mut claim = CpuClaim::at(prep.cpu_position(tickets));
    let mut last_reason = String::new();
    let mut consecutive_same_wait = 0u32;
    loop {
        if let Some(code) = prep.queue_exit() {
            return Err(AcquireExit::ExitCode(code));
        }
        match try_acquire(cfg, prep, layouts, tickets, &mut claim) {
            AcquireOutcome::Ready(acquired) => return Ok(acquired),
            AcquireOutcome::Fatal(err) => return Err(AcquireExit::Error(err)),
            AcquireOutcome::Wait { reason, backoff } => {
                if reason != last_reason {
                    eprintln!("[keel] {}: waiting ({reason})", prep.lease_id);
                    last_reason = reason;
                    consecutive_same_wait = 0;
                } else {
                    consecutive_same_wait = consecutive_same_wait.saturating_add(1);
                }
                // Gently back off repeated identical waits up to 500 ms so queued waiters stay low-CPU.
                let scaled = if consecutive_same_wait >= 4 && backoff < Duration::from_millis(500) {
                    (backoff * 2).min(Duration::from_millis(500))
                } else {
                    backoff
                };
                prep.sleep_queued(scaled);
            }
        }
    }
}

/// `--node auto`: offer the lease to each candidate in turn, freest first, and keep the first one
/// that grants it. The lease holds a ticket on every candidate, so it keeps its place in each
/// queue and starts on whichever candidate frees first; its other tickets drop once it wins.
fn acquire_auto(
    cfg: &KeelConfig,
    prep: &mut PreparedRun,
    layouts: &mut Vec<TargetLayout>,
    tickets: &mut Vec<HeldTicket>,
) -> Result<AcquiredLease, AcquireExit> {
    let mut candidates = std::mem::take(&mut prep.targets);
    let position = prep.cpu_position(tickets);
    let mut claims: Vec<CpuClaim> = candidates.iter().map(|_| CpuClaim::at(position)).collect();
    let mut next_try = vec![Instant::now(); candidates.len()];
    let mut reasons = vec![String::new(); candidates.len()];
    let mut last_summary = String::new();
    let result = 'acquire: loop {
        let state = (!prep.no_preflight)
            .then(|| load_fresh_state(cfg, 30))
            .flatten();
        let free_gb: Vec<Option<f64>> = candidates
            .iter()
            .map(|t| {
                state
                    .as_ref()?
                    .nodes
                    .iter()
                    .find(|n| n.lock_target == *t)?
                    .ram_available_gb
            })
            .collect();
        let mut failed = Vec::new();
        let mut won = None;
        let fits: Vec<bool> = candidates
            .iter()
            .map(|t| cpu::fits_now(cfg, t, &prep.lease_id, prep.cpu, state.as_ref()))
            .collect();
        for i in rank_candidates(cfg, &candidates, &fits, &free_gb) {
            if let Some(code) = prep.queue_exit() {
                break 'acquire Err(AcquireExit::ExitCode(code));
            }
            if Instant::now() < next_try[i] {
                continue;
            }
            let target = &candidates[i];
            let outcome = if let Err(e) = prep.bind_targets(cfg, vec![target.clone()]) {
                AcquireOutcome::Fatal(e)
            } else if layouts.is_empty() {
                try_acquire(cfg, prep, &[], &[], &mut claims[i])
            } else {
                try_acquire(cfg, prep, &layouts[i..=i], &tickets[i..=i], &mut claims[i])
            };
            match outcome {
                AcquireOutcome::Ready(acquired) => {
                    won = Some((i, acquired));
                    break;
                }
                AcquireOutcome::Wait { reason, backoff } => {
                    next_try[i] = Instant::now() + backoff.max(Duration::from_millis(200));
                    reasons[i] = reason;
                }
                AcquireOutcome::Fatal(reason) => {
                    reasons[i] = reason;
                    failed.push(i);
                }
            }
        }
        if let Some((i, acquired)) = won {
            if !layouts.is_empty() {
                *layouts = vec![layouts.swap_remove(i)];
                *tickets = vec![tickets.swap_remove(i)];
            }
            eprintln!(
                "[keel] {}: auto-placed on {} (candidates: {})",
                prep.lease_id,
                candidates[i],
                candidates.join(",")
            );
            return Ok(acquired);
        }
        let mut last_failure = String::new();
        failed.sort_unstable_by(|a, b| b.cmp(a));
        for i in failed {
            if !layouts.is_empty() {
                layouts.remove(i);
                tickets.remove(i);
            }
            claims.remove(i);
            next_try.remove(i);
            last_failure = reasons.remove(i);
            eprintln!(
                "[keel] {}: {} can never take this lease ({last_failure})",
                prep.lease_id,
                candidates.remove(i)
            );
        }
        if candidates.is_empty() {
            break Err(AcquireExit::Error(format!(
                "no candidate node can take this lease ({last_failure})"
            )));
        }
        let summary = reasons
            .iter()
            .filter(|r| !r.is_empty())
            .cloned()
            .collect::<Vec<_>>()
            .join("; ");
        if summary != last_summary {
            eprintln!("[keel] {}: waiting ({summary})", prep.lease_id);
            last_summary = summary;
        }
        let wake = next_try.iter().min().copied().unwrap_or_else(Instant::now);
        prep.sleep_queued(
            wake.saturating_duration_since(Instant::now())
                .clamp(Duration::from_millis(50), Duration::from_secs(2)),
        );
    };
    // Still unplaced: report against every remaining candidate.
    prep.remote_host = None;
    prep.pause_watchers.clear();
    prep.targets = candidates;
    result
}

/// Auto-placement order: hosts with the requested cores free, then fewest live leases, then most
/// free RAM per telemetry, then name.
fn rank_candidates(
    cfg: &KeelConfig,
    candidates: &[String],
    fits: &[bool],
    free_gb: &[Option<f64>],
) -> Vec<usize> {
    let lock_root = cfg.effective_lock_dir();
    let leases: Vec<usize> = candidates
        .iter()
        .map(|t| read_live_lease_entries(lock_root, t).len())
        .collect();
    let mut order: Vec<usize> = (0..candidates.len()).collect();
    order.sort_by(|&a, &b| {
        fits[b]
            .cmp(&fits[a])
            .then_with(|| leases[a].cmp(&leases[b]))
            .then_with(|| {
                let free = |i: usize| free_gb[i].unwrap_or(f64::NEG_INFINITY);
                free(b).total_cmp(&free(a))
            })
    });
    order
}

fn lease_deadline(start: i64, max_secs: u64) -> i64 {
    match max_secs {
        0 => i64::MAX,
        secs => start.saturating_add(i64::try_from(secs).unwrap_or(i64::MAX)),
    }
}

/// The command line that runs a job inside its own systemd scope on an SSH host.
fn remote_scope_cmd(unit: &str, setenv: &str, nice: bool, cmd: &[String]) -> String {
    let escaped = cmd
        .iter()
        .map(|a| shell_escape(a))
        .collect::<Vec<_>>()
        .join(" ");
    // Not `systemd-run --nice`, which refuses to start the job when it may not change priority.
    let nice = if nice {
        format!("nice -n {} ", cpu::BATCH_NICE)
    } else {
        String::new()
    };
    format!(
        "systemd-run --user --scope --unit {}{setenv} --collect -- {nice}{escaped}",
        unit.trim_end_matches(".scope")
    )
}

fn spawn_leased_child(
    cfg: &KeelConfig,
    prep: &PreparedRun,
    layouts: &[TargetLayout],
    tickets: &[HeldTicket],
    acquired: &AcquiredLease,
    max_until: i64,
) -> Result<Child, String> {
    let lock_root = cfg.effective_lock_dir();
    let lock_group = cfg.lock_group.as_deref();
    if let (Some(host), Some(unit)) = (&prep.remote_host, &prep.remote_unit) {
        let my_pid = std::process::id();
        let path = lock_root
            .join("remote-scopes")
            .join(format!("{}.json", prep.lease_id));
        if path.try_exists().map_err(|e| e.to_string())? {
            return Err(format!(
                "unverified prior remote scope for {}",
                prep.lease_id
            ));
        }
        write_remote_scope_record(
            lock_root,
            lock_group,
            &RemoteScopeRecord {
                lease_id: prep.lease_id.clone(),
                host: host.clone(),
                unit: unit.clone(),
                targets: prep.targets.clone(),
                owner: prep.safe_owner.clone(),
                local_pid: my_pid,
                local_birth: proc_birth(my_pid),
                max_until,
                orphaned: false,
            },
        )?;
    }

    let mut inherit_fds: Vec<RawFd> = acquired
        .active_files
        .iter()
        .map(AsRawFd::as_raw_fd)
        .collect();
    inherit_fds.extend(tickets.iter().map(|t| t.file.as_raw_fd()));
    inherit_fds.extend(acquired.cpu.fds());
    inherit_fds.extend(prep.job_key.iter().map(KeyGuard::fd));

    let cuda_visible_devices: Option<String> = if prep.gpu_mode != GpuMode::None {
        let mut indices = Vec::with_capacity(prep.targets.len());
        let mut all_indexed = !prep.targets.is_empty();
        for t in &prep.targets {
            match cfg.node_by_lock_target(t).and_then(|n| n.gpu_index) {
                Some(idx) => {
                    if !indices.contains(&idx) {
                        indices.push(idx);
                    }
                }
                None => {
                    all_indexed = false;
                    break;
                }
            }
        }
        all_indexed.then(|| {
            indices
                .into_iter()
                .map(|i| i.to_string())
                .collect::<Vec<_>>()
                .join(",")
        })
    } else {
        None
    };
    // An auto-placed lease tells its command where it landed.
    let selected_env: Vec<(&str, String)> = match prep.targets.first().filter(|_| prep.auto_place) {
        Some(t) => std::iter::once(("KEEL_SELECTED_NODE", t.clone()))
            .chain(
                cfg.node_by_lock_target(t)
                    .and_then(|n| n.ssh_host.clone())
                    .map(|h| ("KEEL_SELECTED_SSH_HOST", h)),
            )
            .collect(),
        None => Vec::new(),
    };
    let is_remote = prep.remote_host.is_some();
    let cpu_env = acquired.cpu.cores().map_or_else(Vec::new, |cores| {
        // The caller's own settings say nothing about a remote host.
        cpu::thread_env(cores, |key| std::env::var(key).ok().filter(|_| !is_remote))
    });
    let nice = cpu::runs_nice(prep.cpu, prep.gpu_mode, prep.priority);

    let (program, program_args) =
        if let (Some(host), Some(unit)) = (&prep.remote_host, &prep.remote_unit) {
            let mut setenv_flag = cuda_visible_devices
                .as_deref()
                .map(|devs| format!(" --setenv=CUDA_VISIBLE_DEVICES={devs}"))
                .unwrap_or_default();
            for (key, val) in selected_env.iter().chain(&cpu_env) {
                setenv_flag.push_str(&format!(" --setenv={key}={}", shell_escape(val)));
            }
            let remote_cmd = remote_scope_cmd(unit, &setenv_flag, nice, &prep.cmd);
            let mut args: Vec<String> = SSH_BASE_OPTS.iter().map(|s| (*s).into()).collect();
            args.extend(
                [
                    "-o",
                    "ServerAliveInterval=15",
                    "-o",
                    "ServerAliveCountMax=4",
                    "--",
                ]
                .into_iter()
                .map(String::from),
            );
            args.push(host.clone());
            args.push(remote_cmd);
            ("/usr/bin/ssh".into(), args)
        } else {
            (prep.cmd[0].clone(), prep.cmd[1..].to_vec())
        };

    let mut command = Command::new(&program);
    command
        .args(&program_args)
        .stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());
    if prep.remote_host.is_none() {
        if let Some(devs) = &cuda_visible_devices {
            command.env("CUDA_VISIBLE_DEVICES", devs);
        }
    }
    command.envs(selected_env.iter().map(|(k, v)| (k, v)));
    if !is_remote && !cpu_env.is_empty() {
        command.envs(cpu_env);
        command.env(cpu::LEASE_ENV, &prep.lease_id);
    }
    if prep.auto_place && selected_env.len() == 1 {
        // A selected node without an SSH host must not inherit an outer run's value.
        command.env_remove("KEEL_SELECTED_SSH_HOST");
    }
    unsafe {
        command.pre_exec(move || {
            if libc::setsid() < 0 {
                return Err(std::io::Error::last_os_error());
            }
            if nice && libc::getpriority(libc::PRIO_PROCESS, 0) < cpu::BATCH_NICE {
                // Best effort: a job that keeps its normal priority is still a good job.
                libc::setpriority(libc::PRIO_PROCESS, 0, cpu::BATCH_NICE);
            }
            for &fd in &inherit_fds {
                let flags = libc::fcntl(fd, libc::F_GETFD);
                if flags < 0 || libc::fcntl(fd, libc::F_SETFD, flags & !libc::FD_CLOEXEC) < 0 {
                    return Err(std::io::Error::last_os_error());
                }
            }
            Ok(())
        });
    }

    let child = command.spawn().map_err(|e| {
        if prep.remote_host.is_some() {
            remove_remote_scope_record(lock_root, lock_group, &prep.lease_id);
        }
        format!("failed spawning command: {e}")
    })?;
    let child_pid = child.id();
    record_lease_child_pid(
        lock_root,
        lock_group,
        &prep.targets,
        &prep.lease_id,
        child_pid,
    );
    acquired.cpu.record_child(child_pid);
    if prep.gpu_mode == GpuMode::Exclusive {
        for (layout, ticket) in layouts.iter().zip(tickets.iter()) {
            if let Err(e) =
                write_holder_json(&layout.state_dir, lock_group, &ticket.meta, Some(child_pid))
            {
                eprintln!(
                    "[keel] {}: warning: failed writing holder record ({e})",
                    prep.lease_id
                );
            }
        }
    }
    Ok(child)
}

fn monitor_child(
    cfg: &KeelConfig,
    prep: &PreparedRun,
    layouts: &[TargetLayout],
    tickets: &[HeldTicket],
    acquired: &AcquiredLease,
    child: &mut Child,
) -> i32 {
    let start_instant = Instant::now();
    let max_dur = Duration::from_secs(acquired.effective_max_secs);
    let yield_grace = Duration::from_secs(prep.yield_grace_secs.max(1));
    let pause_recheck_every = if prep.pause_watchers.iter().all(|(h, _)| h.is_none()) {
        Duration::from_millis(200)
    } else {
        Duration::from_secs(5)
    };
    let mut last_pause_recheck = Instant::now();
    let mut pause_until_cap = acquired.pause_until_cap;
    let mut remote_probe_failures = vec![0; prep.pause_watchers.len()];

    loop {
        if prep.release_requested() {
            eprintln!(
                "[keel] {}: release requested, stopping child gracefully",
                prep.lease_id
            );
            terminate_child_pgroup(child, Duration::from_secs(3));
            return EXIT_SIGNAL;
        }
        if STOP_REQUESTED.load(Ordering::SeqCst) {
            eprintln!(
                "[keel] {}: signal received, stopping child gracefully",
                prep.lease_id
            );
            terminate_child_pgroup(child, Duration::from_secs(3));
            return EXIT_SIGNAL;
        }
        if prep.interruptible
            && prep.priority == Priority::P2
            && layouts
                .iter()
                .zip(tickets.iter())
                .any(|(l, t)| take_yield_signal(&l.state_dir, &t.meta.ticket))
        {
            eprintln!(
                "[keel] {}: P0/P1 cooperative yield requested (grace={}s)",
                prep.lease_id,
                yield_grace.as_secs()
            );
            return terminate_child_pgroup(child, yield_grace).unwrap_or(EXIT_YIELD);
        }
        if !prep.pause_watchers.is_empty() && last_pause_recheck.elapsed() >= pause_recheck_every {
            last_pause_recheck = Instant::now();
            if let Some(reason) = check_running_pause_windows(
                cfg,
                &prep.pause_watchers,
                &mut pause_until_cap,
                &mut remote_probe_failures,
                max_dur.saturating_sub(start_instant.elapsed()),
            ) {
                eprintln!(
                    "[keel] {}: {reason}, stopping job immediately",
                    prep.lease_id
                );
                terminate_child_pgroup(child, Duration::from_secs(5));
                return EXIT_TIMEOUT;
            }
        }
        if pause_until_cap.is_some_and(|u| Utc::now().timestamp() >= u - PAUSE_STOP_BUFFER_I64) {
            eprintln!(
                "[keel] {}: pause window closing, stopping job before resume",
                prep.lease_id
            );
            terminate_child_pgroup(child, Duration::from_secs(5));
            return EXIT_TIMEOUT;
        }
        match child.try_wait() {
            Ok(Some(st)) => return st.code().unwrap_or(1),
            Ok(None) => {}
            Err(e) => {
                terminate_child_pgroup(child, Duration::from_secs(3));
                eprintln!("[keel] {}: wait error: {e}", prep.lease_id);
                return 1;
            }
        }
        if acquired.effective_max_secs > 0 && start_instant.elapsed() >= max_dur {
            eprintln!(
                "[keel] {}: hard max TTL ({}s) exceeded",
                prep.lease_id, acquired.effective_max_secs
            );
            terminate_child_pgroup(child, Duration::from_secs(3));
            return EXIT_TIMEOUT;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

fn check_running_pause_windows(
    cfg: &KeelConfig,
    watchers: &[(Option<String>, String)],
    pause_until_cap: &mut Option<i64>,
    consecutive_remote_failures: &mut [u32],
    remaining: Duration,
) -> Option<String> {
    let started = Instant::now();
    for ((host, wf), failures) in watchers.iter().zip(consecutive_remote_failures) {
        let mut timeout = remaining
            .saturating_sub(started.elapsed())
            .min(Duration::from_secs(REMOTE_CMD_TIMEOUT_SECS));
        if let Some(until) = *pause_until_cap {
            let left = until
                .saturating_sub(PAUSE_STOP_BUFFER_I64)
                .saturating_sub(Utc::now().timestamp());
            timeout = timeout.min(Duration::from_secs(left.max(0) as u64));
        }
        if timeout.is_zero() {
            return Some("run or pause window deadline reached".into());
        }
        match probe_pause_window_live(cfg, host.as_deref(), wf, timeout) {
            Ok(PauseWindowState::Open {
                until_epoch: Some(u),
            }) => {
                *failures = 0;
                let u_i64 = u as i64;
                if Utc::now().timestamp() < u_i64 - PAUSE_STOP_BUFFER_I64 {
                    *pause_until_cap = Some(pause_until_cap.map_or(u_i64, |prev| prev.min(u_i64)));
                } else {
                    return Some("pause window deadline reached".into());
                }
            }
            Ok(PauseWindowState::Open { until_epoch: None }) => {
                return Some("pause window missing 'until' deadline".into())
            }
            Ok(other) => {
                return Some(format!(
                    "pause window closed early (state={})",
                    other.label()
                ))
            }
            Err(e) => {
                if host.is_some() {
                    *failures += 1;
                    if *failures < MAX_REMOTE_PAUSE_PROBE_FAILURES {
                        continue;
                    }
                }
                return Some(format!("pause window live check failed ({e})"));
            }
        }
    }
    None
}

fn cleanup_remote_scope(cfg: &KeelConfig, prep: &PreparedRun, max_until: i64) {
    let (Some(host), Some(unit)) = (&prep.remote_host, &prep.remote_unit) else {
        return;
    };
    let (lock_root, lock_group) = (cfg.effective_lock_dir(), cfg.lock_group.as_deref());
    for attempt in 0..3 {
        if matches!(stop_and_verify_remote_scope(cfg, host, unit), Ok(true)) {
            remove_remote_scope_record(lock_root, lock_group, &prep.lease_id);
            return;
        }
        if attempt < 2 {
            std::thread::sleep(Duration::from_secs(2));
        }
    }
    let my_pid = std::process::id();
    let _ = write_remote_scope_record(
        lock_root,
        lock_group,
        &RemoteScopeRecord {
            lease_id: prep.lease_id.clone(),
            host: host.clone(),
            unit: unit.clone(),
            targets: prep.targets.clone(),
            owner: prep.safe_owner.clone(),
            local_pid: my_pid,
            local_birth: proc_birth(my_pid),
            max_until,
            orphaned: true,
        },
    );
    eprintln!("[keel] WARNING: remote scope {unit} on {host} unverified; target fenced");
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct WaiterRecord {
    lease_id: String,
    targets: Vec<String>,
    #[serde(default)]
    priority: Option<Priority>,
    #[serde(default)]
    created_at: Option<i64>,
    #[serde(default)]
    auto_place: bool,
    owner: String,
    notify_target: Option<String>,
    gpu_mode: GpuMode,
    ram_gb: f64,
    #[serde(default, skip_serializing_if = "CpuRequest::is_none")]
    cpu: CpuRequest,
    pid: u32,
    birth: String,
}

/// Only an abrupt supervisor death leaves this record for the daemon to report.
struct WaiterRecordGuard(PathBuf);

impl Drop for WaiterRecordGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn write_waiter_record(cfg: &KeelConfig, prep: &PreparedRun) -> Result<WaiterRecordGuard, String> {
    let lock_group = cfg.lock_group.as_deref();
    let dir = ensure_subdir(
        cfg.effective_lock_dir(),
        lock_group,
        "waiters",
        0o1775,
        true,
    )?;
    let pid = std::process::id();
    let rec = WaiterRecord {
        lease_id: prep.lease_id.clone(),
        targets: prep.targets.clone(),
        priority: Some(prep.priority),
        created_at: Some(Utc::now().timestamp()),
        auto_place: prep.auto_place,
        owner: prep.notify_owner.clone(),
        notify_target: prep.notify_target.clone(),
        gpu_mode: prep.gpu_mode,
        ram_gb: prep.ram_gb,
        cpu: prep.cpu,
        pid,
        birth: proc_birth(pid),
    };
    let path = dir.join(format!("{}.json", prep.lease_id));
    let body = serde_json::to_vec(&rec).map_err(|e| format!("waiter json: {e}"))?;
    let gid = resolve_lock_gid(lock_group);
    // A second explicit --lease-id must not overwrite a live waiter's
    // records (including RAM reservations on another GPU of the same host).
    let _lock = lock_shared_file(&dir.join(".register.lock"), gid)
        .map_err(|e| format!("lock waiters: {e}"))?;
    if path.try_exists().map_err(|e| e.to_string())? {
        return Err(format!("lease {} already has a waiter", prep.lease_id));
    }
    atomic_write(&path, &body, 0o644)?;
    safe_group_perms(&path, 0o644, gid);
    Ok(WaiterRecordGuard(path))
}

fn read_waiter_records(cfg: &KeelConfig) -> impl Iterator<Item = (PathBuf, WaiterRecord)> {
    fs::read_dir(cfg.effective_lock_dir().join("waiters"))
        .into_iter()
        .flatten()
        .filter_map(|entry| {
            let entry = entry.ok()?;
            if !entry.file_type().ok()?.is_file() {
                return None;
            }
            let name = entry.file_name();
            let stem = validated_scope_entry_stem(name.to_str()?)?;
            let path = entry.path();
            let rec: WaiterRecord = serde_json::from_slice(&fs::read(&path).ok()?).ok()?;
            (rec.lease_id == stem).then_some((path, rec))
        })
}

fn report_dead_waiters(cfg: &KeelConfig) -> Vec<String> {
    let mut dead = Vec::new();
    for (path, rec) in read_waiter_records(cfg) {
        if !waiter_is_dead(rec.pid, &rec.birth) {
            continue;
        }
        let line = format!(
            "[keel daemon] {}: waiter pid {} died before finishing (queued job dropped, or running job left unsupervised)",
            rec.lease_id, rec.pid
        );
        append_job_log(cfg, &rec.lease_id, &line);
        if let Some(dest) = &rec.notify_target {
            let delivery = notify::notify(
                cfg,
                &NoticeContext {
                    lease_id: &rec.lease_id,
                    targets: &rec.targets,
                    owner: &rec.owner,
                    gpu_mode: rec.gpu_mode,
                    ram_gb: rec.ram_gb,
                    notify_target: dest,
                },
                &NotifyEvent::Failed {
                    detail: "waiter process died before finishing".into(),
                },
                None,
            );
            append_job_log(
                cfg,
                &rec.lease_id,
                &format!(
                    "[keel daemon] {}: notice 'failed' to {dest}: {}",
                    rec.lease_id,
                    delivery.describe()
                ),
            );
        }
        let _ = fs::remove_file(path);
        dead.push(rec.lease_id);
    }
    dead
}

/// Record a state change on this process's stderr and in the job's own log.
fn append_job_log(cfg: &KeelConfig, lease_id: &str, line: &str) {
    eprintln!("{line}");
    let Ok(jobs_dir) = ensure_subdir(
        &cfg.state_dir,
        cfg.lock_group.as_deref(),
        "jobs",
        0o755,
        false,
    ) else {
        return;
    };
    if let Ok(mut f) = OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o600)
        .open(jobs_dir.join(format!("{lease_id}.log")))
    {
        // One write per line: the waiter appends to the same log through its stderr.
        let _ = f.write_all(format!("{line}\n").as_bytes());
    }
}

/// Notify from inside a waiter; the outcome goes to its stderr (the job log when detached).
fn maybe_notify(
    cfg: &KeelConfig,
    prep: &PreparedRun,
    event: &NotifyEvent,
    hook: Option<NotifyHook<'_>>,
) {
    let Some(dest) = &prep.notify_target else {
        return;
    };
    let delivery = notify::notify(
        cfg,
        &NoticeContext {
            lease_id: &prep.lease_id,
            targets: &prep.targets,
            owner: &prep.notify_owner,
            gpu_mode: prep.gpu_mode,
            ram_gb: prep.ram_gb,
            notify_target: dest,
        },
        event,
        hook,
    );
    eprintln!(
        "[keel] {}: notice '{}' to {dest}: {}",
        prep.lease_id,
        event.as_str(),
        delivery.describe()
    );
}

/// Notify about a durable job from outside its waiter (`keel daemon`, `keel release`).
fn notify_job(cfg: &KeelConfig, rec: &JobRecord, event: &NotifyEvent) {
    let Some(dest) = &rec.notify_target else {
        return;
    };
    let delivery = notify::notify(
        cfg,
        &NoticeContext {
            lease_id: &rec.lease_id,
            targets: &rec.targets,
            owner: &rec.owner,
            gpu_mode: rec.gpu_mode,
            ram_gb: rec.ram_gb,
            notify_target: dest,
        },
        event,
        None,
    );
    append_job_log(
        cfg,
        &rec.lease_id,
        &format!(
            "[keel] {}: notice '{}' to {dest}: {}",
            rec.lease_id,
            event.as_str(),
            delivery.describe()
        ),
    );
}

/// Claim the durable job record for this lease ID, if `keel enqueue` wrote one.
fn claim_durable_job(cfg: &KeelConfig, prep: &PreparedRun) -> Result<Option<DurableJob>, String> {
    let store = JobStore::at(cfg);
    let Some(found) = store.load(&prep.lease_id) else {
        if store
            .record_path(&prep.lease_id)
            .try_exists()
            .map_err(|e| e.to_string())?
        {
            return Err(format!("unreadable durable job {}", prep.lease_id));
        }
        return Ok(None);
    };
    if !found.is_mine() {
        return Err(format!(
            "lease id {} belongs to a job queued by another account",
            prep.lease_id
        ));
    }
    let pid = std::process::id();
    let birth = proc_birth(pid);
    let now = Utc::now().timestamp();
    let rec = store.update(&prep.lease_id, |rec| {
        if rec.state != JobState::Queued {
            return Err(format!(
                "job {} is already {} and is never run twice",
                rec.lease_id,
                rec.state.as_str()
            ));
        }
        if rec.waiter_pid > 1 && waiter_liveness(rec, now) == Liveness::Alive {
            return Err(format!(
                "job {} already has a live waiter (pid {})",
                rec.lease_id, rec.waiter_pid
            ));
        }
        rec.waiter_pid = pid;
        rec.waiter_birth.clone_from(&birth);
        Ok(())
    })?;
    eprintln!(
        "[keel] {}: waiter attached (attempt {}, pid {pid})",
        rec.lease_id, rec.attempt
    );
    Ok(Some(DurableJob {
        store,
        id: rec.lease_id,
        restore: rec.ticket_seq.zip(rec.ticket_created_at),
        queue_timeout_secs: rec.timeout_secs,
        expires_at: rec.expires_at,
    }))
}

/// Create this run's queue tickets; a restarted durable job re-enters at its original position.
fn enter_queue(
    cfg: &KeelConfig,
    prep: &PreparedRun,
) -> Result<(Vec<TargetLayout>, Vec<HeldTicket>), String> {
    let (lock_root, lock_group) = (cfg.effective_lock_dir(), cfg.lock_group.as_deref());
    let mut layouts = Vec::with_capacity(prep.targets.len());
    for t in &prep.targets {
        match ensure_target_layout(lock_root, lock_group, t) {
            Ok(layout) => layouts.push(layout),
            Err(e) if prep.auto_place => eprintln!("[keel] skipping {t}: {e}"),
            Err(e) => return Err(e),
        }
    }
    if layouts.is_empty() {
        return Err("no candidate has a usable lock directory".into());
    }
    let restore = prep.durable.as_ref().and_then(|job| job.restore);
    let tickets =
        create_gang_tickets_at(&layouts, &prep.ticket_spec(cfg), restore, prep.auto_place)?;
    if let Some(first) = tickets.first() {
        prep.save_position((first.meta.seq, first.meta.created_at));
    }
    Ok((layouts, tickets))
}

/// A job could not start: log it, close its record, tell its owner.
fn fail_before_start(
    cfg: &KeelConfig,
    prep: &PreparedRun,
    detail: &str,
    hook: Option<NotifyHook<'_>>,
) {
    eprintln!("[keel] {}: failed before start ({detail})", prep.lease_id);
    prep.close_job(JobState::Failed, None, detail);
    maybe_notify(
        cfg,
        prep,
        &NotifyEvent::Failed {
            detail: detail.to_string(),
        },
        hook,
    );
}

/// A waiter left the queue without starting its job: say why, record it, tell the owner.
/// An interrupted durable job is the one case that stays queued, for `keel daemon` to restart.
fn close_before_start(
    cfg: &KeelConfig,
    prep: &PreparedRun,
    code: i32,
    hook: Option<NotifyHook<'_>>,
) -> i32 {
    let id = &prep.lease_id;
    if code == EXIT_TIMEOUT {
        let queue_timeout = prep
            .durable
            .as_ref()
            .map_or(prep.timeout_secs, |job| job.queue_timeout_secs);
        let detail = format!("no lease within the {queue_timeout}s queue timeout");
        eprintln!("[keel] {id}: expired in the queue before start ({detail})");
        prep.close_job(JobState::Expired, Some(code), &detail);
        maybe_notify(cfg, prep, &NotifyEvent::Expired { detail }, hook);
        return code;
    }
    let detail = if prep.durable.is_none() {
        format!("interrupted before start (code {code})")
    } else if prep.release_requested() {
        "released before start".to_string()
    } else {
        eprintln!(
            "[keel] {id}: waiter interrupted before start (code {code}); the job stays queued and keel daemon restarts its waiter (cancel it with `keel release {id}`)"
        );
        return code;
    };
    eprintln!("[keel] {id}: cancelled before start ({detail})");
    prep.close_job(JobState::Cancelled, Some(code), &detail);
    maybe_notify(cfg, prep, &NotifyEvent::Cancelled { detail }, hook);
    code
}

pub fn run_lease(cfg: &KeelConfig, opts: &RunOptions) -> Result<i32, String> {
    run_lease_with_notify_hook(cfg, opts, None)
}

pub fn run_lease_with_notify_hook(
    cfg: &KeelConfig,
    opts: &RunOptions,
    notify_hook: Option<NotifyHook<'_>>,
) -> Result<i32, String> {
    run_lease_inner(cfg, opts, notify_hook, None)
}

fn run_lease_inner(
    cfg: &KeelConfig,
    opts: &RunOptions,
    notify_hook: Option<NotifyHook<'_>>,
    key_guard: Option<KeyGuard>,
) -> Result<i32, String> {
    let mut prep = prepare_run(cfg, opts)?;
    if cfg.lock_group.is_some() {
        unsafe { libc::umask(0o002) };
    }
    install_signal_handlers();
    prep.job_key = key_guard;
    if prep.job_key.is_none() {
        let explicit = opts.job_key.as_deref().map(job_key::hash).transpose()?;
        let stored = JobStore::at(cfg).load(&prep.lease_id);
        let durable = stored.is_some();
        let stored_hash = stored.and_then(|job| job.record.job_key_hash);
        if durable && explicit.is_some() && explicit != stored_hash {
            return Err("job key does not match the queued lease".into());
        }
        if let Some(hash) = stored_hash.or(explicit) {
            prep.job_key = Some(KeyGuard::acquire(
                cfg,
                &hash,
                &prep.lease_id,
                durable,
                durable,
            )?);
        }
    }
    prep.durable = claim_durable_job(cfg, &prep)?;
    if let Some(code) = prep.queue_exit() {
        return Ok(close_before_start(cfg, &prep, code, notify_hook));
    }
    // A durable job is tracked by its job record; a plain run leaves a waiter record instead.
    let _waiter_record = if prep.durable.is_none() {
        Some(write_waiter_record(cfg, &prep)?)
    } else {
        None
    };

    let (mut layouts, mut tickets) = if prep.gpu_mode == GpuMode::None {
        (Vec::new(), Vec::new())
    } else {
        match enter_queue(cfg, &prep) {
            Ok(pair) => pair,
            Err(e) => {
                fail_before_start(cfg, &prep, &e, notify_hook);
                return Err(e);
            }
        }
    };

    let acquired = if prep.auto_place {
        if prep.gpu_mode != GpuMode::None && layouts.len() != prep.targets.len() {
            prep.targets = layouts.iter().map(|l| l.target.clone()).collect();
        }
        acquire_auto(cfg, &mut prep, &mut layouts, &mut tickets)
    } else {
        acquire_loop(cfg, &prep, &layouts, &tickets)
    };
    let acquired = match acquired {
        Ok(a) => a,
        // Leave the queue before reporting, so the job never shows as both queued and closed.
        Err(AcquireExit::ExitCode(code)) => {
            drop(tickets);
            return Ok(close_before_start(cfg, &prep, code, notify_hook));
        }
        Err(AcquireExit::Error(e)) => {
            drop(tickets);
            fail_before_start(cfg, &prep, &e, notify_hook);
            return Err(e);
        }
    };

    if let Some(code) = prep.queue_exit() {
        drop(acquired);
        drop(tickets);
        return Ok(close_before_start(cfg, &prep, code, notify_hook));
    }
    let start_ts = Utc::now().timestamp();
    let max_until = lease_deadline(start_ts, acquired.effective_max_secs);
    // Write-ahead: once a durable job is marked running it is never started again, even if this
    // process dies before the command is launched.
    if let Some(job) = &prep.durable {
        let mut interrupted = None;
        if let Err(e) = job.store.update(&job.id, |rec| {
            if rec.state != JobState::Queued || rec.waiter_pid != std::process::id() {
                return Err("lost queued job claim".into());
            }
            interrupted = prep.queue_exit();
            if interrupted.is_some() {
                return Err("queue closed before start".into());
            }
            rec.state = JobState::Running;
            rec.started_at = Some(start_ts);
            // An auto-placed job now names the node it runs on.
            rec.targets.clone_from(&prep.targets);
            Ok(())
        }) {
            drop(acquired);
            drop(tickets);
            if let Some(code) = interrupted {
                return Ok(close_before_start(cfg, &prep, code, notify_hook));
            }
            return Err(format!("could not mark job running ({e})"));
        }
    }
    let mut child = match spawn_leased_child(cfg, &prep, &layouts, &tickets, &acquired, max_until) {
        Ok(c) => c,
        Err(e) => {
            fail_before_start(cfg, &prep, &e, notify_hook);
            return Err(e);
        }
    };
    if let Some(key) = &mut prep.job_key {
        if let Err(e) = key.record_child(child.id()) {
            eprintln!(
                "[keel] {}: failed recording job-key child identity ({e})",
                prep.lease_id
            );
        }
    }
    if let Some(job) = &prep.durable {
        let child_pid = child.id();
        let _ = job.store.update(&job.id, |rec| {
            rec.child_pid = Some(child_pid);
            Ok(())
        });
    }

    let mut monitor = || {
        let code = monitor_child(cfg, &prep, &layouts, &tickets, &acquired, &mut child);
        cleanup_remote_scope(cfg, &prep, max_until);
        code
    };
    // Notifier retries may outlast a short TTL or a closing pause window.
    let exit_code = if prep.notify_target.is_some() {
        std::thread::scope(|scope| {
            let running = scope.spawn(monitor);
            maybe_notify(cfg, &prep, &NotifyEvent::Started, notify_hook);
            running.join().unwrap()
        })
    } else {
        monitor()
    };
    if prep.gpu_mode == GpuMode::Exclusive {
        for (layout, ticket) in layouts.iter().zip(tickets.iter()) {
            clear_holder_json(&layout.state_dir, &ticket.meta.ticket);
        }
    }
    drop(acquired);
    drop(tickets);
    if prep.release_requested() {
        let detail = format!("released while running (exit {exit_code})");
        eprintln!("[keel] {}: cancelled ({detail})", prep.lease_id);
        prep.close_job(JobState::Cancelled, Some(exit_code), &detail);
        maybe_notify(cfg, &prep, &NotifyEvent::Cancelled { detail }, notify_hook);
    } else {
        if prep.durable.is_some() {
            eprintln!("[keel] {}: finished (exit {exit_code})", prep.lease_id);
        }
        prep.close_job(
            JobState::Completed,
            Some(exit_code),
            &format!("exit code {exit_code}"),
        );
        maybe_notify(
            cfg,
            &prep,
            &NotifyEvent::Completed { exit_code },
            notify_hook,
        );
    }
    Ok(exit_code)
}

fn write_yield_signal(state_dir: &Path, ticket_name: &str) -> Result<(), String> {
    let body = serde_json::json!({ "ticket": ticket_name, "requested_at": Utc::now().timestamp() });
    atomic_write(
        &state_dir.join("yield.json"),
        body.to_string().as_bytes(),
        0o664,
    )
}

fn take_yield_signal(state_dir: &Path, ticket_name: &str) -> bool {
    let p = state_dir.join("yield.json");
    let matched = fs::read_to_string(&p)
        .ok()
        .and_then(|r| serde_json::from_str::<serde_json::Value>(&r).ok())
        .and_then(|v| v.get("ticket")?.as_str().map(|s| s == ticket_name))
        .unwrap_or(false);
    if matched {
        let _ = fs::remove_file(&p);
    }
    matched
}

fn shell_escape(arg: &str) -> String {
    if arg
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '/' | '.' | '_' | '-' | ':' | '='))
    {
        arg.to_string()
    } else {
        format!("'{}'", arg.replace('\'', "'\\''"))
    }
}

pub(crate) fn pgroup_alive(pgid: i32) -> bool {
    (unsafe { libc::killpg(pgid, 0) == 0 })
        || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

fn terminate_child_pgroup(child: &mut Child, grace: Duration) -> Option<i32> {
    let pgid = child.id() as i32;
    unsafe { libc::killpg(pgid, libc::SIGTERM) };
    let started = Instant::now();
    let mut exit_code = None;
    while started.elapsed() < grace {
        if let Ok(Some(st)) = child.try_wait() {
            exit_code = st.code();
        }
        if !pgroup_alive(pgid) {
            return exit_code;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    unsafe { libc::killpg(pgid, libc::SIGKILL) };
    let _ = child.wait();
    exit_code
}

// ---------------------------------------------------------------------------
// Unified Non-Blocking `enqueue` (Detached `run` Waiter in the Single Queue)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct EnqueueOptions {
    pub targets: Vec<String>,
    /// Run on whichever one of `targets` can take the lease first (`--node auto`).
    pub auto_place: bool,
    pub ram_gb: f64,
    pub cpu: CpuRequest,
    pub gpu_mode: GpuMode,
    pub priority: Priority,
    pub max_secs: u64,
    pub timeout_secs: u64,
    pub owner: String,
    pub job_key: Option<String>,
    pub notify: Option<String>,
    pub remote: bool,
    pub interruptible: bool,
    pub no_preflight: bool,
    pub config_path: Option<PathBuf>,
    pub keel_bin: Option<PathBuf>,
    pub cmd: Vec<String>,
}

/// Queue a job non-blockingly using the single unified ticket queue (zero claim tokens or silent expiry).
pub fn enqueue_lease(cfg: &KeelConfig, opts: &EnqueueOptions) -> Result<String, String> {
    Ok(enqueue_lease_internal(cfg, opts, None)?.0)
}

pub type EnqueueWaiterHandle = std::thread::JoinHandle<Result<i32, String>>;

/// Library helper returning the background waiter's handle with an optional notification hook.
pub fn enqueue_lease_with_hook<F>(
    cfg: &KeelConfig,
    opts: &EnqueueOptions,
    hook: F,
) -> Result<(String, EnqueueWaiterHandle), String>
where
    F: Fn(&str, &str, &str) -> Result<(), String> + Send + Sync + 'static,
{
    let (id, handle) = enqueue_lease_internal(cfg, opts, Some(Box::new(hook)))?;
    Ok((
        id,
        handle.ok_or_else(|| "detached process mode has no thread handle".to_string())?,
    ))
}

type BoxedNotifyHook = Box<dyn Fn(&str, &str, &str) -> Result<(), String> + Send + Sync + 'static>;

fn enqueue_lease_internal(
    cfg: &KeelConfig,
    opts: &EnqueueOptions,
    hook: Option<BoxedNotifyHook>,
) -> Result<(String, Option<EnqueueWaiterHandle>), String> {
    let run_opts = RunOptions {
        targets: opts.targets.clone(),
        auto_place: opts.auto_place,
        ram_gb: opts.ram_gb,
        cpu: opts.cpu,
        gpu_mode: opts.gpu_mode,
        priority: opts.priority,
        max_secs: opts.max_secs,
        timeout_secs: opts.timeout_secs,
        yield_grace_secs: 30,
        owner: opts.owner.clone(),
        job_key: None,
        lease_id: Some(generate_lease_id()),
        notify: opts.notify.clone(),
        remote: opts.remote,
        interruptible: opts.interruptible,
        no_preflight: opts.no_preflight,
        cmd: opts.cmd.clone(),
    };
    let prep = prepare_run(cfg, &run_opts)?;
    let lease_id = prep.lease_id.clone();
    let key_hash = opts.job_key.as_deref().map(job_key::hash).transpose()?;
    let mut key = key_hash
        .as_deref()
        .map(|hash| KeyGuard::acquire(cfg, hash, &lease_id, opts.keel_bin.is_some(), false))
        .transpose()?;

    if let Some(bin) = &opts.keel_bin {
        // Durable before anything runs: the record exists before the waiter does.
        let now = Utc::now().timestamp();
        let queue_secs = i64::try_from(prep.timeout_secs).unwrap_or(i64::MAX);
        let rec = JobRecord {
            version: RECORD_VERSION,
            lease_id: lease_id.clone(),
            state: JobState::Queued,
            targets: prep.targets.clone(),
            auto_place: prep.auto_place,
            job_key_hash: key_hash,
            owner: prep.notify_owner.clone(),
            notify_target: prep.notify_target.clone(),
            gpu_mode: prep.gpu_mode,
            ram_gb: prep.ram_gb,
            cpu: prep.cpu,
            priority: prep.priority,
            max_secs: prep.max_secs,
            timeout_secs: prep.timeout_secs,
            remote: prep.remote,
            interruptible: prep.interruptible,
            no_preflight: prep.no_preflight,
            cmd: prep.cmd.clone(),
            cwd: std::env::current_dir().ok(),
            env: cfg
                .job_env_keep
                .iter()
                .filter_map(|key| std::env::var(key).ok().map(|val| (key.clone(), val)))
                .collect(),
            config_path: crate::config::explicit_config_path(opts.config_path.as_deref())?
                .map(|p| fs::canonicalize(&p).unwrap_or(p)),
            keel_bin: bin.clone(),
            uid: unsafe { libc::getuid() },
            submitted_at: now,
            expires_at: (prep.timeout_secs > 0).then(|| now.saturating_add(queue_secs)),
            attempt: 1,
            waiter_pid: 0,
            waiter_birth: String::new(),
            spawned_at: now,
            ticket_seq: None,
            ticket_created_at: None,
            child_pid: None,
            started_at: None,
            finished_at: None,
            exit_code: None,
            detail: None,
            updated_at: now,
        };
        let store = JobStore::open(cfg)?;
        store.create(&rec)?;
        drop(key.take());
        if let Err(e) = spawn_detached_waiter(cfg, &rec, prep.timeout_secs, false) {
            let _ = store.finalize(&lease_id, JobState::Failed, None, &e);
            return Err(e);
        }
        wait_briefly_for_ticket(cfg.effective_lock_dir(), &prep.targets, &lease_id);
        return Ok((lease_id, None));
    }

    let (cfg_owned, targets_check, lock_root_check, id_wait) = (
        cfg.clone(),
        prep.targets.clone(),
        cfg.effective_lock_dir().to_path_buf(),
        lease_id.clone(),
    );
    let handle = std::thread::spawn(move || {
        run_lease_inner(
            &cfg_owned,
            &run_opts,
            hook.as_deref().map(|h| h as NotifyHook<'_>),
            key,
        )
    });
    if prep.gpu_mode != GpuMode::None {
        wait_briefly_for_ticket(&lock_root_check, &targets_check, &id_wait);
    }
    Ok((lease_id, Some(handle)))
}

/// Start a detached `keel run` waiter for a durable job record. `restarted` waiters get the
/// job's saved working directory and allowlisted environment back, since `keel daemon` runs
/// with neither.
fn spawn_detached_waiter(
    cfg: &KeelConfig,
    rec: &JobRecord,
    timeout_secs: u64,
    restarted: bool,
) -> Result<(), String> {
    let jobs_dir = ensure_subdir(
        &cfg.state_dir,
        cfg.lock_group.as_deref(),
        "jobs",
        0o755,
        false,
    )?;
    let log_path = jobs_dir.join(format!("{}.log", rec.lease_id));
    let log_file = OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o600)
        .open(&log_path)
        .map_err(|e| format!("open job log {}: {e}", log_path.display()))?;
    let log_err = log_file
        .try_clone()
        .map_err(|e| format!("clone job log fd: {e}"))?;

    let mut cmd = Command::new(&rec.keel_bin);
    if let Some(cfg_path) = &rec.config_path {
        cmd.arg("--config").arg(cfg_path);
    }
    cmd.args([
        "run",
        "--node",
        &rec.targets.join(","),
        "--ram",
        &format!("{}", rec.ram_gb),
        "--gpu",
        rec.gpu_mode.as_str(),
        "--prio",
        rec.priority.as_lower(),
        "--max",
        &format!("{}s", rec.max_secs),
        "--timeout",
        &format!("{timeout_secs}s"),
        "--owner",
        &rec.owner,
        "--lease-id",
        &rec.lease_id,
    ]);
    if !rec.cpu.is_none() {
        cmd.args(["--cpu", &rec.cpu.to_string()]);
    }
    // The waiter outlives a CPU lease it was queued from, so it is not part of that lease.
    cmd.env_remove(cpu::LEASE_ENV);
    if let Some(nt) = &rec.notify_target {
        cmd.args(["--notify", nt]);
    }
    if rec.auto_place {
        cmd.arg("--auto-place");
    }
    if rec.remote {
        cmd.arg("--remote");
    }
    if rec.interruptible {
        cmd.arg("--interruptible");
    }
    if rec.no_preflight {
        cmd.arg("--no-preflight");
    }
    if restarted {
        cmd.envs(&rec.env);
        if let Some(cwd) = rec.cwd.as_deref().filter(|dir| dir.is_dir()) {
            cmd.current_dir(cwd);
        }
    }
    cmd.arg("--")
        .args(&rec.cmd)
        .stdin(Stdio::null())
        .stdout(Stdio::from(log_file))
        .stderr(Stdio::from(log_err));
    unsafe {
        cmd.pre_exec(|| {
            libc::setsid();
            // Double fork: the waiter is re-parented to init, so neither `keel enqueue` nor a
            // long-lived `keel daemon` is left holding a zombie when the waiter exits.
            match libc::fork() {
                -1 => Err(std::io::Error::last_os_error()),
                0 => Ok(()),
                _ => libc::_exit(0),
            }
        });
    }
    let mut launcher = cmd
        .spawn()
        .map_err(|e| format!("failed spawning detached keel run waiter: {e}"))?;
    let _ = launcher.wait();
    Ok(())
}

/// Restart, expire, or close this account's durable jobs whose waiter is gone, so a queued job
/// is never lost without a logged reason and a notice. Returns `(requeued, closed)` lease IDs.
fn recover_durable_jobs(cfg: &KeelConfig, now: i64) -> (Vec<String>, Vec<String>) {
    let store = JobStore::at(cfg);
    let (mut requeued, mut closed) = (Vec::new(), Vec::new());
    for job in store.list() {
        if !job.is_mine() {
            continue;
        }
        let rec = job.record;
        let id = rec.lease_id.clone();
        let liveness = if rec.state.is_terminal() {
            Liveness::Dead
        } else {
            waiter_liveness(&rec, now)
        };
        match plan_recovery(&rec, liveness, store.cancel_requested(&id), now) {
            RecoveryAction::Leave => {}
            RecoveryAction::Prune => store.remove(&id),
            RecoveryAction::Finalize { state, detail } => {
                let Ok(done) = store.finalize_stale(&rec, state, &detail) else {
                    continue;
                };
                append_job_log(
                    cfg,
                    &id,
                    &format!("[keel daemon] {id}: job {} ({detail})", state.as_str()),
                );
                let event = match state {
                    JobState::Cancelled => NotifyEvent::Cancelled { detail },
                    JobState::Expired => NotifyEvent::Expired { detail },
                    _ => NotifyEvent::Failed { detail },
                };
                notify_job(cfg, &done, &event);
                closed.push(id);
            }
            RecoveryAction::Respawn { timeout_secs } => {
                let Ok(next) = store.requeue_stale(&rec, now) else {
                    continue;
                };
                append_job_log(
                    cfg,
                    &id,
                    &format!(
                        "[keel daemon] {id}: waiter pid {} is gone before the job started; restarting it (attempt {} of {MAX_JOB_ATTEMPTS}, queue position kept)",
                        rec.waiter_pid, next.attempt
                    ),
                );
                match spawn_detached_waiter(cfg, &next, timeout_secs, true) {
                    Ok(()) => {
                        notify_job(
                            cfg,
                            &next,
                            &NotifyEvent::Requeued {
                                attempt: next.attempt,
                            },
                        );
                        requeued.push(id);
                    }
                    Err(e) => {
                        let detail = format!("could not restart waiter: {e}");
                        if let Ok(done) = store.finalize(&id, JobState::Failed, None, &detail) {
                            append_job_log(
                                cfg,
                                &id,
                                &format!("[keel daemon] {id}: job failed ({detail})"),
                            );
                            notify_job(cfg, &done, &NotifyEvent::Failed { detail });
                            closed.push(id);
                        }
                    }
                }
            }
        }
    }
    (requeued, closed)
}

fn wait_briefly_for_ticket(lock_root: &Path, targets: &[String], lease_id: &str) {
    let Some(first) = targets.first() else { return };
    let tdir = lock_root.join(first).join("tickets");
    for _ in 0..15 {
        if list_raw_live_tickets(&tdir).is_ok_and(|live| {
            live.iter()
                .any(|(m, _)| m.lease_id.as_deref() == Some(lease_id))
        }) {
            return;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

// ---------------------------------------------------------------------------
// Queue Inspection, Verified Release, Explanation & Remote-Scope Reaper Daemon
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueueViewEntry {
    pub id: String,
    pub state: LeaseState,
    pub priority: String,
    pub targets: Vec<String>,
    pub gpu_mode: GpuMode,
    pub ram_gb: f64,
    #[serde(default, skip_serializing_if = "CpuRequest::is_none")]
    pub cpu: CpuRequest,
    pub owner: String,
    pub source: String,
    /// When the lease entered the queue (epoch seconds), if known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub queued_at: Option<i64>,
    /// The lease runs on any one of `targets` (`--node auto`); once active, `targets` is that node.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub auto_place: bool,
}

impl QueueViewEntry {
    /// `auto:a,b` while an auto-placed lease waits for any of its candidates, else the targets.
    pub fn targets_label(&self) -> String {
        let joined = self.targets.join(",");
        if self.auto_place && self.state != LeaseState::Active {
            format!("auto:{joined}")
        } else {
            joined
        }
    }
}

pub fn list_queue(cfg: &KeelConfig) -> Result<Vec<QueueViewEntry>, String> {
    let lock_root = cfg.effective_lock_dir();
    let mut out = Vec::new();
    for target in &discover_lock_targets(lock_root, &cfg.known_lock_targets()) {
        let tdir = lock_root.join(target);
        if !tdir.join("tickets").exists() {
            continue;
        }
        let holder_ticket = fs::read_to_string(tdir.join("state/holder.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            .and_then(|v| v.get("ticket")?.as_str().map(str::to_string));
        let live_leases: Vec<_> = read_reservation_entries(lock_root, target)
            .unwrap_or_default()
            .into_iter()
            .filter(reservation_alive)
            .collect();
        if let Ok(live) = list_live_tickets_ordered(&tdir.join("tickets")) {
            for t in live {
                let id = t.lease_id.clone().unwrap_or_else(|| t.ticket.clone());
                if let Some(ex) = out.iter_mut().find(|e: &&mut QueueViewEntry| e.id == id) {
                    if !ex.targets.iter().any(|x| x == target) {
                        ex.targets.push(target.clone());
                    }
                    continue;
                }
                let is_active = holder_ticket.as_deref() == Some(t.ticket.as_str())
                    || live_leases.iter().any(|e| e.lease_id == id);
                out.push(QueueViewEntry {
                    id,
                    state: if is_active {
                        LeaseState::Active
                    } else {
                        LeaseState::Queued
                    },
                    priority: t
                        .priority
                        .map(|p| p.as_str().into())
                        .unwrap_or_else(|| "FIFO".into()),
                    targets: vec![target.clone()],
                    gpu_mode: t.gpu_mode,
                    ram_gb: t.ram_gb,
                    cpu: t.cpu,
                    owner: t.owner,
                    source: "flock".into(),
                    queued_at: (t.created_at > 0.0).then_some(t.created_at as i64),
                    auto_place: t.auto_place,
                });
            }
        }
        for lease in live_leases
            .into_iter()
            .filter(|e| e.gpu_mode == GpuMode::None)
        {
            if let Some(row) = out.iter_mut().find(|row| row.id == lease.lease_id) {
                if !row.targets.contains(target) {
                    row.targets.push(target.clone());
                }
            } else {
                out.push(QueueViewEntry {
                    id: lease.lease_id,
                    state: LeaseState::Active,
                    priority: Priority::P1.as_str().into(),
                    targets: vec![target.clone()],
                    gpu_mode: lease.gpu_mode,
                    ram_gb: lease.ram_gb,
                    cpu: CpuRequest::default(),
                    owner: lease.owner,
                    source: "reservation".into(),
                    queued_at: None,
                    auto_place: false,
                });
            }
        }
    }
    for t in cpu::all_tickets(cfg) {
        let id = t.lease_id.unwrap_or(t.ticket);
        if let Some(row) = out.iter_mut().find(|row| row.id == id) {
            row.cpu = t.cpu;
            if row.source == "cpu" && !row.targets.contains(&t.target) {
                row.targets.push(t.target);
            }
            continue;
        }
        out.push(QueueViewEntry {
            id,
            state: if t.cpu_since.is_some() {
                LeaseState::Active
            } else {
                LeaseState::Queued
            },
            priority: t.priority.unwrap_or(Priority::P1).as_str().into(),
            targets: vec![t.target],
            gpu_mode: t.gpu_mode,
            ram_gb: t.ram_gb,
            cpu: t.cpu,
            owner: t.owner,
            source: "cpu".into(),
            queued_at: Some(t.created_at as i64),
            auto_place: t.auto_place,
        });
    }
    // Durable jobs with no live ticket: a lost waiter awaiting restart, or a GPU-less job.
    let now = Utc::now().timestamp();
    for job in JobStore::at(cfg).list() {
        let rec = job.record;
        if rec.state.is_terminal() || out.iter().any(|e| e.id == rec.lease_id) {
            if let Some(row) = out
                .iter_mut()
                .find(|e| e.id == rec.lease_id && e.source == "reservation")
            {
                row.priority = rec.priority.as_str().into();
                row.queued_at = Some(rec.submitted_at);
            }
            continue;
        }
        let state = if waiter_looks_gone(&rec, now) {
            LeaseState::Orphaned
        } else if rec.state == JobState::Running {
            LeaseState::Active
        } else {
            LeaseState::Queued
        };
        out.push(QueueViewEntry {
            id: rec.lease_id,
            state,
            priority: rec.priority.as_str().into(),
            targets: rec.targets,
            gpu_mode: rec.gpu_mode,
            ram_gb: rec.ram_gb,
            cpu: rec.cpu,
            owner: rec.owner,
            source: "durable".into(),
            queued_at: Some(rec.submitted_at),
            auto_place: rec.auto_place,
        });
    }
    for (_, rec) in read_waiter_records(cfg) {
        if let Some(row) = out.iter_mut().find(|e| e.id == rec.lease_id) {
            if row.source == "reservation" {
                row.priority = rec.priority.unwrap_or(Priority::P1).as_str().into();
                row.queued_at = rec.created_at;
            }
            continue;
        }
        if rec.gpu_mode == GpuMode::None
            && (rec.ram_gb > 0.0 || !rec.cpu.is_none())
            && !waiter_is_dead(rec.pid, &rec.birth)
        {
            out.push(QueueViewEntry {
                id: rec.lease_id,
                state: LeaseState::Queued,
                priority: rec.priority.unwrap_or(Priority::P1).as_str().into(),
                targets: rec.targets,
                gpu_mode: rec.gpu_mode,
                ram_gb: rec.ram_gb,
                cpu: rec.cpu,
                owner: rec.owner,
                source: "waiter".into(),
                queued_at: rec.created_at,
                auto_place: rec.auto_place,
            });
        }
    }
    Ok(out)
}

/// Hardened `keel release`: verifies remote scope stop or local kernel UID/birth/comm before `SIGTERM`.
pub fn release_lease(cfg: &KeelConfig, lease_id: &str) -> Result<String, String> {
    let lock_root = cfg.effective_lock_dir();
    // A durable job is released through its record, so the request holds even when its waiter is
    // down, and the waiter (or `keel daemon`) always logs the outcome and notifies the owner.
    let store = JobStore::at(cfg);
    if let Some(job) = store
        .load(lease_id)
        .filter(|job| !job.record.state.is_terminal())
    {
        if !job.is_mine() {
            return Err(format!(
                "refusing to release lease {lease_id}: queued by another account"
            ));
        }
        store.request_cancel(lease_id)?;
        let rec = &job.record;
        if waiter_liveness(rec, Utc::now().timestamp()) != Liveness::Dead {
            return Ok(format!(
                "Release requested for {} lease {lease_id}; its waiter stops it within seconds and notifies the owner",
                rec.state.as_str()
            ));
        }
        let detail = "released while its waiter was down";
        let done = store.finalize_stale(rec, JobState::Cancelled, detail)?;
        append_job_log(
            cfg,
            lease_id,
            &format!("[keel] {lease_id}: job cancelled ({detail})"),
        );
        notify_job(
            cfg,
            &done,
            &NotifyEvent::Cancelled {
                detail: detail.into(),
            },
        );
        return Ok(format!(
            "Cancelled lease {lease_id} (its waiter was already gone)"
        ));
    }
    if is_valid_lease_id(lease_id) {
        let scope_path = lock_root
            .join("remote-scopes")
            .join(format!("{lease_id}.json"));
        if scope_path.exists() {
            let rec: RemoteScopeRecord = serde_json::from_str(
                &fs::read_to_string(&scope_path).map_err(|e| format!("read scope: {e}"))?,
            )
            .map_err(|e| format!("parse scope: {e}"))?;
            if !rec.matches_id(lease_id) {
                return Err(format!(
                    "refusing to release mismatched remote scope record '{lease_id}'"
                ));
            }
            if !stop_and_verify_remote_scope(cfg, &rec.host, &rec.unit)? {
                return Err(format!(
                    "remote scope {} on {} still active; NOT released",
                    rec.unit, rec.host
                ));
            }
            let _ = fs::remove_file(&scope_path);
            return Ok(format!(
                "Released remote lease {lease_id} (verified {} stopped on {})",
                rec.unit, rec.host
            ));
        }
    }

    let targets = discover_lock_targets(lock_root, &cfg.known_lock_targets());
    let queues = ["tickets", "state/cpu/tickets"];
    for (target, queue) in targets.iter().flat_map(|t| queues.map(|q| (t, q))) {
        let tdir = lock_root.join(target).join(queue);
        if !tdir.exists() {
            continue;
        }
        if let Ok(live) = list_raw_live_tickets(&tdir) {
            if let Some((t, file_uid)) = live
                .into_iter()
                .find(|(m, _)| m.lease_id.as_deref() == Some(lease_id) || m.ticket == lease_id)
            {
                signal_verified(lease_id, file_uid, t.pid, &t.birth)?;
                return Ok(format!(
                    "Signalled verified keel lease {lease_id} (pid {}) on {target}",
                    t.pid
                ));
            }
        }
    }
    // A run without a GPU holds no ticket while another gate blocks it, only its waiter record.
    if let Some((rec, file_uid)) = open_waiter_record(cfg, lease_id) {
        signal_verified(lease_id, file_uid, rec.pid, &rec.birth)?;
        return Ok(format!(
            "Signalled verified keel lease {lease_id} (pid {})",
            rec.pid
        ));
    }
    Err(format!("lease '{lease_id}' not found"))
}

/// A waiter record and the owner of the very file it was read from.
fn open_waiter_record(cfg: &KeelConfig, lease_id: &str) -> Option<(WaiterRecord, u32)> {
    if !is_valid_lease_id(lease_id) {
        return None;
    }
    let dir = cfg.effective_lock_dir().join("waiters");
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(dir.join(format!("{lease_id}.json")))
        .ok()?;
    let uid = file.metadata().ok()?.uid();
    let rec: WaiterRecord = serde_json::from_reader(file).ok()?;
    (rec.lease_id == lease_id).then_some((rec, uid))
}

/// SIGTERM the supervisor named in a file this account owns, once the process proves to be it.
fn signal_verified(lease_id: &str, file_uid: u32, pid: u32, birth: &str) -> Result<(), String> {
    let my_uid = unsafe { libc::getuid() };
    let refuse = |why: String| Err(format!("refusing to signal lease {lease_id}: {why}"));
    if file_uid != my_uid {
        return refuse(format!("ticket file owned by uid {file_uid} != {my_uid}"));
    }
    if birth.is_empty() {
        return refuse("missing process birth timestamp".into());
    }
    let Some((proc_uid, comm, cur_birth)) = crate::telemetry::proc_identity_for(pid, birth) else {
        return refuse(format!("pid {pid} not verifiable"));
    };
    if proc_uid != my_uid || cur_birth != birth {
        return refuse("PID/UID/birth mismatch".into());
    }
    let comm_low = comm.to_ascii_lowercase();
    let is_keel_bin =
        comm_low == "keel" || comm_low.starts_with("keel-") || comm_low.starts_with("keel.");
    if !is_keel_bin {
        return refuse(format!("target pid {pid} is '{comm}', not keel"));
    }
    if pid != std::process::id() {
        unsafe { libc::kill(pid as i32, libc::SIGTERM) };
    }
    Ok(())
}

pub fn explain_lease(cfg: &KeelConfig, lease_id: &str) -> Result<String, String> {
    let lock_root = cfg.effective_lock_dir();
    if let Some(e) = list_queue(cfg)?.into_iter().find(|x| x.id == lease_id) {
        let mut lines = vec![format!(
            "Lease {} [{}] — owner={} targets=[{}] gpu={} ram={:.1} GB{} prio={} source={}",
            e.id,
            e.state,
            e.owner,
            e.targets_label(),
            e.gpu_mode,
            e.ram_gb,
            cpu_label(e.cpu),
            e.priority,
            e.source
        )];
        if e.state == LeaseState::Queued {
            for t in &e.targets {
                if e.gpu_mode == GpuMode::Exclusive
                    && probe_file_flocked(&lock_root.join(t).join("active.lock")) == Some(true)
                {
                    lines.push(format!("  - Blocked: {t} GPU lock is held"));
                }
            }
            for reason in cpu::explain(cfg, &e.id) {
                lines.push(format!("  - CPU: {reason}"));
            }
            if e.auto_place {
                // Any one candidate is enough: report each on its own.
                for t in &e.targets {
                    match preflight_check(cfg, std::slice::from_ref(t), e.ram_gb, e.gpu_mode, None)
                    {
                        Err(r) => lines.push(format!("  - {t}: {r}")),
                        Ok(()) => lines.push(format!("  - {t}: clear")),
                    }
                }
            } else {
                match preflight_check(cfg, &e.targets, e.ram_gb, e.gpu_mode, None) {
                    Err(r) => lines.push(format!("  - Preflight: {r}")),
                    Ok(()) => lines.push("  - Preflight: clear".into()),
                }
            }
        }
        if e.state == LeaseState::Orphaned {
            lines.push(
                "  - Waiter is gone: keel daemon restarts it and the job keeps its place in line"
                    .into(),
            );
        }
        return Ok(lines.join("\n"));
    }
    if let Some(job) = JobStore::at(cfg).load(lease_id) {
        return Ok(describe_job(&job.record));
    }
    Err(format!("lease '{lease_id}' not found"))
}

/// ` cpu=8` in a lease description; nothing for a lease that reserves no cores.
fn cpu_label(cpu: CpuRequest) -> String {
    if cpu.is_none() {
        String::new()
    } else {
        format!(" cpu={cpu}")
    }
}

/// Describe a durable job from its record (works after the job has left the queue).
fn describe_job(rec: &JobRecord) -> String {
    let ts = |epoch: i64| {
        Utc.timestamp_opt(epoch, 0)
            .single()
            .map(|t| t.format("%Y-%m-%d %H:%M:%S UTC").to_string())
            .unwrap_or_else(|| epoch.to_string())
    };
    let mut lines = vec![
        format!(
            "Lease {} [{}] — owner={} targets=[{}] gpu={} ram={:.1} GB{} prio={} source=durable",
            rec.lease_id,
            rec.state.as_str(),
            rec.owner,
            rec.targets.join(","),
            rec.gpu_mode,
            rec.ram_gb,
            cpu_label(rec.cpu),
            rec.priority
        ),
        format!(
            "  - Submitted: {} (waiter attempt {})",
            ts(rec.submitted_at),
            rec.attempt
        ),
    ];
    if let Some(t) = rec.started_at {
        lines.push(format!("  - Started: {}", ts(t)));
    }
    if let Some(t) = rec.finished_at {
        let exit = rec
            .exit_code
            .map(|c| format!(" (exit {c})"))
            .unwrap_or_default();
        lines.push(format!("  - Finished: {}{exit}", ts(t)));
    }
    if let Some(detail) = &rec.detail {
        lines.push(format!("  - Reason: {detail}"));
    }
    if let Some(dest) = &rec.notify_target {
        lines.push(format!(
            "  - Notices go to {dest} (delivery log: notify.log in the state directory)"
        ));
    }
    lines.join("\n")
}

#[derive(Debug, Default)]
pub struct DaemonTickReport {
    pub reaped_scopes: Vec<String>,
    pub fenced_targets: Vec<String>,
    pub dead_waiters: Vec<String>,
    /// Durable queued jobs whose lost waiter was restarted.
    pub requeued_jobs: Vec<String>,
    /// Durable jobs closed as failed, expired, or cancelled because their waiter was gone.
    pub closed_jobs: Vec<String>,
    /// Lease IDs whose delayed notice was delivered from the outbox.
    pub redelivered_notices: Vec<String>,
    /// Lease IDs whose notice was given up on after 24 hours.
    pub abandoned_notices: Vec<String>,
}

/// Single pass of `keel daemon`: serialized via `.daemon.lock`, delegates fence evaluation to `scheduler::decide`,
/// and deletes ONLY strictly validated directory-entry basenames inside `remote-scopes/`.
pub fn daemon_tick(cfg: &KeelConfig, now_ts: i64) -> Result<DaemonTickReport, String> {
    let lock_root = cfg.effective_lock_dir();
    fs::create_dir_all(lock_root).map_err(|e| format!("mkdir lock_root: {e}"))?;
    struct DaemonLockGuard(File);
    impl Drop for DaemonLockGuard {
        fn drop(&mut self) {
            unsafe {
                libc::flock(self.0.as_raw_fd(), libc::LOCK_UN);
            }
        }
    }
    let daemon_lock = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .open(lock_root.join(".daemon.lock"))
        .map_err(|e| format!("open .daemon.lock: {e}"))?;
    if !flock_retry(daemon_lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB)
        .map_err(|e| format!("flock .daemon.lock: {e}"))?
    {
        return Ok(DaemonTickReport::default());
    }
    let _guard = DaemonLockGuard(daemon_lock);
    let dead_waiters = report_dead_waiters(cfg);
    let (requeued_jobs, closed_jobs) = recover_durable_jobs(cfg, now_ts);
    let outbox = notify::flush_outbox(cfg, now_ts, None);

    let now_u64 = now_ts.max(0) as u64;
    let scopes_dir = lock_root.join("remote-scopes");
    let mut remote_fences = collect_remote_fences(cfg, &cfg.known_lock_targets(), now_u64);
    let mut verified_entry_names: HashMap<String, OsString> = HashMap::new();

    // Scan actual directory entries so deletion ONLY ever targets a validated basename in `remote-scopes/`,
    // and also reap scopes whose targets were removed from config.
    if let Ok(entries) = fs::read_dir(&scopes_dir) {
        for entry in entries.flatten() {
            let fname = entry.file_name();
            let fname_str = fname.to_string_lossy();
            let Some(stem) = validated_scope_entry_stem(&fname_str) else {
                continue;
            };
            let Ok(raw) = fs::read_to_string(entry.path()) else {
                continue;
            };
            let Ok(rec) = serde_json::from_str::<RemoteScopeRecord>(&raw) else {
                continue;
            };
            if !rec.matches_id(stem) {
                continue;
            }
            verified_entry_names.insert(rec.lease_id.clone(), fname);
            if rec.needs_fence_or_reap() || rec.expired(now_ts) {
                let already_present = remote_fences.iter().any(|f| match &f.reason {
                    FenceReason::DeadOwner { lease_id, .. }
                    | FenceReason::Orphaned { lease_id, .. }
                    | FenceReason::Expired { lease_id, .. } => lease_id == &rec.lease_id,
                    FenceReason::UnreadableOrCorrupt { .. } => false,
                });
                if !already_present {
                    let target = rec
                        .targets
                        .first()
                        .cloned()
                        .unwrap_or_else(|| rec.host.clone());
                    let reason = if rec.orphaned {
                        FenceReason::Orphaned {
                            lease_id: rec.lease_id,
                            host: rec.host,
                            unit: rec.unit,
                        }
                    } else if rec.expired(now_ts) {
                        FenceReason::Expired {
                            lease_id: rec.lease_id,
                            host: rec.host,
                            unit: rec.unit,
                        }
                    } else {
                        FenceReason::DeadOwner {
                            lease_id: rec.lease_id,
                            host: rec.host,
                            unit: rec.unit,
                        }
                    };
                    remote_fences.push(RemoteFence { target, reason });
                }
            }
        }
    }

    let snapshot = ClusterSnapshot {
        remote_fences,
        ..ClusterSnapshot::default()
    };
    let mut report = DaemonTickReport {
        dead_waiters,
        requeued_jobs,
        closed_jobs,
        redelivered_notices: outbox.delivered,
        abandoned_notices: outbox.abandoned,
        ..DaemonTickReport::default()
    };
    for action in decide(&snapshot, now_u64) {
        match action {
            Action::ReapRemoteScope {
                lease_id,
                host,
                unit,
                ..
            } => {
                let Some(entry_name) = verified_entry_names.get(&lease_id) else {
                    continue;
                };
                if matches!(stop_and_verify_remote_scope(cfg, &host, &unit), Ok(true)) {
                    let _ = fs::remove_file(scopes_dir.join(entry_name));
                    report.reaped_scopes.push(lease_id);
                }
            }
            Action::FailClosedRemote { target, .. } => report.fenced_targets.push(target),
            _ => {}
        }
    }
    Ok(report)
}

pub async fn run_daemon(cfg: &KeelConfig, interval_secs: u64, once: bool) -> Result<(), String> {
    if cfg.lock_group.is_some() {
        unsafe { libc::umask(0o002) };
    }
    let interval = interval_secs.max(2);
    let mut sigterm = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        .map_err(|e| format!("sigterm handler: {e}"))?;
    loop {
        match daemon_tick(cfg, Utc::now().timestamp()) {
            Ok(r) => {
                if !(r.reaped_scopes.is_empty()
                    && r.fenced_targets.is_empty()
                    && r.dead_waiters.is_empty()
                    && r.requeued_jobs.is_empty()
                    && r.closed_jobs.is_empty()
                    && r.redelivered_notices.is_empty()
                    && r.abandoned_notices.is_empty())
                {
                    eprintln!(
                        "[keel daemon] reaped={} fenced={} dead_waiters={} requeued_jobs={} closed_jobs={} redelivered_notices={} abandoned_notices={}",
                        r.reaped_scopes.len(),
                        r.fenced_targets.len(),
                        r.dead_waiters.len(),
                        r.requeued_jobs.len(),
                        r.closed_jobs.len(),
                        r.redelivered_notices.len(),
                        r.abandoned_notices.len()
                    );
                }
                if once {
                    return Ok(());
                }
            }
            Err(e) => {
                eprintln!("[keel daemon] tick error: {e}");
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

pub fn format_queue_table(records: &[QueueViewEntry]) -> String {
    if records.is_empty() {
        return "Keel queue is empty (no active or waiting leases).\n".into();
    }
    let show_cpu = records.iter().any(|r| !r.cpu.is_none());
    let cpu = |v: String| {
        if show_cpu {
            format!("{v:<5} ")
        } else {
            String::new()
        }
    };
    let mut out = format!(
        "{:<22} {:<8} {:<6} {:<18} {:<10} {:<7} {}{}\n{}\n",
        "LEASE ID",
        "STATE",
        "PRIO",
        "TARGETS",
        "GPU",
        "RAM GB",
        cpu("CPU".into()),
        "OWNER",
        "-".repeat(if show_cpu { 93 } else { 87 })
    );
    for r in records {
        out.push_str(&format!(
            "{:<22} {:<8} {:<6} {:<18} {:<10} {:<7.1} {}{}\n",
            r.id,
            r.state,
            r.priority,
            r.targets_label(),
            r.gpu_mode,
            r.ram_gb,
            cpu(r.cpu.to_string()),
            r.owner
        ));
    }
    out
}

/// Recently finished durable jobs, newest first (records are kept for seven days).
pub fn list_job_history(cfg: &KeelConfig, limit: usize) -> Vec<JobSummary> {
    let mut done: Vec<JobSummary> = JobStore::at(cfg)
        .list()
        .into_iter()
        .filter(|job| job.record.state.is_terminal())
        .map(|job| job.record.summary())
        .collect();
    done.sort_by_key(|job| std::cmp::Reverse(job.finished_at.unwrap_or(job.submitted_at)));
    done.truncate(limit);
    done
}

pub fn format_job_history(records: &[JobSummary]) -> String {
    if records.is_empty() {
        return "No finished queued jobs in the last 7 days.\n".into();
    }
    let mut out = format!(
        "{:<22} {:<10} {:<17} {:<5} {:<14} {}\n{}\n",
        "LEASE ID",
        "RESULT",
        "FINISHED (UTC)",
        "EXIT",
        "OWNER",
        "REASON",
        "-".repeat(87)
    );
    for r in records {
        let finished = r
            .finished_at
            .and_then(|t| Utc.timestamp_opt(t, 0).single())
            .map(|t| t.format("%m-%d %H:%M:%S").to_string())
            .unwrap_or_else(|| "—".into());
        let exit = r
            .exit_code
            .map(|c| c.to_string())
            .unwrap_or_else(|| "—".into());
        out.push_str(&format!(
            "{:<22} {:<10} {:<17} {:<5} {:<14} {}\n",
            r.id,
            r.state.as_str(),
            finished,
            exit,
            r.owner,
            r.detail.as_deref().unwrap_or("")
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remote_verification_does_not_trust_output_after_transport_failure() {
        let verify = |code, state| verified_scope_state("host", "job.scope", code, state);
        assert!(verify(255, "inactive\n").is_err());
        assert!(verify(1, "").is_err());
        assert!(!verify(0, "active\n").unwrap());
        assert!(verify(3, "inactive\n").unwrap());
    }

    #[test]
    fn remote_command_is_unchanged_unless_the_job_runs_nice() {
        let cmd = ["python3".to_string(), "my job.py".to_string()];
        let line = |nice| remote_scope_cmd("keel-x.scope", " --setenv=A=1", nice, &cmd);
        assert_eq!(
            line(false),
            "systemd-run --user --scope --unit keel-x --setenv=A=1 --collect -- python3 'my job.py'"
        );
        assert!(line(true).ends_with(" --collect -- nice -n 10 python3 'my job.py'"));
    }

    #[test]
    fn remote_deadline_preserves_unlimited_and_cannot_wrap() {
        let start = 1_000_000;
        assert_eq!(lease_deadline(start, 0), i64::MAX);
        assert_eq!(lease_deadline(start, u64::MAX), i64::MAX);
        assert_eq!(lease_deadline(start, i64::MAX as u64), i64::MAX);
        assert_eq!(lease_deadline(start, 60), start + 60);
    }

    #[test]
    fn gang_window_failures_are_independent_and_deadlines_never_extend() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("window");
        let now = Utc::now().timestamp();
        fs::write(
            &path,
            format!(r#"{{"state":"open","until":{}}}"#, now + 600),
        )
        .unwrap();
        // Rejected before SSH. The other watcher succeeds on every pass.
        let watchers = [
            (Some("unlisted".into()), "window".into()),
            (None, path.display().to_string()),
        ];
        let mut cap = Some(now + 120);
        let mut failures = [0; 2];
        let cfg = KeelConfig::default();
        for n in 1..=MAX_REMOTE_PAUSE_PROBE_FAILURES {
            let stop = check_running_pause_windows(
                &cfg,
                &watchers,
                &mut cap,
                &mut failures,
                Duration::from_secs(90),
            );
            assert_eq!(stop.is_some(), n == MAX_REMOTE_PAUSE_PROBE_FAILURES);
            assert_eq!(cap, Some(now + 120));
        }
        assert!(check_running_pause_windows(
            &cfg,
            &watchers,
            &mut cap,
            &mut failures,
            Duration::ZERO
        )
        .unwrap()
        .contains("deadline"));
    }

    #[test]
    fn waiter_lock_is_shared_with_the_lock_group_and_usable_read_only() {
        let tmp = tempfile::tempdir().unwrap();
        // Existing directory: a new file starts out in some group other than the lock group.
        let dir = tmp.path().join("waiters");
        fs::create_dir(&dir).unwrap();
        let dir_gid = fs::metadata(&dir).unwrap().gid();
        let mut gids = [0; 64];
        let n = unsafe { libc::getgroups(64, gids.as_mut_ptr()) }.max(0) as usize;
        let group = gids[..n].iter().filter(|g| **g != dir_gid).find_map(|&g| {
            let entry = unsafe { libc::getgrgid(g) };
            (!entry.is_null()).then(|| {
                let name = unsafe { std::ffi::CStr::from_ptr((*entry).gr_name) };
                (name.to_string_lossy().into_owned(), g)
            })
        });
        let cfg = KeelConfig {
            lock_dir: tmp.path().to_owned(),
            lock_group: group.as_ref().map(|(name, _)| name.clone()),
            ..Default::default()
        };
        let write = |id: &str| {
            let opts = RunOptions {
                targets: vec!["local".into()],
                auto_place: false,
                ram_gb: 0.0,
                cpu: Default::default(),
                gpu_mode: GpuMode::None,
                priority: Priority::P1,
                max_secs: 1,
                timeout_secs: 1,
                yield_grace_secs: 1,
                owner: "test".into(),
                job_key: None,
                lease_id: Some(id.into()),
                notify: None,
                remote: false,
                interruptible: false,
                no_preflight: true,
                cmd: vec!["true".into()],
            };
            write_waiter_record(&cfg, &prepare_run(&cfg, &opts).unwrap())
        };
        let _first = write("keel-0000000000000001").unwrap();
        let lock = dir.join(".register.lock");
        if let Some((_, gid)) = group {
            let meta = fs::metadata(&lock).unwrap();
            assert_eq!((meta.gid(), meta.mode() & 0o777), (gid, 0o664));
        }
        // An account without write access must still take the lock and be protected by it.
        fs::set_permissions(&lock, fs::Permissions::from_mode(0o444)).unwrap();
        let _second = write("keel-0000000000000002").unwrap();
        assert!(write("keel-0000000000000001").is_err());
    }

    #[test]
    fn aged_p2_head_cannot_be_signalled_before_it_runs() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = KeelConfig {
            lock_dir: tmp.path().to_owned(),
            ..Default::default()
        };
        let layouts = [ensure_target_layout(tmp.path(), None, "local").unwrap()];
        let first = TicketSpec {
            owner: "aged",
            priority: Priority::P2,
            ram_gb: 0.0,
            cpu: Default::default(),
            gpu_mode: GpuMode::Exclusive,
            interruptible: true,
            lease_id: "keel-0000000000000001",
            cmd: &[],
            lock_group: None,
            private_patterns: &[],
        };
        let _aged = create_gang_tickets_at(&layouts, &first, Some((1, 1.0)), false).unwrap();
        let later = TicketSpec {
            priority: Priority::P1,
            lease_id: "keel-0000000000000002",
            ..first
        };
        let tickets = create_gang_tickets(&layouts, &later).unwrap();
        let prep = prepare_run(
            &cfg,
            &RunOptions {
                targets: vec!["local".into()],
                auto_place: false,
                ram_gb: 0.0,
                cpu: Default::default(),
                gpu_mode: later.gpu_mode,
                priority: later.priority,
                max_secs: 1,
                timeout_secs: 1,
                yield_grace_secs: 1,
                owner: "later".into(),
                job_key: None,
                lease_id: Some(later.lease_id.into()),
                notify: None,
                remote: false,
                interruptible: false,
                no_preflight: true,
                cmd: vec!["true".into()],
            },
        )
        .unwrap();
        assert!(matches!(
            cheap_contention_check(&cfg, &prep, &layouts, &tickets),
            Some(AcquireOutcome::Wait { .. })
        ));
        assert!(!layouts[0].state_dir.join("yield.json").exists());
    }

    #[test]
    fn auto_remote_run_binds_the_ssh_host_and_pause_window_of_the_selected_node() {
        let mut cfg: KeelConfig = toml::from_str(
            r#"
[[nodes]]
name = "node-a"
ssh_host = "host-a"
[[nodes]]
name = "node-b"
ssh_host = "host-b"
pause_window_file = "~/b-window.json"
pause_window_ssh_host = "host-a"
"#,
        )
        .unwrap();
        cfg.normalize().unwrap();
        let mut prep = prepare_run(
            &cfg,
            &RunOptions {
                targets: vec!["node-a".into(), "node-b".into()],
                auto_place: true,
                ram_gb: 0.0,
                cpu: Default::default(),
                gpu_mode: GpuMode::Exclusive,
                priority: Priority::P1,
                max_secs: 60,
                timeout_secs: 0,
                yield_grace_secs: 1,
                owner: "tester".into(),
                job_key: None,
                lease_id: None,
                notify: None,
                remote: true,
                interruptible: false,
                no_preflight: false,
                cmd: vec!["true".into()],
            },
        )
        .unwrap();
        // Unplaced: no host is chosen up front, so the first candidate never wins by default.
        assert_eq!(prep.remote_host, None);
        assert!(prep.pause_watchers.is_empty());

        prep.bind_targets(&cfg, vec!["node-b".into()]).unwrap();
        assert_eq!(prep.remote_host.as_deref(), Some("host-b"));
        assert_eq!(
            prep.pause_watchers,
            vec![(Some("host-a".to_string()), "~/b-window.json".to_string())]
        );
        assert_eq!(
            prep.remote_unit,
            Some(format!("keel-{}.scope", prep.lease_id))
        );

        prep.bind_targets(&cfg, vec!["node-a".into()]).unwrap();
        assert_eq!(prep.remote_host.as_deref(), Some("host-a"));
        assert!(prep.pause_watchers.is_empty());
    }
}
