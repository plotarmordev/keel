//! Durable records for `keel enqueue` jobs.
//!
//! A queued job used to exist only as a detached waiter process: when that process died, the
//! job was gone. Each enqueued job now has a record on disk written before its waiter starts.
//! The record outlives the waiter, so `keel daemon` can restart a lost waiter (the job keeps
//! its place in line) or close the job with a logged reason, and `keel queue` / `keel why`
//! can always account for it.
//!
//! A job is started at most once: the record is marked `running` before the command is
//! launched, and a `running` job whose waiter died is reported as failed, never re-run.

use crate::config::{KeelConfig, Priority};
use crate::cpu::CpuRequest;
use crate::queue::{ensure_subdir, is_valid_lease_id};
use crate::scheduler::GpuMode;
use crate::telemetry::{atomic_write, proc_identity_for, resolve_lock_gid, safe_group_perms};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::Read;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

pub const JOBS_DIR: &str = "jobs";
pub const RECORD_VERSION: u32 = 1;
/// A waiter that dies this many times before its job starts closes the job as failed.
pub const MAX_JOB_ATTEMPTS: u32 = 5;
/// How long a freshly spawned waiter gets to claim its record before it counts as lost.
pub const SPAWN_GRACE_SECS: i64 = 30;
/// Finished records stay visible to `keel why` and `keel queue --history` this long.
pub const TERMINAL_RETENTION_SECS: i64 = 7 * 86_400;

const MAX_RECORD_BYTES: u64 = 1_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum JobState {
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
    Expired,
}

impl JobState {
    pub fn as_str(self) -> &'static str {
        match self {
            JobState::Queued => "queued",
            JobState::Running => "running",
            JobState::Completed => "completed",
            JobState::Failed => "failed",
            JobState::Cancelled => "cancelled",
            JobState::Expired => "expired",
        }
    }

    pub fn is_terminal(self) -> bool {
        !matches!(self, JobState::Queued | JobState::Running)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobRecord {
    pub version: u32,
    pub lease_id: String,
    pub state: JobState,
    pub targets: Vec<String>,
    /// The job runs on whichever one of `targets` frees first; `targets` is narrowed to that
    /// node once it starts.
    #[serde(default)]
    pub auto_place: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub job_key_hash: Option<String>,
    pub owner: String,
    #[serde(default)]
    pub notify_target: Option<String>,
    pub gpu_mode: GpuMode,
    pub ram_gb: f64,
    #[serde(default, skip_serializing_if = "CpuRequest::is_none")]
    pub cpu: CpuRequest,
    pub priority: Priority,
    pub max_secs: u64,
    pub timeout_secs: u64,
    #[serde(default)]
    pub remote: bool,
    #[serde(default)]
    pub interruptible: bool,
    #[serde(default)]
    pub no_preflight: bool,
    pub cmd: Vec<String>,
    #[serde(default)]
    pub cwd: Option<PathBuf>,
    /// Allowlisted environment (`job_env_keep`) restored when the daemon restarts the waiter.
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default)]
    pub config_path: Option<PathBuf>,
    pub keel_bin: PathBuf,
    pub uid: u32,
    pub submitted_at: i64,
    /// Queue deadline (`submitted_at + --timeout`); `None` waits forever.
    #[serde(default)]
    pub expires_at: Option<i64>,
    /// 1-based count of waiters spawned for this job.
    pub attempt: u32,
    /// 0 until the spawned waiter claims the record.
    #[serde(default)]
    pub waiter_pid: u32,
    #[serde(default)]
    pub waiter_birth: String,
    pub spawned_at: i64,
    /// Queue position of the first ticket, reused by a restarted waiter.
    #[serde(default)]
    pub ticket_seq: Option<u64>,
    #[serde(default)]
    pub ticket_created_at: Option<f64>,
    #[serde(default)]
    pub child_pid: Option<u32>,
    #[serde(default)]
    pub started_at: Option<i64>,
    #[serde(default)]
    pub finished_at: Option<i64>,
    #[serde(default)]
    pub exit_code: Option<i32>,
    #[serde(default)]
    pub detail: Option<String>,
    pub updated_at: i64,
}

/// Queue-safe view of a job record (no command line, environment, or paths).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobSummary {
    pub id: String,
    pub state: JobState,
    pub owner: String,
    pub targets: Vec<String>,
    pub gpu_mode: GpuMode,
    pub ram_gb: f64,
    pub priority: Priority,
    pub attempt: u32,
    pub submitted_at: i64,
    pub started_at: Option<i64>,
    pub finished_at: Option<i64>,
    pub exit_code: Option<i32>,
    pub detail: Option<String>,
}

impl JobRecord {
    pub fn summary(&self) -> JobSummary {
        JobSummary {
            id: self.lease_id.clone(),
            state: self.state,
            owner: self.owner.clone(),
            targets: self.targets.clone(),
            gpu_mode: self.gpu_mode,
            ram_gb: self.ram_gb,
            priority: self.priority,
            attempt: self.attempt,
            submitted_at: self.submitted_at,
            started_at: self.started_at,
            finished_at: self.finished_at,
            exit_code: self.exit_code,
            detail: self.detail.clone(),
        }
    }

    /// Seconds of queue time left for a restarted waiter (`0` = wait forever).
    pub fn remaining_timeout_secs(&self, now: i64) -> u64 {
        self.expires_at
            .map_or(0, |deadline| deadline.saturating_sub(now).max(1) as u64)
    }
}

/// A record as found on disk, with the owner of the file that holds it.
#[derive(Debug, Clone)]
pub struct StoredJob {
    pub record: JobRecord,
    pub file_uid: u32,
}

impl StoredJob {
    /// Only the submitting account may run, restart, or close a job.
    pub fn is_mine(&self) -> bool {
        let me = unsafe { libc::getuid() };
        self.file_uid == me && self.record.uid == me
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Liveness {
    Alive,
    /// Spawned moments ago; the waiter has not claimed the record yet.
    Spawning,
    Dead,
}

/// Kernel-verified waiter liveness (PID plus process birth time, so a reused PID counts as dead).
/// A failed probe is not evidence of death.
pub fn waiter_liveness(rec: &JobRecord, now: i64) -> Liveness {
    if rec.waiter_pid <= 1 {
        return if now.saturating_sub(rec.spawned_at) < SPAWN_GRACE_SECS {
            Liveness::Spawning
        } else {
            Liveness::Dead
        };
    }
    if waiter_is_dead(rec.waiter_pid, &rec.waiter_birth) {
        Liveness::Dead
    } else {
        Liveness::Alive
    }
}

/// EPERM only proves the PID exists. A different account may have inherited it after reboot.
pub(crate) fn waiter_is_dead(pid: u32, expected: &str) -> bool {
    if pid <= 1 || pid > i32::MAX as u32 {
        return true;
    }
    if unsafe { libc::kill(pid as i32, 0) } != 0
        && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH)
    {
        return true;
    }
    proc_identity_for(pid, expected).is_some_and(|(_, comm, birth)| {
        comm.contains("<defunct>") || (!expected.is_empty() && birth != expected)
    })
}

/// Subprocess-free liveness hint for read-only views (`keel queue`, `keel web`).
pub fn waiter_looks_gone(rec: &JobRecord, now: i64) -> bool {
    if rec.waiter_pid <= 1 {
        return now.saturating_sub(rec.spawned_at) >= SPAWN_GRACE_SECS;
    }
    let signalled = unsafe { libc::kill(rec.waiter_pid as i32, 0) };
    signalled != 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH)
}

/// What `keel daemon` should do with one of its own job records.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecoveryAction {
    Leave,
    Prune,
    /// Start a new waiter; `timeout_secs` is the queue time left (`0` = wait forever).
    Respawn {
        timeout_secs: u64,
    },
    Finalize {
        state: JobState,
        detail: String,
    },
}

/// Pure recovery policy: never re-runs a started job, never drops a job without a reason.
pub fn plan_recovery(
    rec: &JobRecord,
    liveness: Liveness,
    cancel_requested: bool,
    now: i64,
) -> RecoveryAction {
    if rec.state.is_terminal() {
        let finished = rec.finished_at.unwrap_or(rec.updated_at);
        return if now.saturating_sub(finished) > TERMINAL_RETENTION_SECS {
            RecoveryAction::Prune
        } else {
            RecoveryAction::Leave
        };
    }
    if liveness != Liveness::Dead {
        return RecoveryAction::Leave;
    }
    let finalize = |state, detail: &str| RecoveryAction::Finalize {
        state,
        detail: detail.to_string(),
    };
    if cancel_requested {
        return finalize(JobState::Cancelled, "released while its waiter was down");
    }
    if rec.state == JobState::Running {
        return finalize(
            JobState::Failed,
            "waiter died while the job was running; job left unsupervised and not re-run",
        );
    }
    if rec.expires_at.is_some_and(|deadline| now >= deadline) {
        return finalize(
            JobState::Expired,
            "queue wait exceeded its timeout while the waiter was down",
        );
    }
    if rec.attempt >= MAX_JOB_ATTEMPTS {
        return RecoveryAction::Finalize {
            state: JobState::Failed,
            detail: format!(
                "waiter died {} times before the job could start",
                rec.attempt
            ),
        };
    }
    RecoveryAction::Respawn {
        timeout_secs: rec.remaining_timeout_secs(now),
    }
}

/// Block on a lock file shared by every account in the lock group. An account that cannot write
/// it (or is refused `O_CREAT` in a sticky directory) still locks it through a read-only open.
pub(crate) fn lock_shared_file(path: &Path, gid: Option<u32>) -> Result<File, String> {
    let existed = path.exists();
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .custom_flags(libc::O_NOFOLLOW)
        .mode(0o664)
        .open(path)
        .or_else(|_| {
            OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_NOFOLLOW)
                .open(path)
        })
        .map_err(|e| format!("open {}: {e}", path.display()))?;
    if !existed {
        safe_group_perms(path, 0o664, gid);
    }
    loop {
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) } == 0 {
            return Ok(file);
        }
        let err = std::io::Error::last_os_error();
        if err.kind() != std::io::ErrorKind::Interrupted {
            return Err(format!("flock {}: {err}", path.display()));
        }
    }
}

/// On-disk store under `<lock_dir>/jobs/`: one `<lease_id>.json` per job, written atomically.
/// Records hold full command lines, so each is readable only by the account that queued it.
pub struct JobStore {
    dir: PathBuf,
    gid: Option<u32>,
}

impl JobStore {
    /// Read-only handle; never creates anything.
    pub fn at(cfg: &KeelConfig) -> Self {
        Self {
            dir: cfg.effective_lock_dir().join(JOBS_DIR),
            gid: resolve_lock_gid(cfg.lock_group.as_deref()),
        }
    }

    /// Handle for writers; creates the shared directory on first use.
    pub fn open(cfg: &KeelConfig) -> Result<Self, String> {
        let lock_group = cfg.lock_group.as_deref();
        let dir = ensure_subdir(cfg.effective_lock_dir(), lock_group, JOBS_DIR, 0o1775, true)?;
        Ok(Self {
            dir,
            gid: resolve_lock_gid(lock_group),
        })
    }

    pub(crate) fn record_path(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{id}.json"))
    }

    fn cancel_path(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{id}.cancel"))
    }

    /// Serialize read-modify-write cycles across processes; released when the file closes.
    fn lock(&self) -> Result<File, String> {
        lock_shared_file(&self.dir.join(".store.lock"), self.gid)
    }

    fn read(path: &Path) -> Option<StoredJob> {
        let mut file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW)
            .open(path)
            .ok()?;
        let meta = file.metadata().ok()?;
        if !meta.is_file() || meta.len() > MAX_RECORD_BYTES {
            return None;
        }
        let mut raw = String::new();
        file.read_to_string(&mut raw).ok()?;
        let record: JobRecord = serde_json::from_str(&raw).ok()?;
        Some(StoredJob {
            record,
            file_uid: meta.uid(),
        })
    }

    fn write(&self, rec: &JobRecord) -> Result<(), String> {
        let path = self.record_path(&rec.lease_id);
        let body = serde_json::to_string(rec).map_err(|e| format!("job record json: {e}"))?;
        atomic_write(&path, body.as_bytes(), 0o600)
    }

    pub fn load(&self, id: &str) -> Option<StoredJob> {
        if !is_valid_lease_id(id) {
            return None;
        }
        Self::read(&self.record_path(id)).filter(|job| job.record.lease_id == id)
    }

    /// Every well-formed record, oldest submission first.
    pub fn list(&self) -> Vec<StoredJob> {
        let Ok(entries) = fs::read_dir(&self.dir) else {
            return Vec::new();
        };
        let mut jobs: Vec<StoredJob> = entries
            .flatten()
            .filter_map(|entry| {
                let name = entry.file_name();
                let id = name.to_str()?.strip_suffix(".json")?;
                self.load(id)
            })
            .collect();
        jobs.sort_by(|a, b| {
            (a.record.submitted_at, &a.record.lease_id)
                .cmp(&(b.record.submitted_at, &b.record.lease_id))
        });
        jobs
    }

    pub fn create(&self, rec: &JobRecord) -> Result<(), String> {
        if !is_valid_lease_id(&rec.lease_id) {
            return Err(format!("invalid lease id '{}'", rec.lease_id));
        }
        let _guard = self.lock()?;
        if fs::symlink_metadata(self.record_path(&rec.lease_id)).is_ok() {
            return Err(format!("job record {} already exists", rec.lease_id));
        }
        self.write(rec)
    }

    /// Apply `change` to this account's record under the store lock. An `Err` from `change`
    /// leaves the record untouched.
    pub fn update<F>(&self, id: &str, change: F) -> Result<JobRecord, String>
    where
        F: FnOnce(&mut JobRecord) -> Result<(), String>,
    {
        let _guard = self.lock()?;
        let job = self
            .load(id)
            .ok_or_else(|| format!("job record {id} not found"))?;
        if !job.is_mine() {
            return Err(format!("job record {id} belongs to another account"));
        }
        let mut rec = job.record;
        change(&mut rec)?;
        rec.updated_at = Utc::now().timestamp();
        self.write(&rec)?;
        Ok(rec)
    }

    /// Close a job. A record that is already closed keeps its first outcome.
    pub fn finalize(
        &self,
        id: &str,
        state: JobState,
        exit_code: Option<i32>,
        detail: &str,
    ) -> Result<JobRecord, String> {
        let rec = self.update(id, |rec| {
            if rec.state.is_terminal() {
                return Err(format!("job {id} already {}", rec.state.as_str()));
            }
            rec.state = state;
            rec.exit_code = exit_code;
            rec.detail = Some(detail.to_string());
            rec.finished_at = Some(Utc::now().timestamp());
            Ok(())
        })?;
        let _ = fs::remove_file(self.cancel_path(id));
        Ok(rec)
    }

    /// True while the record is still the one `seen` was read from (same waiter, same state).
    fn same_generation(current: &JobRecord, seen: &JobRecord) -> Result<(), String> {
        if current.state == seen.state
            && current.attempt == seen.attempt
            && current.waiter_pid == seen.waiter_pid
        {
            Ok(())
        } else {
            Err(format!(
                "job {} changed while being recovered",
                seen.lease_id
            ))
        }
    }

    /// Close a job whose waiter was found dead, unless its record changed since `seen` was read
    /// (the waiter may have closed the job itself just before exiting).
    pub fn finalize_stale(
        &self,
        seen: &JobRecord,
        state: JobState,
        detail: &str,
    ) -> Result<JobRecord, String> {
        let rec = self.update(&seen.lease_id, |rec| {
            Self::same_generation(rec, seen)?;
            rec.state = state;
            rec.detail = Some(detail.to_string());
            rec.finished_at = Some(Utc::now().timestamp());
            Ok(())
        })?;
        let _ = fs::remove_file(self.cancel_path(&seen.lease_id));
        Ok(rec)
    }

    /// Hand a still-queued job to a new waiter: bump the attempt and clear the dead waiter's claim.
    pub fn requeue_stale(&self, seen: &JobRecord, now: i64) -> Result<JobRecord, String> {
        self.update(&seen.lease_id, |rec| {
            Self::same_generation(rec, seen)?;
            if rec.state != JobState::Queued {
                return Err(format!("job {} is no longer queued", rec.lease_id));
            }
            rec.attempt = rec.attempt.saturating_add(1);
            rec.waiter_pid = 0;
            rec.waiter_birth.clear();
            rec.spawned_at = now;
            Ok(())
        })
    }

    /// Ask for a job to be cancelled; honoured by its waiter or by `keel daemon`.
    pub fn request_cancel(&self, id: &str) -> Result<(), String> {
        if !is_valid_lease_id(id) {
            return Err(format!("invalid lease id '{id}'"));
        }
        // Serialize with the waiter's final queued -> running check.
        let _guard = self.lock()?;
        atomic_write(&self.cancel_path(id), b"cancel\n", 0o600)
    }

    /// True only for a cancel request written by this account.
    pub fn cancel_requested(&self, id: &str) -> bool {
        is_valid_lease_id(id)
            && fs::symlink_metadata(self.cancel_path(id))
                .is_ok_and(|m| m.file_type().is_file() && m.uid() == unsafe { libc::getuid() })
    }

    pub fn remove(&self, id: &str) {
        if is_valid_lease_id(id) {
            let _ = fs::remove_file(self.record_path(id));
            let _ = fs::remove_file(self.cancel_path(id));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(state: JobState) -> JobRecord {
        JobRecord {
            version: RECORD_VERSION,
            lease_id: "keel-00000000000000aa".into(),
            state,
            targets: vec!["gpu-1".into()],
            auto_place: false,
            job_key_hash: None,
            owner: "worker".into(),
            notify_target: None,
            gpu_mode: GpuMode::Exclusive,
            ram_gb: 0.0,
            cpu: Default::default(),
            priority: Priority::P2,
            max_secs: 60,
            timeout_secs: 0,
            remote: false,
            interruptible: false,
            no_preflight: true,
            cmd: vec!["/usr/bin/true".into()],
            cwd: None,
            env: BTreeMap::new(),
            config_path: None,
            keel_bin: PathBuf::from("/nonexistent/keel"),
            uid: unsafe { libc::getuid() },
            submitted_at: 1_000,
            expires_at: None,
            attempt: 1,
            waiter_pid: 0,
            waiter_birth: String::new(),
            spawned_at: 1_000,
            ticket_seq: None,
            ticket_created_at: None,
            child_pid: None,
            started_at: None,
            finished_at: None,
            exit_code: None,
            detail: None,
            updated_at: 1_000,
        }
    }

    #[test]
    fn a_record_mentions_cores_only_when_the_job_reserves_some() {
        let mut rec = record(JobState::Queued);
        let plain = serde_json::to_value(&rec).unwrap();
        assert!(plain.get("cpu").is_none());
        assert!(serde_json::from_value::<JobRecord>(plain)
            .unwrap()
            .cpu
            .is_none());
        rec.cpu = CpuRequest::Auto;
        let json = serde_json::to_string(&rec).unwrap();
        assert_eq!(
            serde_json::from_str::<JobRecord>(&json).unwrap().cpu,
            rec.cpu
        );
    }

    #[test]
    fn live_or_spawning_waiters_are_never_touched() {
        let rec = record(JobState::Queued);
        for liveness in [Liveness::Alive, Liveness::Spawning] {
            assert_eq!(
                plan_recovery(&rec, liveness, true, 9_999),
                RecoveryAction::Leave
            );
        }
    }

    #[test]
    fn dead_queued_waiter_is_respawned_with_remaining_queue_time() {
        let mut rec = record(JobState::Queued);
        assert_eq!(
            plan_recovery(&rec, Liveness::Dead, false, 2_000),
            RecoveryAction::Respawn { timeout_secs: 0 }
        );
        rec.expires_at = Some(2_600);
        assert_eq!(
            plan_recovery(&rec, Liveness::Dead, false, 2_000),
            RecoveryAction::Respawn { timeout_secs: 600 }
        );
    }

    #[test]
    fn dead_waiter_past_deadline_expires_instead_of_running_late() {
        let mut rec = record(JobState::Queued);
        rec.expires_at = Some(2_000);
        assert!(matches!(
            plan_recovery(&rec, Liveness::Dead, false, 2_000),
            RecoveryAction::Finalize {
                state: JobState::Expired,
                ..
            }
        ));
    }

    #[test]
    fn started_job_is_reported_failed_and_never_rerun() {
        let rec = record(JobState::Running);
        assert!(matches!(
            plan_recovery(&rec, Liveness::Dead, false, 2_000),
            RecoveryAction::Finalize {
                state: JobState::Failed,
                ..
            }
        ));
    }

    #[test]
    fn cancel_wins_over_respawn_and_crash_loops_stop() {
        let mut rec = record(JobState::Queued);
        assert!(matches!(
            plan_recovery(&rec, Liveness::Dead, true, 2_000),
            RecoveryAction::Finalize {
                state: JobState::Cancelled,
                ..
            }
        ));
        rec.attempt = MAX_JOB_ATTEMPTS;
        assert!(matches!(
            plan_recovery(&rec, Liveness::Dead, false, 2_000),
            RecoveryAction::Finalize {
                state: JobState::Failed,
                ..
            }
        ));
    }

    #[test]
    fn finished_records_are_kept_for_the_retention_window_then_pruned() {
        let mut rec = record(JobState::Completed);
        rec.finished_at = Some(5_000);
        assert_eq!(
            plan_recovery(&rec, Liveness::Dead, false, 5_000 + TERMINAL_RETENTION_SECS),
            RecoveryAction::Leave
        );
        assert_eq!(
            plan_recovery(&rec, Liveness::Dead, false, 5_001 + TERMINAL_RETENTION_SECS),
            RecoveryAction::Prune
        );
    }

    #[test]
    fn unclaimed_record_counts_as_lost_only_after_the_spawn_grace() {
        let rec = record(JobState::Queued);
        assert_eq!(
            waiter_liveness(&rec, 1_000 + SPAWN_GRACE_SECS - 1),
            Liveness::Spawning
        );
        assert_eq!(
            waiter_liveness(&rec, 1_000 + SPAWN_GRACE_SECS),
            Liveness::Dead
        );
        assert!(!waiter_looks_gone(&rec, 1_000));
        assert!(waiter_looks_gone(&rec, 1_000 + SPAWN_GRACE_SECS));
    }

    #[test]
    fn summary_never_carries_command_environment_or_paths() {
        let mut rec = record(JobState::Queued);
        rec.cmd = vec!["python3".into(), "--token=SUPERSECRET".into()];
        rec.cwd = Some(PathBuf::from("/secret/path"));
        rec.env.insert("PATH".into(), "/secret/bin".into());
        let json = serde_json::to_string(&rec.summary()).unwrap();
        assert!(!json.contains("SUPERSECRET") && !json.contains("/secret"));
    }
}
