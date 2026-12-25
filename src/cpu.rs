//! Host CPU budget: whole-core reservations, a fair queue for cores, and a live-load check.
//!
//! Every `--cpu` lease holds one flocked ticket per physical host under
//! `<lock_dir>/<host>/state/cpu/`. The flock is the proof of life: the job inherits it, so a
//! reservation outlives a killed supervisor and ends with the job itself. Older keel binaries and
//! `gpu-lock` never look there.

use crate::config::{KeelConfig, NodeConfig, Priority};
use crate::memory::host_nodes;
use crate::queue::{
    create_gang_tickets_at, ensure_subdir, ensure_target_layout, list_raw_live_tickets,
    lock_registers, pgroup_alive, HeldTicket, TargetLayout, TicketMeta, TicketSpec,
};
use crate::scheduler::{effective_priority, GpuMode, AGING_PROMOTE_SECS};
use crate::telemetry::{is_lease_pid_alive, load_fresh_state, KeelState};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::os::unix::io::{AsRawFd, RawFd};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::{Duration, Instant};

/// A lease that started this recently may not show up in measured CPU use yet.
const RAMP_SECS: i64 = 10;
/// How long unmanaged load alone can hold back the next lease while Keel runs nothing there.
const LOAD_GRACE_SECS: i64 = 60;
/// How long a waiter keeps its place while another gate, such as a memory cooldown, holds it.
const PLACE_GRACE: Duration = Duration::from_secs(90);
const MIN_SAMPLE: Duration = Duration::from_millis(200);
const MAX_SAMPLE: Duration = Duration::from_secs(5);
/// A collector's idle reading expires quickly; a host's core count does not.
const MAX_IDLE_AGE_SECS: i64 = 30;
const MAX_CORES_AGE_SECS: i64 = 86_400;

/// Cores a job holds. Any tool can size its own workers from this.
pub const ALLOCATED_ENV: &str = "KEEL_ALLOCATED_CPUS";
/// The CPU lease a job runs in.
pub(crate) const LEASE_ENV: &str = "KEEL_CPU_LEASE";
/// Worker-pool sizes that common tools read, with the smallest safe value. A one-thread Lean pool
/// can deadlock (leanprover/lean4#16822). Test runners are left out: their variables override
/// suites that are serial on purpose.
const THREAD_HINTS: [(&str, u32); 3] = [
    ("LEAN_NUM_THREADS", 2),
    ("RAYON_NUM_THREADS", 1),
    ("CARGO_BUILD_JOBS", 1),
];
/// Nice level of batch jobs that hold cores.
pub(crate) const BATCH_NICE: libc::c_int = 10;

/// `--cpu`: whole logical cores per machine. `Cores(0)`, the default, reserves nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub enum CpuRequest {
    Cores(u32),
    /// A quarter of the cores that leases may reserve, so four such jobs fit side by side.
    Auto,
    /// Every core that leases may reserve.
    All,
}

impl Default for CpuRequest {
    fn default() -> Self {
        Self::Cores(0)
    }
}

impl CpuRequest {
    pub fn is_none(&self) -> bool {
        *self == Self::Cores(0)
    }

    /// Cores to reserve where leases may hold `schedulable`; `None` when they can never fit.
    pub fn resolve(self, schedulable: u32) -> Option<u32> {
        match self {
            Self::Cores(n) => (n <= schedulable).then_some(n),
            Self::Auto => Some((schedulable / 4).max(1)),
            Self::All => Some(schedulable),
        }
    }

    /// The number in a CPU-queue ticket, which is always resolved.
    fn cores(self) -> u32 {
        match self {
            Self::Cores(n) => n,
            Self::Auto | Self::All => 0,
        }
    }
}

impl fmt::Display for CpuRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cores(n) => f.pad(&n.to_string()),
            Self::Auto => f.pad("auto"),
            Self::All => f.pad("all"),
        }
    }
}

impl FromStr for CpuRequest {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "all" => Ok(Self::All),
            n => Some(n)
                .filter(|n| n.bytes().all(|b| b.is_ascii_digit()))
                .and_then(|n| n.parse().ok())
                .map(Self::Cores)
                .ok_or_else(|| {
                    format!("invalid CPU request '{s}' (use a whole number of cores, auto, or all)")
                }),
        }
    }
}

impl TryFrom<String> for CpuRequest {
    type Error = String;
    fn try_from(s: String) -> Result<Self, Self::Error> {
        s.parse()
    }
}

impl From<CpuRequest> for String {
    fn from(c: CpuRequest) -> Self {
        c.to_string()
    }
}

/// What one host reports about its cores, before Keel's own limits and reservations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CpuReading {
    pub cores: u32,
    pub idle: Option<f64>,
    pub load_1m: Option<f64>,
    /// When the idle measurement began (epoch seconds).
    pub sampled_at: i64,
}

/// A host's cores as published in `state.json`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CpuSnapshot {
    pub cores: u32,
    /// Cores a new lease could take now: not reserved, not headroom, not busy.
    pub free: u32,
    /// Cores held by running `--cpu` leases.
    pub reserved: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load_1m: Option<f64>,
    pub sampled_at: i64,
}

impl CpuSnapshot {
    /// `22/36 cores free, load 14`
    pub fn label(&self) -> String {
        let load = self.load_1m.map(|v| format!(", load {v:.0}"));
        format!(
            "{}/{} cores free{}",
            self.free,
            self.cores,
            load.unwrap_or_default()
        )
    }
}

/// One host's core budget and its latest measured idle cores.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CpuPool {
    pub cores: u32,
    /// Cores leases may reserve; the rest stays free for the desktop and unmanaged work.
    pub schedulable: u32,
    pub idle: Option<f64>,
    pub sampled_at: i64,
}

impl CpuPool {
    /// Apply the limits of every configured node on this host. `None` when nothing says how many
    /// cores there are.
    pub fn new(cfg: &KeelConfig, node: &NodeConfig, reading: Option<CpuReading>) -> Option<Self> {
        let cap = host_nodes(cfg, node).filter_map(|n| n.cpu_cores).min();
        let cores = match (reading.map(|r| r.cores), cap) {
            (Some(seen), Some(cap)) => seen.min(cap),
            (seen, cap) => seen.or(cap)?,
        };
        let reserve = host_nodes(cfg, node)
            .map(|n| n.cpu_reserve(cores))
            .max()
            .unwrap_or_default();
        Some(Self {
            cores,
            schedulable: cores.saturating_sub(reserve).max(1),
            idle: reading
                .and_then(|r| r.idle)
                .map(|idle| idle.min(cores.into())),
            sampled_at: reading.map_or(0, |r| r.sampled_at),
        })
    }

    fn free(&self, reserved: u32) -> u32 {
        let unreserved = self.schedulable.saturating_sub(reserved);
        self.idle
            .map_or(unreserved, |idle| unreserved.min(idle.round() as u32))
    }
}

/// May waiting `lease` start? `queue` is one host's CPU queue in order, running leases included.
///
/// Order is strict: cores wanted by every waiter ahead stay set aside, from the budget and from
/// the idle cores alike, so a stream of small jobs can never overtake a large one. Measured load
/// only delays the head of the line. The head outwaits a busy host after a minute when Keel runs
/// nothing there, else once no lease has started for as long as a P2 job takes to age, so
/// unmanaged load slows Keel down without ever stopping it.
pub fn verify_cpu_budget(
    pool: &CpuPool,
    queue: &[TicketMeta],
    lease: &str,
    now: i64,
) -> Result<(), String> {
    let (mut running, mut ramping, mut ahead) = (0u32, 0u32, 0u32);
    let mut newest = None;
    let mut me: Option<&TicketMeta> = None;
    let mut last_waiter = None;
    for t in queue {
        let cores = t.cpu.cores();
        if let Some(since) = t.cpu_since {
            running = running.saturating_add(cores);
            newest = newest.max(Some(since.min(now)));
            if since > pool.sampled_at - RAMP_SECS && since <= now {
                ramping = ramping.saturating_add(cores);
            }
        } else if t.lease_id.as_deref() == Some(lease) {
            me = me.or(Some(t));
        } else if me.is_none() && t.lease_id != last_waiter {
            // An auto-placed lease may wait here once per GPU of this host, but runs once.
            ahead = ahead.saturating_add(cores);
            last_waiter.clone_from(&t.lease_id);
        }
    }
    let me = me.ok_or("lost its place in the CPU queue")?;
    let want = me.cpu.cores();
    let line = ahead.saturating_add(want);
    if running.saturating_add(line) > pool.schedulable {
        return Err(format!(
            "CPU budget: {want} cores wanted, {} of {} free ({running} reserved, {ahead} wanted ahead in line)",
            pool.schedulable
                .saturating_sub(running.saturating_add(ahead)),
            pool.schedulable
        ));
    }
    // Load is advisory: without a measurement the budget alone decides.
    let Some(idle) = pool.idle else {
        return Ok(());
    };
    // Half a core of slack: background ticks must not hold back a job that fits.
    if f64::from(ramping.saturating_add(line)) <= idle + 0.5 {
        return Ok(());
    }
    let waited = now.saturating_sub(me.created_at as i64);
    let overdue = ahead == 0
        && match newest {
            None => waited >= LOAD_GRACE_SECS,
            Some(since) => waited.min(now - since) >= AGING_PROMOTE_SECS as i64,
        };
    if overdue {
        Ok(())
    } else {
        Err(format!("host CPU is busy, {want} idle cores needed"))
    }
}

/// Environment for a job holding `cores`. A smaller pool the caller chose is kept, unless it was
/// only handed down by an outer lease.
pub fn thread_env(
    cores: u32,
    preset: impl Fn(&str) -> Option<String>,
) -> Vec<(&'static str, String)> {
    let outer = preset(ALLOCATED_ENV);
    let hints = THREAD_HINTS.map(|(key, min)| {
        let size = cores.max(min);
        let kept = preset(key)
            .filter(|v| outer.as_ref() != Some(v))
            .and_then(|v| v.trim().parse::<u32>().ok())
            .filter(|n| (1..size).contains(n));
        (key, kept.unwrap_or(size).to_string())
    });
    std::iter::once((ALLOCATED_ENV, cores.to_string()))
        .chain(hints)
        .collect()
}

/// Batch jobs that compute on the CPU run behind interactive work. A GPU job keeps its normal
/// priority: its few host threads feed the device.
pub(crate) fn runs_nice(request: CpuRequest, gpu: GpuMode, priority: Priority) -> bool {
    !request.is_none() && gpu == GpuMode::None && priority != Priority::P0
}

/// Cumulative kernel CPU ticks across a set of cores. Both counters may wrap.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Ticks {
    idle: u32,
    busy: u32,
}

impl Ticks {
    /// Share of all core time since `before` that was idle.
    fn idle_share(self, before: Self) -> Option<f64> {
        let idle = f64::from(self.idle.wrapping_sub(before.idle));
        let busy = f64::from(self.busy.wrapping_sub(before.busy));
        // `iowait` may step backwards, which reads as a huge wrapped difference: no sample.
        (idle + busy > 0.0 && idle.max(busy) < f64::from(1u32 << 31)).then(|| idle / (idle + busy))
    }

    /// The aggregate `cpu` line of `/proc/stat`.
    fn parse(line: &str) -> Option<Self> {
        Self::parse_fields(line.strip_prefix("cpu ")?)
    }

    /// user nice system idle iowait irq softirq steal. The guest fields after them are already
    /// part of user time.
    fn parse_fields(fields: &str) -> Option<Self> {
        let fields = fields
            .split_whitespace()
            .take(8)
            .map(|n| n.parse::<u64>().ok())
            .collect::<Option<Vec<_>>>()?;
        let idle = fields.get(3)?.wrapping_add(*fields.get(4)?);
        let total = fields.iter().fold(0u64, |sum, n| sum.wrapping_add(*n));
        Some(Self {
            idle: idle as u32,
            busy: total.wrapping_sub(idle) as u32,
        })
    }

    /// The `cpuN` lines of `/proc/stat` for the CPUs in `allowed` (`0-3,8`), and how many those
    /// are. A job pinned to busy CPUs gains nothing from idle ones it may not use.
    #[cfg(any(not(target_os = "macos"), test))]
    fn parse_allowed(stat: &str, allowed: &str) -> Option<(Self, u32)> {
        let may_use = |cpu: u32| {
            allowed.trim().split(',').any(|range| {
                let (lo, hi) = range.split_once('-').unwrap_or((range, range));
                matches!((lo.parse(), hi.parse()), (Ok(lo), Ok(hi)) if (lo..=hi).contains(&cpu))
            })
        };
        let (mut sum, mut cpus) = (Self { idle: 0, busy: 0 }, 0);
        for line in stat.lines() {
            let Some((cpu, fields)) = line.strip_prefix("cpu").and_then(|l| l.split_once(' '))
            else {
                continue;
            };
            if cpu.parse().is_ok_and(may_use) {
                let ticks = Self::parse_fields(fields)?;
                sum.idle = sum.idle.wrapping_add(ticks.idle);
                sum.busy = sum.busy.wrapping_add(ticks.busy);
                cpus += 1;
            }
        }
        (cpus > 0).then_some((sum, cpus))
    }

    /// Counters of the CPUs this process may use, and how many those are.
    ///
    /// Read per core: macOS serves the host-wide total from a rate-limited cache.
    #[cfg(target_os = "macos")]
    fn now() -> Option<(Self, u32)> {
        let (mut cpus, mut len) = (0, 0);
        let mut info: libc::processor_info_array_t = std::ptr::null_mut();
        let result = crate::memory::with_mach_host(|host| unsafe {
            libc::host_processor_info(
                host,
                libc::PROCESSOR_CPU_LOAD_INFO,
                &mut cpus,
                &mut info,
                &mut len,
            )
        });
        if result != 0 || info.is_null() {
            return None;
        }
        let counters = unsafe { std::slice::from_raw_parts(info, len as usize) };
        let mut ticks = Self { idle: 0, busy: 0 };
        for core in counters.as_chunks::<{ libc::CPU_STATE_MAX as usize }>().0 {
            for (state, n) in core.iter().enumerate() {
                let counter = if state == libc::CPU_STATE_IDLE as usize {
                    &mut ticks.idle
                } else {
                    &mut ticks.busy
                };
                *counter = counter.wrapping_add(*n as u32);
            }
        }
        crate::memory::free_mach_array(info, len);
        Some((ticks, cpus))
    }

    #[cfg(not(target_os = "macos"))]
    fn now() -> Option<(Self, u32)> {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        let mut lines = status.lines();
        let allowed = lines.find_map(|l| l.strip_prefix("Cpus_allowed_list:"))?;
        Self::parse_allowed(&std::fs::read_to_string("/proc/stat").ok()?, allowed)
    }
}

#[cfg(target_os = "macos")]
fn local_load() -> Option<f64> {
    let mut load = 0.0;
    (unsafe { libc::getloadavg(&mut load, 1) } == 1).then_some(load)
}

#[cfg(not(target_os = "macos"))]
fn local_load() -> Option<f64> {
    parse_load(&std::fs::read_to_string("/proc/loadavg").ok()?)
}

fn parse_load(raw: &str) -> Option<f64> {
    raw.split_whitespace()
        .next()?
        .parse()
        .ok()
        .filter(|v: &f64| v.is_finite() && *v >= 0.0)
}

/// Cores this process may use: the online ones, on Linux narrowed by affinity and cgroup quota.
fn local_cores() -> Option<u32> {
    std::thread::available_parallelism()
        .ok()?
        .get()
        .try_into()
        .ok()
}

/// Measures this machine's idle cores between two looks at the tick counters: the previous call's
/// when that was moments ago, else one taken after a short pause.
#[derive(Default)]
pub(crate) struct LocalMeter {
    last: Option<(Instant, i64, Ticks, CpuReading)>,
}

impl LocalMeter {
    pub(crate) fn read(&mut self) -> Option<CpuReading> {
        let (sampled_at, before) = match self.last {
            Some((at, _, _, reading)) if at.elapsed() < MIN_SAMPLE => return Some(reading),
            Some((at, stamp, ticks, _)) if at.elapsed() < MAX_SAMPLE => (stamp, Some(ticks)),
            _ => {
                let first = (Utc::now().timestamp(), Ticks::now().map(|(t, _)| t));
                std::thread::sleep(MIN_SAMPLE);
                first
            }
        };
        let (at, stamp, after) = (Instant::now(), Utc::now().timestamp(), Ticks::now());
        let reading = CpuReading {
            cores: local_cores()?,
            idle: before
                .zip(after)
                .and_then(|(t0, (t1, cpus))| Some(t1.idle_share(t0)? * f64::from(cpus))),
            load_1m: local_load(),
            sampled_at,
        };
        self.last = after.map(|(ticks, _)| (at, stamp, ticks, reading));
        Some(reading)
    }
}

/// Appended to the Linux SSH probe. Must stay free of single quotes. `nproc` honors affinity
/// (and `OMP_*`, hence the `unset`); the loop finds a cgroup v2 quota on any ancestor.
pub(crate) const REMOTE_PROBE: &str = r#"echo "@@CPU@@"; (unset OMP_NUM_THREADS OMP_THREAD_LIMIT; echo "cores $(nproc)"); echo "online $(getconf _NPROCESSORS_ONLN)"; echo "load $(cat /proc/loadavg)"; head -n 1 /proc/stat; sleep 0.2; head -n 1 /proc/stat; cg=$(sed -n "s/^0:://p" /proc/self/cgroup); while [ -n "$cg" ]; do echo "quota $(cat "/sys/fs/cgroup$cg/cpu.max" 2>/dev/null)"; cg=${cg%/*}; done"#;

/// Parse the `@@CPU@@` section written by `REMOTE_PROBE`.
pub fn parse_remote_reading(section: &str, sampled_at: i64) -> Option<CpuReading> {
    let (mut cores, mut online, mut load_1m) = (None, None, None);
    let mut quota = u32::MAX;
    let mut ticks = Vec::with_capacity(2);
    for line in section.lines() {
        let Some((key, rest)) = line.split_once(' ') else {
            continue;
        };
        match key {
            "cores" => cores = rest.trim().parse::<u32>().ok(),
            "online" => online = rest.trim().parse::<u32>().ok(),
            "load" => load_1m = parse_load(rest),
            "cpu" => ticks.extend(Ticks::parse(line)),
            "quota" => {
                let mut n = rest.split_whitespace().map(|n| n.parse::<u64>());
                if let (Some(Ok(max)), Some(Ok(period @ 1..))) = (n.next(), n.next()) {
                    quota = quota.min((max / period).clamp(1, u32::MAX.into()) as u32);
                }
            }
            _ => {}
        }
    }
    let online = online.or(cores).filter(|n| *n > 0)?;
    Some(CpuReading {
        cores: cores.filter(|n| *n > 0).unwrap_or(online).min(quota),
        idle: match ticks[..] {
            [before, after] => after
                .idle_share(before)
                .map(|share| share * f64::from(online)),
            _ => None,
        },
        load_1m,
        sampled_at,
    })
}

/// The collector's last reading of `node`.
fn collected(state: Option<&KeelState>, node: &NodeConfig, now: i64) -> Option<CpuReading> {
    let state = state?;
    let cpu = state
        .nodes
        .iter()
        .find(|n| n.name == node.name)?
        .cpu
        .as_ref()?;
    let fresh = now.saturating_sub(state.timestamp_epoch) <= MAX_IDLE_AGE_SECS;
    Some(CpuReading {
        cores: cpu.cores,
        idle: cpu.idle.filter(|_| fresh),
        load_1m: cpu.load_1m,
        sampled_at: cpu.sampled_at,
    })
}

fn unknown_cores(target: &str) -> String {
    format!("{target}: core count unknown; restart keel collect or set cpu_cores")
}

/// Tickets of `node`'s host, whichever of its GPUs a lease named.
fn queue_dir(cfg: &KeelConfig, node: &NodeConfig) -> Option<PathBuf> {
    let first = host_nodes(cfg, node).next()?;
    Some(
        cfg.effective_lock_dir()
            .join(&first.lock_target)
            .join("state/cpu/tickets"),
    )
}

/// The supervisor and the job are gone; only a helper the job left behind still holds the lock.
fn abandoned(t: &TicketMeta) -> bool {
    t.cpu_since.is_some()
        && t.child_pid.is_some_and(|pid| !pgroup_alive(pid as i32))
        && !is_lease_pid_alive(t.pid, &t.birth)
}

/// One host's CPU queue in order, running leases included. A live ticket that does not say how
/// many cores it holds is an error, never zero.
fn read_queue(dir: &Path, now: i64) -> Result<Vec<TicketMeta>, String> {
    let mut queue: Vec<TicketMeta> = list_raw_live_tickets(dir)?
        .into_iter()
        .map(|(t, _)| t)
        .filter(|t| !abandoned(t))
        .collect();
    if queue.iter().any(|t| t.cpu.cores() == 0) {
        return Err("unreadable ticket in the CPU queue".into());
    }
    sort_queue(&mut queue, now);
    Ok(queue)
}

/// Priority with P2 aging, then arrival. Ties break on the lease, not the file name, so two gangs
/// line up alike on every host.
fn sort_queue(queue: &mut [TicketMeta], now: i64) {
    let rank =
        |t: &TicketMeta| effective_priority(t.priority, t.created_at as u64, now as u64, false);
    queue.sort_by(|a, b| (rank(a), a.seq, &a.lease_id).cmp(&(rank(b), b.seq, &b.lease_id)));
}

fn host_queue(cfg: &KeelConfig, node: &NodeConfig) -> Vec<TicketMeta> {
    queue_dir(cfg, node)
        .and_then(|dir| read_queue(&dir, Utc::now().timestamp()).ok())
        .unwrap_or_default()
}

/// Every CPU ticket on every configured host.
pub(crate) fn all_tickets(cfg: &KeelConfig) -> Vec<TicketMeta> {
    let mut dirs: Vec<PathBuf> = cfg.nodes.iter().filter_map(|n| queue_dir(cfg, n)).collect();
    dirs.sort();
    dirs.dedup();
    let now = Utc::now().timestamp();
    dirs.iter()
        .filter_map(|dir| read_queue(dir, now).ok())
        .flatten()
        .collect()
}

/// Leases waiting for cores alone; one that also wants a GPU is counted by its GPU ticket.
pub(crate) fn waiting_without_gpu(cfg: &KeelConfig) -> usize {
    all_tickets(cfg)
        .into_iter()
        .filter(|t| t.cpu_since.is_none() && t.gpu_mode == GpuMode::None)
        .map(|t| t.lease_id)
        .collect::<std::collections::HashSet<_>>()
        .len()
}

fn reserved(queue: &[TicketMeta]) -> u32 {
    queue
        .iter()
        .filter(|t| t.cpu_since.is_some())
        .fold(0, |sum, t| sum.saturating_add(t.cpu.cores()))
}

/// A reading with this host's limits and reservations applied, for `state.json`.
pub(crate) fn snapshot(
    cfg: &KeelConfig,
    node: &NodeConfig,
    reading: CpuReading,
) -> Option<CpuSnapshot> {
    let pool = CpuPool::new(cfg, node, Some(reading))?;
    let reserved = reserved(&host_queue(cfg, node));
    Some(CpuSnapshot {
        cores: pool.cores,
        free: pool.free(reserved),
        reserved,
        idle: pool.idle.map(|v| (v * 10.0).round() / 10.0),
        load_1m: reading.load_1m,
        sampled_at: reading.sampled_at,
    })
}

/// Could `lease` start on `target` now, going by the last snapshot and the live queue?
pub(crate) fn fits_now(
    cfg: &KeelConfig,
    target: &str,
    lease: &str,
    request: CpuRequest,
    state: Option<&KeelState>,
) -> bool {
    if request.is_none() {
        return true;
    }
    let Some(node) = cfg.node_by_lock_target(target) else {
        return false;
    };
    let reading = collected(state, node, Utc::now().timestamp());
    let Some(pool) = CpuPool::new(cfg, node, reading) else {
        return false;
    };
    let claimed = host_queue(cfg, node)
        .iter()
        .filter(|t| t.lease_id.as_deref() != Some(lease))
        .fold(0u32, |sum, t| sum.saturating_add(t.cpu.cores()));
    request
        .resolve(pool.schedulable)
        .is_some_and(|want| want <= pool.free(claimed))
}

/// Why a lease in the CPU queue is still waiting, one line per host, for `keel why`.
pub(crate) fn explain(cfg: &KeelConfig, lease: &str) -> Vec<String> {
    let now = Utc::now().timestamp();
    let state = load_fresh_state(cfg, MAX_CORES_AGE_SECS);
    let mut out = Vec::new();
    for node in &cfg.nodes {
        let queue = host_queue(cfg, node);
        if !queue.iter().any(|t| {
            t.lease_id.as_deref() == Some(lease)
                && t.cpu_since.is_none()
                && t.target == node.lock_target
        }) {
            continue;
        }
        let reading = if node.is_remote() {
            collected(state.as_ref(), node, now)
        } else {
            LocalMeter::default().read()
        };
        out.push(match CpuPool::new(cfg, node, reading) {
            Some(pool) => match verify_cpu_budget(&pool, &queue, lease, now) {
                Err(reason) => format!("{}: {reason}", node.lock_target),
                Ok(()) => format!("{}: cores are free", node.lock_target),
            },
            None => unknown_cores(&node.lock_target),
        });
    }
    out
}

/// Why a lease did not get its cores.
#[derive(Debug, PartialEq)]
pub(crate) enum Denied {
    Wait(String),
    /// The request is too large, whatever finishes.
    Never(String),
}

/// A waiter's place in the CPU queue of each host it needs, and its reservation once granted.
/// Dropping it gives up both.
#[derive(Default)]
pub(crate) struct CpuClaim {
    /// `(seq, created_at)` to line up at, also after giving up a place.
    position: Option<(u64, f64)>,
    layouts: Vec<TargetLayout>,
    tickets: Vec<HeldTicket>,
    /// Since when a gate other than cores has held the lease.
    blocked_since: Option<Instant>,
    meter: LocalMeter,
}

/// One physical host a lease needs cores on.
struct Need<'a> {
    target: &'a str,
    dir: PathBuf,
    pool: CpuPool,
    want: u32,
}

impl CpuClaim {
    pub(crate) fn at(position: (u64, f64)) -> Self {
        Self {
            position: Some(position),
            ..Self::default()
        }
    }

    fn withdraw(&mut self) {
        self.tickets.clear();
        self.layouts.clear();
    }

    /// Another gate refused the lease. A short hold keeps its place in line; a long one gives it
    /// up, so that a job stuck behind a GPU never holds back jobs that could run.
    pub(crate) fn blocked_elsewhere(&mut self) {
        let since = *self.blocked_since.get_or_insert_with(Instant::now);
        if since.elapsed() >= PLACE_GRACE {
            self.withdraw();
        }
    }

    pub(crate) fn fds(&self) -> impl Iterator<Item = RawFd> + '_ {
        self.tickets.iter().map(|t| t.file.as_raw_fd())
    }

    /// Cores the job may use: one process tree, so the smallest share of a gang.
    pub(crate) fn cores(&self) -> Option<u32> {
        self.tickets.iter().map(|t| t.meta.cpu.cores()).min()
    }

    /// Name the job's process group in the ledger, which tells its helpers from the job.
    pub(crate) fn record_child(&self, pid: u32) {
        for t in &self.tickets {
            let meta = TicketMeta {
                child_pid: Some(pid),
                ..t.meta.clone()
            };
            if let Err(e) = t.rewrite(&meta) {
                eprintln!("[keel] warning: CPU ticket not updated ({e})");
            }
        }
    }

    /// Check for cores before any other gate. An impossible request fails here, not after hours
    /// behind a GPU, and a lease already in line waits without probing anything else.
    pub(crate) fn peek(
        &mut self,
        cfg: &KeelConfig,
        targets: &[String],
        request: CpuRequest,
        check_load: bool,
    ) -> Result<(), Denied> {
        if request.is_none() {
            return Ok(());
        }
        let queued = !self.tickets.is_empty();
        let needs = match self.needs(cfg, targets, request, check_load && queued) {
            Ok(needs) => needs,
            Err(e) => {
                self.withdraw();
                return Err(e);
            }
        };
        let now = Utc::now().timestamp();
        if queued {
            self.resize(&needs)?;
            return needs.iter().try_for_each(|need| self.verify(need, now));
        }
        // The outer lease ends only after this one, so waiting for cores beside it could hang.
        let outer = std::env::var(LEASE_ENV).ok();
        if outer.is_some()
            && needs.iter().any(|need| {
                read_queue(&need.dir, now)
                    .is_ok_and(|queue| queue.iter().any(|t| t.lease_id == outer))
            })
        {
            return Err(Denied::Never(format!(
                "already inside a CPU lease: drop --cpu here and use ${ALLOCATED_ENV}"
            )));
        }
        Ok(())
    }

    /// Reserve cores on every host behind `targets`, all or nothing, or take a place in line.
    /// The last gate: whoever queues here could otherwise start right away.
    pub(crate) fn commit(
        &mut self,
        cfg: &KeelConfig,
        targets: &[String],
        spec: &TicketSpec<'_>,
        auto_place: bool,
        check_load: bool,
    ) -> Result<(), Denied> {
        if spec.cpu.is_none() {
            return Ok(());
        }
        self.blocked_since = None;
        let needs = self.needs(cfg, targets, spec.cpu, check_load)?;
        if self.tickets.is_empty() {
            for need in &needs {
                if let Err(e) = self.enter(cfg, need, spec, auto_place) {
                    self.withdraw();
                    return Err(Denied::Wait(format!("CPU queue: {e}")));
                }
            }
        } else {
            self.resize(&needs)?;
        }
        // Grants on a host are decided and recorded under its CPU register lock.
        let _registers = lock_registers(&self.layouts).map_err(Denied::Wait)?;
        let now = Utc::now().timestamp();
        needs.iter().try_for_each(|need| self.verify(need, now))?;
        let granted = self.tickets.iter_mut().try_for_each(|t| {
            t.meta.cpu_since = Some(now);
            t.rewrite(&t.meta)
        });
        granted.map_err(|e| {
            self.withdraw();
            Denied::Wait(format!("CPU queue: {e}"))
        })
    }

    /// Bring queued tickets to the sizes just resolved: `all` follows the host's capacity, or it
    /// could wait forever for cores that are gone. A ticket keeps its file, so also its place.
    fn resize(&mut self, needs: &[Need<'_>]) -> Result<(), Denied> {
        let mut pairs = self.tickets.iter().zip(needs);
        if pairs.all(|(t, need)| t.meta.cpu == CpuRequest::Cores(need.want)) {
            return Ok(());
        }
        let _registers = lock_registers(&self.layouts).map_err(Denied::Wait)?;
        let resized = self
            .tickets
            .iter_mut()
            .zip(needs)
            .try_for_each(|(t, need)| {
                t.meta.cpu = CpuRequest::Cores(need.want);
                t.rewrite(&t.meta)
            });
        resized.map_err(|e| {
            self.withdraw();
            Denied::Wait(format!("CPU queue: {e}"))
        })
    }

    fn verify(&self, need: &Need<'_>, now: i64) -> Result<(), Denied> {
        let lease = self
            .tickets
            .first()
            .and_then(|t| t.meta.lease_id.as_deref())
            .unwrap_or_default();
        read_queue(&need.dir, now)
            .and_then(|queue| verify_cpu_budget(&need.pool, &queue, lease, now))
            .map_err(|reason| Denied::Wait(format!("{}: {reason}", need.target)))
    }

    /// One entry per physical host: two GPUs of one machine share its cores.
    fn needs<'a>(
        &mut self,
        cfg: &KeelConfig,
        targets: &'a [String],
        request: CpuRequest,
        check_load: bool,
    ) -> Result<Vec<Need<'a>>, Denied> {
        let mut needs: Vec<Need<'a>> = Vec::with_capacity(targets.len());
        let mut state = None;
        let now = Utc::now().timestamp();
        for target in targets {
            let (node, dir) = cfg
                .node_by_lock_target(target)
                .and_then(|n| Some((n, queue_dir(cfg, n)?)))
                .ok_or_else(|| Denied::Never(format!("unknown target '{target}'")))?;
            if needs.iter().any(|need| need.dir == dir) {
                continue;
            }
            let reading = if node.is_remote() {
                let state = state.get_or_insert_with(|| load_fresh_state(cfg, MAX_CORES_AGE_SECS));
                collected(state.as_ref(), node, now)
            } else if check_load {
                self.meter.read()
            } else {
                local_cores().map(|cores| CpuReading {
                    cores,
                    idle: None,
                    load_1m: None,
                    sampled_at: now,
                })
            };
            let mut pool = CpuPool::new(cfg, node, reading)
                .ok_or_else(|| Denied::Wait(unknown_cores(target)))?;
            if !check_load {
                pool.idle = None;
            }
            let want = request.resolve(pool.schedulable).ok_or_else(|| {
                Denied::Never(format!(
                    "{request} cores can never fit on {target}: leases may hold {} of its {} (--cpu all takes them)",
                    pool.schedulable, pool.cores
                ))
            })?;
            needs.push(Need {
                target,
                dir,
                pool,
                want,
            });
        }
        Ok(needs)
    }

    fn enter(
        &mut self,
        cfg: &KeelConfig,
        need: &Need<'_>,
        spec: &TicketSpec<'_>,
        auto_place: bool,
    ) -> Result<(), String> {
        let group = spec.lock_group;
        let first = cfg
            .node_by_lock_target(need.target)
            .and_then(|n| host_nodes(cfg, n).next())
            .ok_or("unknown host")?;
        let host = ensure_target_layout(cfg.effective_lock_dir(), group, &first.lock_target)?;
        // Group-writable from the start: another account may finish a half-made layout.
        ensure_subdir(&host.state_dir, group, "cpu", 0o2775, true)?;
        let mut layout = ensure_target_layout(&host.state_dir, group, "cpu")?;
        layout.target = need.target.to_string();
        // Tickets are group-readable, and a command line may hold secrets.
        let spec = TicketSpec {
            cpu: CpuRequest::Cores(need.want),
            cmd: &[],
            ..*spec
        };
        let layouts = std::slice::from_ref(&layout);
        let ticket = create_gang_tickets_at(layouts, &spec, self.position, auto_place)?.remove(0);
        // One position on every host, or two gangs could each be ahead of the other.
        self.position = Some((ticket.meta.seq, ticket.meta.created_at));
        self.layouts.push(layout);
        self.tickets.push(ticket);
        Ok(())
    }
}

#[cfg(test)]
#[path = "cpu_tests.rs"]
mod tests;
