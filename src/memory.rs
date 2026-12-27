//! Host memory telemetry and a fail-closed admission latch, separate from GPU/dashboard probes.
use crate::config::{is_safe_ssh_host_token, KeelConfig, NodeConfig, NodeKind};
use crate::queue::{is_valid_lease_id, read_reservation_entries};
#[cfg(target_os = "macos")]
use crate::telemetry::mac_available_bytes;
use crate::telemetry::{atomic_write, ensure_state_dir};
use crate::{bytes_to_gb, kib_to_gb};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tokio::process::Command;

const SAMPLE_SECS: i64 = 5;
const MAX_SAMPLE_AGE: i64 = 12;
const DROP_WINDOW: i64 = 15;
const DROP_FRACTION: f64 = 0.12;
const RING_CAP: usize = 24;
const LOG_CAP: u64 = 1_000_000;
const MAX_TREES: usize = 12;
const MAX_MEMBERS: usize = 6;
const MAX_LEASES: usize = 32;
const PS_FIELDS: &str = "pid=,ppid=,rss=,lstart=,comm=";
const LINUX_SAMPLE: &str = "cat /proc/meminfo; echo @vm; cat /proc/vmstat; echo @psi; cat /proc/pressure/memory 2>/dev/null; echo @page; getconf PAGESIZE";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Pressure {
    Normal,
    Warning,
    Critical,
    Unknown,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
struct Sample {
    at: i64,
    total_gb: f64,
    available_gb: f64,
    pressure: Pressure,
    #[serde(skip)]
    swap_out_bytes: Option<u64>,
    swap_out_gb_per_second: Option<f64>,
}

impl Sample {
    fn new(
        at: i64,
        total_gb: f64,
        available_gb: f64,
        pressure: Pressure,
        swap: Option<u64>,
    ) -> Self {
        Self {
            at,
            total_gb,
            available_gb,
            pressure,
            swap_out_bytes: swap,
            swap_out_gb_per_second: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Hold {
    Telemetry,
    Pressure,
    SharpDrop,
    Headroom,
}

impl Hold {
    fn reason(self) -> &'static str {
        match self {
            Self::Telemetry => "memory telemetry unavailable or recovering",
            Self::Pressure => "OS memory pressure warning or critical (including cooldown)",
            Self::SharpDrop => "sharp RAM drop (including cooldown)",
            Self::Headroom => "RAM below the headroom floor (including cooldown)",
        }
    }
}

#[derive(Clone, Copy, Serialize, Deserialize)]
struct Signal {
    at_ms: i64,
    hold: Hold,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct Guard {
    samples: VecDeque<Sample>,
    hold: Option<Hold>,
    healthy_since: Option<i64>,
    reported: bool,
    last_signal_ms: Option<i64>,
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    scoped_anon_gb: HashMap<String, f64>,
}

impl Guard {
    fn accept_signal(&mut self, signal: Signal) -> Option<Hold> {
        self.last_signal_ms = Some(signal.at_ms);
        self.hold = Some(signal.hold);
        self.healthy_since = None;
        (signal.hold != Hold::Telemetry && !self.reported).then_some(signal.hold)
    }

    fn observe(&mut self, mut sample: Sample, floor: f64, cooldown: u64) -> Option<Hold> {
        if let Some(last) = self.samples.back() {
            let elapsed = sample.at.saturating_sub(last.at);
            if !(1..=MAX_SAMPLE_AGE).contains(&elapsed) {
                self.missing();
                self.samples.clear();
            } else if let Some((new, old)) = sample.swap_out_bytes.zip(last.swap_out_bytes) {
                sample.swap_out_gb_per_second = new
                    .checked_sub(old)
                    .map(|d| bytes_to_gb(d) / elapsed as f64);
            }
        }
        let reason = self.trigger(sample, floor);
        if let Some(r) = reason {
            self.hold = Some(r);
            self.healthy_since = None;
        } else if self.hold.is_some()
            && self
                .last_signal_ms
                .is_none_or(|ms| sample.at.saturating_mul(1000) >= ms)
        {
            // A signal can arrive while a probe is in flight. That older sample
            // cannot count towards recovery, even with zero cooldown.
            let since = *self.healthy_since.get_or_insert(sample.at);
            if sample.at.saturating_sub(since) as u64 >= cooldown {
                self.hold = None;
                self.healthy_since = None;
                self.reported = false;
            }
        }
        if self.samples.len() == RING_CAP {
            self.samples.pop_front();
        }
        self.samples.push_back(sample);
        reason.filter(|r| *r != Hold::Telemetry && !self.reported)
    }

    fn missing(&mut self) {
        self.hold.get_or_insert(Hold::Telemetry);
        self.healthy_since = None;
    }

    fn trigger(&self, sample: Sample, floor: f64) -> Option<Hold> {
        match sample.pressure {
            Pressure::Unknown => return Some(Hold::Telemetry),
            Pressure::Warning | Pressure::Critical => return Some(Hold::Pressure),
            Pressure::Normal => {}
        }
        if self
            .samples
            .iter()
            .rev()
            .take_while(|s| sample.at.saturating_sub(s.at) <= DROP_WINDOW)
            .any(|s| s.available_gb - sample.available_gb >= sample.total_gb * DROP_FRACTION)
        {
            return Some(Hold::SharpDrop);
        }
        (sample.available_gb < floor).then_some(Hold::Headroom)
    }

    fn fresh(&self, now: i64) -> Result<Sample, &'static str> {
        let sample = self
            .samples
            .back()
            .copied()
            .filter(|s| (0..=MAX_SAMPLE_AGE).contains(&now.saturating_sub(s.at)))
            .ok_or("stale memory telemetry; check keel collect")?;
        if let Some(hold) = self.hold {
            return Err(hold.reason());
        }
        if sample.pressure != Pressure::Normal
            || sample.total_gb <= 0.0
            || !(0.0..=sample.total_gb).contains(&sample.available_gb)
        {
            return Err("invalid or unhealthy memory telemetry");
        }
        Ok(sample)
    }
}

pub(crate) fn same_host(a: &NodeConfig, b: &NodeConfig) -> bool {
    match (a.ssh_host.as_deref(), b.ssh_host.as_deref()) {
        (None, None) => true,
        (Some(a), Some(b)) => a.eq_ignore_ascii_case(b),
        _ => false,
    }
}

pub(crate) fn host_nodes<'a>(
    cfg: &'a KeelConfig,
    node: &'a NodeConfig,
) -> impl Iterator<Item = &'a NodeConfig> {
    cfg.nodes.iter().filter(move |n| same_host(n, node))
}

pub(crate) fn host_floor(cfg: &KeelConfig, node: &NodeConfig, total: f64) -> f64 {
    host_nodes(cfg, node)
        .map(|sibling| sibling.memory_floor(total))
        .fold(0.0, f64::max)
}

pub(crate) fn host_sample_path(cfg: &KeelConfig, first: &NodeConfig) -> PathBuf {
    cfg.state_dir
        .join(format!("memory-{}.json", first.lock_target))
}

fn load(path: &Path) -> Option<Guard> {
    let guard: Guard = serde_json::from_slice(&fs::read(path).ok()?).ok()?;
    (guard.samples.len() <= RING_CAP).then_some(guard)
}

fn save(path: &Path, guard: &Guard) -> Result<(), String> {
    let data = serde_json::to_vec(guard).map_err(|e| e.to_string())?;
    atomic_write(path, &data, 0o644)
}

fn signal_path(cfg: &KeelConfig, first: &NodeConfig) -> PathBuf {
    cfg.effective_lock_dir()
        .join(&first.lock_target)
        .join("state/memory-hold.json")
}

fn pending_signal(
    cfg: &KeelConfig,
    first: &NodeConfig,
    guard: &Guard,
) -> Result<Option<Signal>, &'static str> {
    match fs::read(signal_path(cfg, first)) {
        Ok(raw) => {
            let signal: Signal =
                serde_json::from_slice(&raw).map_err(|_| "invalid live memory hold")?;
            Ok((Some(signal.at_ms) > guard.last_signal_ms).then_some(signal))
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(_) => Err("cannot read live memory hold"),
    }
}

fn publish_signal(cfg: &KeelConfig, first: &NodeConfig, hold: Hold) -> Result<(), String> {
    let signal = Signal {
        at_ms: chrono::Utc::now().timestamp_millis(),
        hold,
    };
    let body = serde_json::to_vec(&signal).map_err(|e| e.to_string())?;
    // Admission may be invoked by another member of the shared lock group.
    atomic_write(&signal_path(cfg, first), &body, 0o664)
}

fn current_guard(cfg: &KeelConfig, node: &NodeConfig) -> Result<(Guard, Sample), String> {
    let first = host_nodes(cfg, node).next().ok_or("unknown memory host")?;
    let guard = load(&host_sample_path(cfg, first))
        .ok_or("missing memory telemetry; start keel collect")?;
    if let Some(signal) = pending_signal(cfg, first, &guard)? {
        return Err(signal.hold.reason().into());
    }
    let sample = guard.fresh(now())?;
    Ok((guard, sample))
}

pub(crate) fn check_hold(cfg: &KeelConfig, node: &NodeConfig) -> Result<(), String> {
    current_guard(cfg, node).map(|_| ())
}

pub(crate) fn budget_sample(cfg: &KeelConfig, node: &NodeConfig) -> Option<(f64, f64)> {
    let (_, sample) = current_guard(cfg, node).ok()?;
    let total = node
        .ram_total_gb
        .map_or(sample.total_gb, |v| v.min(sample.total_gb));
    Some((total, sample.available_gb.min(total)))
}

pub(crate) enum Admission<'a> {
    Reserve(&'a str),
    AfterYield(&'a [&'a str]),
}

pub(crate) fn check_admission(
    cfg: &KeelConfig,
    node: &NodeConfig,
    admission: Admission<'_>,
    requested: f64,
    uses_gpu: bool,
    injected: Option<(f64, f64)>,
) -> Result<(), String> {
    let mut hosts = host_nodes(cfg, node);
    let first = hosts.next().ok_or("unknown memory host")?;
    let mut reservations = HashMap::new();
    let mut baseline: f64 = 0.0;
    for sibling in std::iter::once(first).chain(hosts) {
        baseline = baseline.max(sibling.resident_baseline_gb);
        for entry in read_reservation_entries(cfg.effective_lock_dir(), &sibling.lock_target)? {
            if entry.ram_gb > 0.0
                && !matches!(admission, Admission::Reserve(id) if entry.lease_id == id)
                && !reservations.contains_key(&entry.lease_id)
                && crate::queue::reservation_alive(&entry)
            {
                reservations.insert(entry.lease_id.clone(), entry);
            }
        }
    }
    let (mut declared, mut freed) = (0.0, 0.0);
    // A yield cancels the full reservation, but only measured usage can return
    // to available memory. Charge each lease once, even across sibling GPUs.
    let mut pending_for = |e: &crate::telemetry::ActiveLeaseEntry, used: f64| {
        let used = used.clamp(0.0, e.ram_gb);
        if matches!(admission, Admission::AfterYield(ids) if ids.contains(&e.lease_id.as_str())) {
            freed += used;
            0.0
        } else {
            declared += e.ram_gb;
            e.ram_gb - used
        }
    };
    let (total, available, pending) = if let Some((total, available)) = injected {
        let pending: f64 = reservations.values().map(|e| pending_for(e, 0.0)).sum();
        (total, available, pending)
    } else {
        let (guard, mut sample) = current_guard(cfg, first)?;
        let pending;
        if node.is_remote() {
            // Samples measure cgroup resident anonymous bytes before MemAvailable. If a
            // remote command has no Keel scope or cannot be measured, leave it fully reserved.
            pending = reservations
                .values()
                .map(|e| {
                    let used = if e.created_at < sample.at {
                        guard
                            .scoped_anon_gb
                            .get(&e.lease_id)
                            .copied()
                            .unwrap_or_default()
                    } else {
                        0.0
                    };
                    pending_for(e, used)
                })
                .sum();
        } else {
            pending = if reservations.is_empty() {
                0.0
            } else {
                let processes = local_ps(false).unwrap_or_default();
                let mut credited = HashSet::new();
                reservations
                    .values()
                    .map(|e| {
                        let used: f64 = e
                            .child_pid
                            .zip(e.child_birth.as_deref())
                            .filter(|(pid, birth)| {
                                processes.get(pid).is_some_and(|p| {
                                    p.start_time == *birth
                                        || (cfg!(target_os = "linux")
                                            && !birth.is_empty()
                                            && crate::telemetry::proc_birth(*pid) == *birth)
                                })
                            })
                            .map_or(0.0, |(root, _)| {
                                processes
                                    .values()
                                    .filter(|p| {
                                        within_tree(p, root, &processes) && credited.insert(p.pid)
                                    })
                                    .map(credited_gb)
                                    .sum()
                            });
                        pending_for(e, used)
                    })
                    .sum()
            };
            // Measure available memory *after* observing active consumption, so a newly started
            // process isn't credited against a sample taken before it allocated that memory.
            sample =
                local_sample(now(), node.effective_kind()).ok_or("live OS memory probe failed")?;
            let floor = host_floor(cfg, node, sample.total_gb);
            if let Some(hold) = guard.trigger(sample, floor) {
                // The next 5 s sample might miss this observation entirely. Carry it across
                // processes so even a brief warning requires a full healthy cooldown.
                publish_signal(cfg, first, hold)?;
                return Err(hold.reason().into());
            }
        }
        let total = node
            .ram_total_gb
            .map_or(sample.total_gb, |cap| cap.min(sample.total_gb));
        (total, sample.available_gb.min(total), pending)
    };
    if !total.is_finite() || total <= 0.0 || !available.is_finite() || available < 0.0 {
        return Err("invalid host memory telemetry".into());
    }
    // The resident baseline is already reflected in live available RAM. Use it only as a
    // separate upper bound, not as another deduction from live RAM.
    let floor = host_floor(cfg, node, total);
    let after =
        (available + freed - pending - requested).min(total - baseline - declared - requested);
    if after < floor {
        return Err(format!(
            "RAM headroom: {after:.1} GB after reservations, need {floor:.1} GB free"
        ));
    }
    if uses_gpu
        && node
            .gpu_wired_limit_gb
            .is_some_and(|cap| baseline + declared + requested > cap)
    {
        return Err("GPU wired memory ceiling exceeded".into());
    }
    Ok(())
}

fn now() -> i64 {
    chrono::Utc::now().timestamp()
}

fn number(raw: &str, key: &str) -> Option<u64> {
    raw.lines().find_map(|line| {
        let mut words = line.split_whitespace();
        (words.next()? == key)
            .then(|| words.next()?.parse().ok())
            .flatten()
    })
}

fn linux_sample(at: i64, mem: &str, vm: &str, psi: &str, page_size: u64) -> Option<Sample> {
    let total = kib_to_gb(number(mem, "MemTotal:")?);
    let avail = kib_to_gb(number(mem, "MemAvailable:")?);
    if total <= 0.0 || avail > total || page_size == 0 {
        return None;
    }
    let avg = |kind: &str| {
        psi.lines()
            .find_map(|line| {
                let (prefix, values) = line.split_once(' ')?;
                (prefix == kind)
                    .then_some(values)?
                    .split_whitespace()
                    .find_map(|v| v.strip_prefix("avg10=")?.parse::<f64>().ok())
            })
            .filter(|v| v.is_finite() && *v >= 0.0)
    };
    // PSI reports percent of time stalled, not percent of RAM used. On systems with PSI
    // disabled, MemAvailable still supplies the low-memory signal (and the configured floor).
    let pressure = if avail <= total * 0.02 || avg("full").is_some_and(|v| v >= 10.0) {
        Pressure::Critical
    } else if avail <= total * 0.05
        || avg("some").is_some_and(|v| v >= 10.0)
        || avg("full").is_some_and(|v| v >= 2.0)
    {
        Pressure::Warning
    } else {
        Pressure::Normal
    };
    Some(Sample::new(
        at,
        total,
        avail,
        pressure,
        number(vm, "pswpout").map(|v| v.saturating_mul(page_size)),
    ))
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn mach_host_self() -> libc::mach_port_t;
    static mach_task_self_: libc::mach_port_t;
    fn mach_port_deallocate(
        task: libc::mach_port_t,
        name: libc::mach_port_t,
    ) -> libc::kern_return_t;
}

/// Lend `f` this host's Mach port; every `mach_host_self` call adds a reference to give back.
#[cfg(target_os = "macos")]
pub(crate) fn with_mach_host<T>(f: impl FnOnce(libc::mach_port_t) -> T) -> T {
    let host = unsafe { mach_host_self() };
    let out = f(host);
    unsafe { mach_port_deallocate(mach_task_self_, host) };
    out
}

/// Free an array the kernel allocated in this task.
#[cfg(target_os = "macos")]
pub(crate) fn free_mach_array(data: *mut libc::integer_t, len: libc::mach_msg_type_number_t) {
    let bytes = len as usize * std::mem::size_of::<libc::integer_t>();
    unsafe { libc::vm_deallocate(mach_task_self_, data as libc::vm_address_t, bytes) };
}

#[cfg(target_os = "macos")]
fn mac_sample(at: i64) -> Option<Sample> {
    fn sysctl<T: Copy + Default>(name: &std::ffi::CStr) -> Option<T> {
        let mut value = T::default();
        let mut size = std::mem::size_of::<T>();
        let result = unsafe {
            libc::sysctlbyname(
                name.as_ptr(),
                (&mut value as *mut T).cast(),
                &mut size,
                std::ptr::null_mut(),
                0,
            )
        };
        (result == 0 && size == std::mem::size_of::<T>()).then_some(value)
    }
    let total = sysctl::<u64>(c"hw.memsize").filter(|v| *v > 0)?;
    let pressure = match sysctl::<i32>(c"kern.memorystatus_vm_pressure_level") {
        Some(1) => Pressure::Normal,
        Some(2) => Pressure::Warning,
        Some(4) => Pressure::Critical,
        _ => Pressure::Unknown,
    };
    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if page_size <= 0 {
        return None;
    }
    let mut vm: libc::vm_statistics64 = unsafe { std::mem::zeroed() };
    let mut count = libc::HOST_VM_INFO64_COUNT;
    let result = with_mach_host(|host| unsafe {
        libc::host_statistics64(
            host,
            libc::HOST_VM_INFO64,
            (&mut vm as *mut libc::vm_statistics64).cast(),
            &mut count,
        )
    });
    if result != 0 {
        return None;
    }
    // Same definition as the vm_stat display, whose free count also leaves out speculative pages.
    let available = mac_available_bytes(
        vm.free_count.saturating_sub(vm.speculative_count).into(),
        vm.external_page_count.into(),
        vm.purgeable_count.into(),
        page_size as u64,
        total,
    );
    Some(Sample::new(
        at,
        bytes_to_gb(total),
        bytes_to_gb(available),
        pressure,
        Some(vm.swapouts.saturating_mul(page_size as u64)),
    ))
}

fn local_sample(at: i64, kind: NodeKind) -> Option<Sample> {
    match kind {
        #[cfg(target_os = "macos")]
        NodeKind::Macos => mac_sample(at),
        #[cfg(target_os = "linux")]
        NodeKind::LinuxNvidia | NodeKind::Auto => {
            let pages = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            linux_sample(
                at,
                &fs::read_to_string("/proc/meminfo").ok()?,
                &fs::read_to_string("/proc/vmstat").unwrap_or_default(),
                &fs::read_to_string("/proc/pressure/memory").unwrap_or_default(),
                u64::try_from(pages).ok()?,
            )
        }
        _ => None,
    }
}

async fn remote(node: &NodeConfig, command: &str) -> Option<String> {
    let entry = node.via_ssh_host.as_deref().or(node.ssh_host.as_deref())?;
    if !is_safe_ssh_host_token(entry) {
        return None;
    }
    let nested;
    let cmd = if let Some(peer) = node.peer_alias.as_deref() {
        if !is_safe_ssh_host_token(peer) {
            return None;
        }
        let quoted = command.replace('\'', "'\\''");
        nested = format!("exec ssh -n -o BatchMode=yes -o ConnectTimeout=2 -- {peer} '{quoted}'");
        &nested
    } else {
        command
    };
    let out = tokio::time::timeout(
        Duration::from_secs(4),
        Command::new("/usr/bin/ssh")
            .kill_on_drop(true)
            .args([
                "-n",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=2",
                "--",
                entry,
                cmd,
            ])
            .output(),
    )
    .await
    .ok()?
    .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

async fn sample(
    cfg: &KeelConfig,
    node: &NodeConfig,
    at: i64,
) -> Option<(Sample, HashMap<String, f64>)> {
    if !node.is_remote() {
        return Some((local_sample(at, node.effective_kind())?, HashMap::new()));
    }
    let mut ids = HashSet::new();
    for n in host_nodes(cfg, node) {
        for e in
            read_reservation_entries(cfg.effective_lock_dir(), &n.lock_target).unwrap_or_default()
        {
            if e.ram_gb > 0.0 && is_valid_lease_id(&e.lease_id) {
                ids.insert(e.lease_id);
            }
            if ids.len() >= MAX_LEASES {
                break;
            }
        }
        if ids.len() >= MAX_LEASES {
            break;
        }
    }
    let mut command = String::new();
    if !ids.is_empty() {
        command = format!(
            r#"for id in {}; do
            cg=$(systemctl --user show -p ControlGroup --value "keel-$id.scope" 2>/dev/null) || continue
            case "$cg" in /*) ;; *) continue;; esac
            awk -v id="$id" '$1=="anon" {{print id, $2; exit}}' "/sys/fs/cgroup$cg/memory.stat" 2>/dev/null
        done
        "#,
            ids.iter().map(String::as_str).collect::<Vec<_>>().join(" ")
        );
    }
    command.push_str("echo @mem; ");
    command.push_str(LINUX_SAMPLE);
    let raw = remote(node, &command).await?;
    let (accounts, rest) = raw.split_once("@mem\n")?;
    let scoped = accounts
        .lines()
        .filter_map(|line| {
            let (id, bytes) = line.split_once(' ')?;
            if !ids.contains(id) {
                return None;
            }
            Some((id.into(), bytes_to_gb(bytes.trim().parse().ok()?)))
        })
        .collect();
    let (mem, rest) = rest.split_once("@vm\n")?;
    let (vm, rest) = rest.split_once("@psi\n")?;
    let (psi, pages) = rest.split_once("@page\n")?;
    Some((
        linux_sample(at, mem, vm, psi, pages.trim().parse().ok()?)?,
        scoped,
    ))
}

#[derive(Clone, Serialize)]
struct Process {
    pid: u32,
    ppid: u32,
    comm: String,
    start_time: String,
    rss_gb: f64,
}

type Processes = HashMap<u32, Process>;

fn parse_processes(raw: &str) -> Processes {
    raw.lines()
        .filter_map(|line| {
            // `ps` pads numeric fields, so consume whitespace independently of the field count.
            let mut rest = line.trim_start();
            let mut word = || {
                let (part, tail) = rest.split_once(char::is_whitespace)?;
                rest = tail.trim_start();
                Some(part)
            };
            let pid = word()?.parse().ok()?;
            let ppid = word()?.parse().ok()?;
            let rss_gb = kib_to_gb(word()?.parse().ok()?);
            let mut start_time = String::new();
            for _ in 0..5 {
                if !start_time.is_empty() {
                    start_time.push(' ');
                }
                start_time.push_str(word()?);
            }
            let comm = rest.rsplit('/').next()?.trim();
            if comm.is_empty() {
                return None;
            }
            let comm = comm
                .chars()
                .take(64)
                .map(|c| if c.is_control() || c == '\\' { '_' } else { c })
                .collect();
            Some((
                pid,
                Process {
                    pid,
                    ppid,
                    comm,
                    start_time,
                    rss_gb,
                },
            ))
        })
        .collect()
}

fn local_ps(short_comm: bool) -> Option<Processes> {
    let mut cmd = std::process::Command::new("/bin/ps");
    if cfg!(target_os = "macos") && short_comm {
        cmd.arg("-c");
    }
    let out = cmd
        .env("LC_ALL", "C")
        .env("TZ", "UTC")
        .args(["-A", "-o", PS_FIELDS])
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| parse_processes(&String::from_utf8_lossy(&out.stdout)))
}

fn within_tree<'a>(mut p: &'a Process, root: u32, all: &'a Processes) -> bool {
    for _ in 0..128 {
        if p.pid == root {
            return true;
        }
        if p.ppid <= 1 {
            break;
        }
        let Some(parent) = all.get(&p.ppid) else {
            break;
        };
        p = parent;
    }
    false
}

#[cfg(target_os = "macos")]
fn credited_gb(p: &Process) -> f64 {
    let mut usage: libc::rusage_info_v0 = unsafe { std::mem::zeroed() };
    let result = unsafe {
        libc::proc_pid_rusage(
            p.pid as i32,
            libc::RUSAGE_INFO_V0,
            (&mut usage as *mut libc::rusage_info_v0).cast(),
        )
    };
    if result != 0 {
        return 0.0;
    }
    // The footprint includes unified-memory allocations (such as Metal buffers) absent from RSS.
    bytes_to_gb(usage.ri_phys_footprint)
}

#[cfg(not(target_os = "macos"))]
fn credited_gb(p: &Process) -> f64 {
    fs::read_to_string(format!("/proc/{}/smaps_rollup", p.pid))
        .ok()
        .and_then(|s| number(&s, "Pss_Anon:"))
        .map_or(0.0, kib_to_gb)
}

#[derive(Serialize)]
struct Tree<'a> {
    root: &'a Process,
    rss_gb: f64,
    largest: Vec<&'a Process>,
}

fn top_trees(all: &Processes) -> Vec<Tree<'_>> {
    let mut grouped: HashMap<u32, Tree<'_>> = HashMap::new();
    for p in all.values() {
        let mut root = p;
        for _ in 0..128 {
            if root.ppid <= 1 {
                break;
            }
            let Some(parent) = all.get(&root.ppid) else {
                break;
            };
            root = parent;
        }
        let tree = grouped.entry(root.pid).or_insert_with(|| Tree {
            root,
            rss_gb: 0.0,
            largest: Vec::new(),
        });
        tree.rss_gb += p.rss_gb;
        let i = tree.largest.partition_point(|q| q.rss_gb >= p.rss_gb);
        if i < MAX_MEMBERS {
            if tree.largest.len() == MAX_MEMBERS {
                tree.largest.pop();
            }
            tree.largest.insert(i, p);
        }
    }
    let mut trees: Vec<_> = grouped.into_values().collect();
    trees.sort_unstable_by(|a, b| {
        b.rss_gb
            .total_cmp(&a.rss_gb)
            .then_with(|| a.root.pid.cmp(&b.root.pid))
    });
    trees.truncate(MAX_TREES);
    trees
}

pub(crate) fn locked_file(path: &Path, nonblocking: bool, mode: u32) -> io::Result<File> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .custom_flags(libc::O_NOFOLLOW)
        .mode(mode)
        .open(path)?;
    let flags = libc::LOCK_EX | if nonblocking { libc::LOCK_NB } else { 0 };
    loop {
        if unsafe { libc::flock(file.as_raw_fd(), flags) } == 0 {
            return Ok(file);
        }
        let error = io::Error::last_os_error();
        if error.kind() != io::ErrorKind::Interrupted {
            return Err(error);
        }
    }
}

fn append_receipt(dir: &Path, mut row: Vec<u8>, limit: u64) -> io::Result<()> {
    row.push(b'\n');
    if row.len() as u64 > limit {
        return Err(io::Error::other("memory receipt exceeds log cap"));
    }
    fs::create_dir_all(dir)?;
    let _lock = locked_file(&dir.join(".memory-incidents.lock"), false, 0o600)?;
    let path = dir.join("memory-incidents.jsonl");
    if path
        .symlink_metadata()
        .is_ok_and(|m| m.len().saturating_add(row.len() as u64) > limit)
    {
        fs::rename(&path, dir.join("memory-incidents.jsonl.1"))?;
    }
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .custom_flags(libc::O_NOFOLLOW)
        .mode(0o600)
        .open(path)?;
    file.write_all(&row)?;
    file.sync_data()
}

async fn record(
    cfg: &KeelConfig,
    node: &NodeConfig,
    guard: &Guard,
    reason: Hold,
    floor: f64,
) -> Result<(), String> {
    let all = if node.is_remote() {
        let cmd = format!("LC_ALL=C TZ=UTC /bin/ps -A -o {PS_FIELDS}");
        remote(node, &cmd).await.map(|s| parse_processes(&s))
    } else {
        local_ps(true)
    }
    .unwrap_or_default();
    let mut leases = Vec::new();
    let mut ids = HashSet::new();
    for n in host_nodes(cfg, node) {
        for e in
            read_reservation_entries(cfg.effective_lock_dir(), &n.lock_target).unwrap_or_default()
        {
            if leases.len() >= MAX_LEASES {
                break;
            }
            if is_valid_lease_id(&e.lease_id)
                && ids.insert(e.lease_id.clone())
                && crate::queue::reservation_alive(&e)
            {
                leases.push(e.lease_id);
            }
        }
    }
    write_receipt(
        node.memory_log_dir.as_deref().unwrap_or(&cfg.state_dir),
        &node.lock_target,
        guard,
        reason,
        floor,
        &all,
        &leases,
    )
}

fn write_receipt(
    dir: &Path,
    host: &str,
    guard: &Guard,
    reason: Hold,
    floor: f64,
    all: &Processes,
    leases: &[String],
) -> Result<(), String> {
    let row = serde_json::to_vec(&serde_json::json!({"host": host, "reason": reason,
        "floor_gb": floor, "samples": guard.samples, "process_trees": top_trees(all), "lease_ids": leases})).map_err(|e| e.to_string())?;
    append_receipt(dir, row, LOG_CAP).map_err(|e| e.to_string())
}

pub(crate) async fn monitor(cfg: &KeelConfig, node: &NodeConfig) -> Result<(), String> {
    ensure_state_dir(&cfg.state_dir, cfg.lock_group.as_deref())?;
    let path = host_sample_path(cfg, node);
    let lock_path = path.with_extension("lock");
    let interval = Duration::from_secs(SAMPLE_SECS as u64);
    // Stay on standby until the current sampler exits or the collector cancels this task.
    let _lock = loop {
        match locked_file(&lock_path, true, 0o644) {
            Ok(f) => break f,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => tokio::time::sleep(interval).await,
            Err(e) => return Err(e.to_string()),
        }
    };
    let mut guard = load(&path).unwrap_or_default();
    let mut ticker = tokio::time::interval(interval);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    loop {
        ticker.tick().await;
        let next = sample(cfg, node, now()).await;
        let direct = match pending_signal(cfg, node, &guard) {
            Ok(Some(signal)) => guard.accept_signal(signal),
            Ok(None) => None,
            Err(_) => {
                guard.missing();
                if let Err(e) = save(&path, &guard) {
                    eprintln!("[keel memory] could not publish sample: {e}");
                }
                continue;
            }
        };
        let receipt = if let Some((s, scoped)) = next {
            guard.scoped_anon_gb = scoped;
            let floor = host_floor(cfg, node, s.total_gb);
            let cooldown = host_nodes(cfg, node)
                .map(NodeConfig::memory_cooldown)
                .max()
                .unwrap_or_default();
            guard
                .observe(s, floor, cooldown)
                .or(direct)
                .map(|r| (r, floor))
        } else {
            guard.missing();
            direct.and_then(|reason| {
                guard
                    .samples
                    .back()
                    .map(|s| (reason, node.memory_floor(s.total_gb)))
            })
        };
        if let Err(e) = save(&path, &guard) {
            eprintln!("[keel memory] could not publish sample: {e}");
        }
        if let Some((reason, floor)) = receipt {
            match record(cfg, node, &guard, reason, floor).await {
                Ok(()) => {
                    guard.reported = guard.hold.is_some();
                    if let Err(e) = save(&path, &guard) {
                        eprintln!("[keel memory] could not publish incident latch: {e}");
                    }
                }
                Err(_) => eprintln!("[keel memory] could not write incident receipt"),
            }
        }
    }
}

#[cfg(test)]
#[path = "memory_tests.rs"]
mod tests;
