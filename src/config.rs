use crate::sha256_hex;
use crate::thermal::ThermalConfig;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::str::FromStr;

/// Priority class ordered from highest (`P0`) to lowest (`P2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Priority {
    P0 = 0,
    P1 = 1,
    P2 = 2,
}

impl Priority {
    pub fn as_str(self) -> &'static str {
        match self {
            Priority::P0 => "P0",
            Priority::P1 => "P1",
            Priority::P2 => "P2",
        }
    }

    pub fn as_lower(self) -> &'static str {
        match self {
            Priority::P0 => "p0",
            Priority::P1 => "p1",
            Priority::P2 => "p2",
        }
    }
}

impl fmt::Display for Priority {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(self.as_str())
    }
}

impl FromStr for Priority {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "p0" | "0" | "interactive" => Ok(Priority::P0),
            "p1" | "1" | "agent" => Ok(Priority::P1),
            "p2" | "2" | "batch" => Ok(Priority::P2),
            other => Err(format!(
                "invalid priority '{other}' (expected p0, p1, or p2)"
            )),
        }
    }
}

/// Strip control characters and bound label length for safe metadata logging.
pub fn sanitize_label(raw: &str) -> String {
    raw.trim()
        .chars()
        .filter(|c| c.is_ascii_graphic() || *c == ' ')
        .take(48)
        .collect::<String>()
        .trim()
        .to_string()
}

/// Mask any caller label matching a configured private pattern so sensitive details never appear in logs/stats.
pub fn mask_caller_label(raw: &str, private_patterns: &[String]) -> (String, bool) {
    let trimmed = sanitize_label(raw);
    let low = trimmed.to_ascii_lowercase();
    for pat in private_patterns {
        let p = pat.trim().to_ascii_lowercase();
        if !p.is_empty() && low.contains(&p) {
            return (format!("{p} (private)"), true);
        }
    }
    if trimmed.is_empty() {
        ("unknown".to_string(), false)
    } else {
        (trimmed, false)
    }
}

/// Strict owner token sanitizer for wakeup notifications (blocks prompt and flag injection).
pub fn sanitize_notify_token(raw: &str, private_patterns: &[String]) -> String {
    let (masked, is_private) = mask_caller_label(raw, private_patterns);
    if is_private {
        return masked;
    }
    let clean: String = masked
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-' | '/'))
        .take(48)
        .collect();
    if clean.is_empty() || clean.starts_with('-') {
        "agent".to_string()
    } else {
        clean
    }
}

/// Strict target name validator (prevents path traversal, flag injection, and shell metacharacters).
pub fn is_safe_target_token(target: &str) -> bool {
    let b = target.as_bytes();
    (1..=64).contains(&b.len())
        && b[0].is_ascii_alphanumeric()
        && b.iter()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, b'-' | b'_'))
}

/// `--node` values that let Keel place the job on any one qualifying node.
pub fn is_auto_node(raw: &str) -> bool {
    matches!(raw.trim().to_ascii_lowercase().as_str(), "auto" | "any")
}

/// Default VRAM threshold (in MiB) above which an unleased Linux NVIDIA GPU is flagged as
/// externally busy even when `nvidia-smi --query-compute-apps` hides another user's PIDs.
pub const DEFAULT_EXTERNAL_GPU_MEM_MB: u64 = 2000;

pub fn is_safe_ssh_host_token(host: &str) -> bool {
    let b = host.as_bytes();
    !b.is_empty()
        && b.len() <= 64
        && b[0].is_ascii_alphanumeric()
        && b.iter()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'-'))
}

/// Strict NVIDIA GPU selector validator for `nvidia-smi -i` (numeric index or PCI bus ID like `00000000:01:00.0`).
pub fn is_safe_gpu_selector(sel: &str) -> bool {
    let b = sel.as_bytes();
    (1..=32).contains(&b.len())
        && b[0].is_ascii_hexdigit()
        && b.iter()
            .all(|c| c.is_ascii_hexdigit() || matches!(c, b':' | b'.'))
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CallerIdentity {
    pub label: String,
    pub priority: Priority,
    pub suppress_size_log: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CallerRule {
    pub label: String,
    pub priority: Priority,
    /// Only rules with `may_escalate = true` may promote priority via X-Keel-Priority / X-Fleet-Priority.
    pub may_escalate: bool,
    pub suppress_size_log: bool,
}

impl Default for CallerRule {
    fn default() -> Self {
        Self {
            label: "unknown".into(),
            priority: Priority::P2,
            may_escalate: false,
            suppress_size_log: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ListenerConfig {
    pub bind: String,
    pub default_priority: Priority,
    pub force_priority: Option<Priority>,
    pub default_label: Option<String>,
    pub ip_rules: HashMap<String, CallerRule>,
}

impl Default for ListenerConfig {
    fn default() -> Self {
        Self {
            bind: "127.0.0.1:8888".into(),
            default_priority: Priority::P1,
            force_priority: None,
            default_label: None,
            ip_rules: HashMap::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PerPriority<T> {
    pub p0: T,
    pub p1: T,
    pub p2: T,
}

impl<T: Copy> PerPriority<T> {
    pub fn for_priority(&self, p: Priority) -> T {
        match p {
            Priority::P0 => self.p0,
            Priority::P1 => self.p1,
            Priority::P2 => self.p2,
        }
    }
}

pub type QueueCaps = PerPriority<usize>;
pub type TimeoutSecs = PerPriority<u64>;
pub type RetryAfterSecs = PerPriority<u64>;

impl Default for QueueCaps {
    fn default() -> Self {
        Self {
            p0: 4,
            p1: 8,
            p2: 32,
        }
    }
}

impl Default for TimeoutSecs {
    fn default() -> Self {
        Self {
            p0: 30,
            p1: 120,
            p2: 900,
        }
    }
}

fn default_retry_after() -> RetryAfterSecs {
    RetryAfterSecs {
        p0: 5,
        p1: 30,
        p2: 60,
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GatewayConfig {
    pub name: String,
    pub upstream: String,
    pub listeners: Vec<ListenerConfig>,
    pub max_in_flight: usize,
    pub p0_reserved_lanes: usize,
    pub p1_max_lanes: usize,
    pub p2_day_max_lanes: usize,
    pub p2_night_max_lanes: usize,
    pub night_start_hour: u32,
    pub night_end_hour: u32,
    pub tz_offset_hours: i32,
    pub p0_idle_burst_secs: u64,
    pub large_prefill_bytes: u64,
    pub max_concurrent_large_prefills: usize,
    pub treat_chunked_as_large: bool,
    pub connect_timeout_secs: u64,
    pub header_read_timeout_secs: u64,
    pub upstream_header_timeout_secs: u64,
    pub upstream_idle_timeout_secs: u64,
    pub max_connections: usize,
    pub max_tracked_callers: usize,
    pub stats_allowed_ips: Vec<String>,
    pub private_caller_patterns: Vec<String>,
    pub queue_caps: QueueCaps,
    pub wait_timeouts_secs: TimeoutSecs,
    pub retry_after_secs: RetryAfterSecs,
    pub ip_rules: HashMap<String, CallerRule>,
    pub api_key_hashes: HashMap<String, CallerRule>,
    #[serde(skip_serializing)]
    pub api_keys: HashMap<String, CallerRule>,
}

impl fmt::Debug for GatewayConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GatewayConfig")
            .field("name", &self.name)
            .field("upstream", &self.upstream)
            .field("max_in_flight", &self.max_in_flight)
            .field("p0_reserved_lanes", &self.p0_reserved_lanes)
            .field("api_key_hashes_count", &self.api_key_hashes.len())
            .field("api_keys_redacted", &self.api_keys.len())
            .finish()
    }
}

impl Default for GatewayConfig {
    fn default() -> Self {
        Self {
            name: "keel-gateway".into(),
            upstream: "http://127.0.0.1:8080".into(),
            listeners: vec![ListenerConfig::default()],
            max_in_flight: 4,
            p0_reserved_lanes: 1,
            p1_max_lanes: 2,
            p2_day_max_lanes: 2,
            p2_night_max_lanes: 3,
            night_start_hour: 1,
            night_end_hour: 7,
            tz_offset_hours: 0,
            p0_idle_burst_secs: 1200,
            large_prefill_bytes: 114_688,
            max_concurrent_large_prefills: 2,
            treat_chunked_as_large: true,
            connect_timeout_secs: 3,
            header_read_timeout_secs: 15,
            upstream_header_timeout_secs: 600,
            upstream_idle_timeout_secs: 120,
            max_connections: 256,
            max_tracked_callers: 64,
            stats_allowed_ips: vec!["127.0.0.1".into(), "::1".into()],
            private_caller_patterns: Vec::new(),
            queue_caps: QueueCaps::default(),
            wait_timeouts_secs: TimeoutSecs::default(),
            retry_after_secs: default_retry_after(),
            ip_rules: HashMap::new(),
            api_key_hashes: HashMap::new(),
            api_keys: HashMap::new(),
        }
    }
}

impl GatewayConfig {
    pub fn normalize_secrets(&mut self) {
        for (plain, rule) in std::mem::take(&mut self.api_keys) {
            self.api_key_hashes
                .entry(sha256_hex(plain.as_bytes()))
                .or_insert(rule);
        }
    }

    pub fn lookup_bearer_rule(&self, auth_header: Option<&str>) -> Option<&CallerRule> {
        let hdr = auth_header?;
        let token = hdr
            .strip_prefix("Bearer ")
            .or_else(|| hdr.strip_prefix("bearer "))
            .unwrap_or(hdr)
            .trim();
        if token.is_empty() {
            return None;
        }
        self.api_key_hashes
            .get(&sha256_hex(token.as_bytes()))
            .or_else(|| self.api_keys.get(token))
    }

    pub fn is_stats_allowed(&self, peer_ip: IpAddr) -> bool {
        if self.stats_allowed_ips.is_empty() {
            return true;
        }
        let ip_str = peer_ip.to_canonical().to_string();
        self.stats_allowed_ips.iter().any(|a| a == &ip_str)
    }

    /// Resolve caller identity and priority strictly from connection metadata and headers.
    pub fn resolve_caller(
        &self,
        peer_ip: IpAddr,
        listener: &ListenerConfig,
        auth_header: Option<&str>,
        x_caller: Option<&str>,
        x_priority: Option<&str>,
    ) -> CallerIdentity {
        let ip_str = peer_ip.to_canonical().to_string();
        let key_rule = self.lookup_bearer_rule(auth_header);
        let listener_rule = listener.ip_rules.get(&ip_str);
        let global_rule = self.ip_rules.get(&ip_str);

        if let Some(forced) = listener.force_priority {
            let raw_label = if let Some(r) = key_rule.or(listener_rule) {
                r.label.clone()
            } else if let Some(r) = global_rule {
                x_caller
                    .map(sanitize_label)
                    .filter(|s| !s.is_empty())
                    .or_else(|| listener.default_label.clone())
                    .unwrap_or_else(|| r.label.clone())
            } else {
                listener
                    .default_label
                    .clone()
                    .unwrap_or_else(|| "batch".into())
            };
            let (label, is_private) = mask_caller_label(&raw_label, &self.private_caller_patterns);
            let suppress = key_rule
                .or(listener_rule)
                .or(global_rule)
                .is_some_and(|r| r.suppress_size_log);
            return CallerIdentity {
                label,
                priority: forced,
                suppress_size_log: suppress || is_private,
            };
        }

        let matched = key_rule.or(listener_rule).or(global_rule);
        let (mut raw_label, mut priority, may_escalate, suppress, identified) = match matched {
            Some(r) => (
                r.label.clone(),
                r.priority,
                r.may_escalate,
                r.suppress_size_log,
                true,
            ),
            None => (
                listener
                    .default_label
                    .clone()
                    .unwrap_or_else(|| "unknown".into()),
                listener.default_priority,
                false,
                false,
                false,
            ),
        };

        if identified {
            if let Some(hdr) = x_caller.map(sanitize_label).filter(|s| !s.is_empty()) {
                raw_label = hdr;
            }
        }
        if let Some(req_p) = x_priority.and_then(|s| Priority::from_str(s).ok()) {
            if req_p > priority || may_escalate {
                priority = req_p;
            }
        }
        let (label, is_private) = mask_caller_label(&raw_label, &self.private_caller_patterns);
        CallerIdentity {
            label,
            priority,
            suppress_size_log: suppress || is_private,
        }
    }
}

/// Model-agnostic Prometheus metric key lists (configured in `keel.toml`, zero engine hardcoding).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct MetricKeyConfig {
    pub requests_running: Vec<String>,
    pub requests_waiting: Vec<String>,
    pub prompt_tokens_total: Vec<String>,
    pub cached_tokens_total: Vec<String>,
    pub generation_tokens_total: Vec<String>,
}

impl Default for MetricKeyConfig {
    fn default() -> Self {
        Self {
            requests_running: vec!["requests_running".into(), "num_requests_running".into()],
            requests_waiting: vec!["requests_waiting".into(), "num_requests_waiting".into()],
            prompt_tokens_total: vec!["prompt_tokens_total".into()],
            cached_tokens_total: vec!["prompt_tokens_cached_total".into()],
            generation_tokens_total: vec!["generation_tokens_total".into()],
        }
    }
}

/// Hardware / OS probe flavor for a node (`auto` detects local OS or defaults to `linux-nvidia` over SSH).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum NodeKind {
    #[default]
    Auto,
    Macos,
    LinuxNvidia,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct NodeConfig {
    pub name: String,
    pub lock_target: String,
    pub short_name: Option<String>,
    pub aliases: Vec<String>,
    pub kind: NodeKind,
    pub role: String,
    pub ssh_host: Option<String>,
    pub via_ssh_host: Option<String>,
    pub peer_alias: Option<String>,
    /// Optional NVIDIA GPU index (`0`, `1`, ...) passed to `nvidia-smi -i` for per-GPU telemetry and preflight.
    pub gpu_index: Option<u32>,
    /// Optional PCI bus ID (e.g. `00000000:01:00.0`) passed to `nvidia-smi -i` when `gpu_index` is unset.
    pub gpu_pci_bus_id: Option<String>,
    /// VRAM usage threshold in MiB above which an unleased Linux NVIDIA GPU is flagged as externally busy
    /// even when `--query-compute-apps` hides another user's PIDs. Defaults to 2000 MiB; set `0` to disable.
    pub external_gpu_mem_mb: Option<u64>,
    pub ram_total_gb: Option<f64>,
    pub ram_safety_margin_gb: f64,
    /// Portability default is 28% of detected RAM; a GB override takes precedence.
    pub min_free_ram_pct: Option<f64>,
    pub min_free_ram_gb: Option<f64>,
    pub memory_cooldown_secs: Option<u64>,
    pub memory_log_dir: Option<PathBuf>,
    /// Upper limit on the cores Keel counts on this host (default: all it detects).
    pub cpu_cores: Option<u32>,
    /// Cores kept free of `--cpu` leases: 10% of the host by default, at least two; a core count
    /// takes precedence.
    pub min_free_cpu_pct: Option<f64>,
    pub min_free_cpu_cores: Option<u32>,
    pub gpu_wired_limit_gb: Option<f64>,
    pub resident_baseline_gb: f64,
    pub pause_window_file: Option<String>,
    pub pause_window_ssh_host: Option<String>,
}

pub(crate) const DEFAULT_FREE_RAM_PCT: u8 = 28;
const DEFAULT_FREE_CPU_PCT: f64 = 10.0;
/// Ten percent of a small host is less than one busy desktop app.
const DEFAULT_FREE_CPU_CORES: u32 = 2;

impl NodeConfig {
    pub(crate) fn memory_floor(&self, total_gb: f64) -> f64 {
        self.min_free_ram_gb.unwrap_or_else(|| {
            total_gb
                * self
                    .min_free_ram_pct
                    .unwrap_or(f64::from(DEFAULT_FREE_RAM_PCT))
                / 100.0
        })
    }

    pub(crate) fn cpu_reserve(&self, cores: u32) -> u32 {
        let share = |pct: f64| (f64::from(cores) * pct / 100.0).ceil() as u32;
        self.min_free_cpu_cores
            .or(self.min_free_cpu_pct.map(share))
            .unwrap_or_else(|| share(DEFAULT_FREE_CPU_PCT).max(DEFAULT_FREE_CPU_CORES))
    }

    pub(crate) fn memory_cooldown(&self) -> u64 {
        self.memory_cooldown_secs.unwrap_or(60)
    }

    /// Resolve concrete OS/GPU probe type (`macos` or `linux-nvidia`).
    pub fn effective_kind(&self) -> NodeKind {
        match self.kind {
            NodeKind::Macos => NodeKind::Macos,
            NodeKind::LinuxNvidia => NodeKind::LinuxNvidia,
            NodeKind::Auto => {
                if self.ssh_host.is_some() {
                    NodeKind::LinuxNvidia
                } else if cfg!(target_os = "macos") {
                    NodeKind::Macos
                } else {
                    NodeKind::LinuxNvidia
                }
            }
        }
    }

    pub fn display_short_name(&self) -> &str {
        self.short_name
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.name)
    }

    pub fn is_remote(&self) -> bool {
        self.ssh_host.is_some()
    }

    /// Validated `nvidia-smi -i` selector (`gpu_index` takes precedence over `gpu_pci_bus_id`).
    pub fn gpu_selector(&self) -> Option<String> {
        if let Some(idx) = self.gpu_index {
            return Some(idx.to_string());
        }
        self.gpu_pci_bus_id
            .as_deref()
            .map(str::trim)
            .filter(|s| is_safe_gpu_selector(s))
            .map(str::to_string)
    }

    /// Effective cross-user VRAM busy threshold in MiB (`0` disables VRAM-threshold detection).
    pub fn effective_external_gpu_mem_mb(&self) -> u64 {
        self.external_gpu_mem_mb
            .unwrap_or(DEFAULT_EXTERNAL_GPU_MEM_MB)
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ServiceConfig {
    pub name: String,
    pub node: String,
    pub nodes: Vec<String>,
    pub via_ssh_host: Option<String>,
    pub port: u16,
    pub health_url: String,
    pub models_url: Option<String>,
    pub metrics_url: Option<String>,
    pub gateway_stats_url: Option<String>,
    pub resident_process_match: Vec<String>,
    pub pause_window_file: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct GuestConfig {
    /// Configured `lock_target` name of the Linux GPU node polled by `keel guest bridge`.
    pub target: Option<String>,
    /// Owner label recorded on guest leases (default: `"guest"`).
    pub owner: Option<String>,
    /// Dedicated restricted SSH user on the Linux guest host (default: `"keel-guest"`).
    pub ssh_user: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct KeelConfig {
    #[serde(alias = "fleet_dir")]
    pub state_dir: PathBuf,
    #[serde(alias = "gpu_lock_root")]
    pub lock_dir: PathBuf,
    pub legacy_lock_dir: Option<PathBuf>,
    pub lock_group: Option<String>,
    pub status_card_path: Option<PathBuf>,
    #[serde(alias = "allowed_notify_targets")]
    pub notify_targets: Vec<String>,
    pub notify_command: Vec<String>,
    /// Environment variables removed before running `notify_command`, so a notice is never
    /// attributed to (and refused as a self-send from) the session that submitted the job.
    pub notify_clear_env: Vec<String>,
    /// Environment variable names saved with a durable `keel enqueue` job and restored when
    /// `keel daemon` restarts its waiter. Only these names are ever written to disk.
    pub job_env_keep: Vec<String>,
    /// Optional display name for the pause window on the web console.
    pub pause_window_label: Option<String>,
    pub private_caller_patterns: Vec<String>,
    pub gpu_process_hints: Vec<String>,
    /// Optional default VRAM threshold (in MiB) propagated to nodes that do not set `external_gpu_mem_mb`.
    pub external_gpu_mem_mb: Option<u64>,
    pub metric_keys: MetricKeyConfig,
    pub groups: HashMap<String, Vec<String>>,
    pub nodes: Vec<NodeConfig>,
    pub services: Vec<ServiceConfig>,
    pub gateway: GatewayConfig,
    /// GPU temperature guard (`[thermal]`); off unless `warn_c` or `hold_c` is set.
    pub thermal: ThermalConfig,
    /// Optional restricted guest bridge configuration (`[guest]`).
    pub guest: GuestConfig,
}

fn home_dir() -> Option<PathBuf> {
    // On Unix this consults the password database when HOME is unset.
    std::env::home_dir().filter(|p| p.is_absolute())
}

fn expand_home(path: &mut PathBuf) -> Result<(), String> {
    if let Ok(rest) = path.strip_prefix("~") {
        *path = home_dir()
            .ok_or("cannot expand '~' without a home directory")?
            .join(rest);
    }
    Ok(())
}

pub(crate) fn explicit_config_path(path: Option<&Path>) -> Result<Option<PathBuf>, String> {
    let mut path = path.map(PathBuf::from).or_else(|| {
        std::env::var_os("KEEL_CONFIG")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    });
    if let Some(p) = &mut path {
        expand_home(p)?;
    }
    Ok(path)
}

fn default_state_dir() -> PathBuf {
    if let Some(p) = std::env::var_os("KEEL_STATE_DIR").or_else(|| std::env::var_os("FLEET_DIR")) {
        return PathBuf::from(p);
    }
    if let Some(xdg) = std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(xdg).join("keel");
    }
    home_dir()
        .map(|h| h.join(".local/share/keel"))
        .unwrap_or_default() // No home: skip discovery here and require an explicit absolute path.
}

fn default_lock_dir() -> PathBuf {
    if let Some(p) = std::env::var_os("KEEL_LOCK_DIR").or_else(|| std::env::var_os("GPU_LOCK_ROOT"))
    {
        return PathBuf::from(p);
    }
    default_state_dir().join("locks")
}

fn default_status_card_path() -> Option<PathBuf> {
    std::env::var_os("KEEL_STATUS_CARD")
        .or_else(|| std::env::var_os("FLEET_STATUS_CARD"))
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

fn default_notify_clear_env() -> Vec<String> {
    Vec::new()
}

fn default_job_env_keep() -> Vec<String> {
    [
        "PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LC_ALL", "TMPDIR",
    ]
    .map(String::from)
    .to_vec()
}

pub fn default_nodes() -> Vec<NodeConfig> {
    vec![NodeConfig {
        name: "local".into(),
        lock_target: "local".into(),
        kind: NodeKind::Auto,
        role: "Local Machine".into(),
        ..NodeConfig::default()
    }]
}

impl Default for KeelConfig {
    fn default() -> Self {
        Self {
            state_dir: default_state_dir(),
            lock_dir: default_lock_dir(),
            legacy_lock_dir: None,
            lock_group: None,
            status_card_path: default_status_card_path(),
            notify_targets: Vec::new(),
            notify_command: Vec::new(),
            notify_clear_env: default_notify_clear_env(),
            job_env_keep: default_job_env_keep(),
            pause_window_label: None,
            private_caller_patterns: Vec::new(),
            gpu_process_hints: Vec::new(),
            external_gpu_mem_mb: None,
            metric_keys: MetricKeyConfig::default(),
            groups: HashMap::new(),
            nodes: default_nodes(),
            services: Vec::new(),
            gateway: GatewayConfig::default(),
            thermal: ThermalConfig::default(),
            guest: GuestConfig::default(),
        }
    }
}

impl KeelConfig {
    /// Load TOML configuration (explicit `--config`, `KEEL_CONFIG`, XDG/home `keel.toml`, or defaults).
    pub fn load_or_default(path: Option<&Path>) -> Result<Self, String> {
        let discovered = if let Some(p) = explicit_config_path(path)? {
            Some(p)
        } else {
            let mut candidates = Vec::new();
            if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
                candidates.push(PathBuf::from(xdg).join("keel/keel.toml"));
            }
            if let Some(h) = home_dir() {
                candidates.push(h.join(".config/keel/keel.toml"));
            }
            let st = default_state_dir();
            candidates.push(st.join("keel.toml"));
            candidates.push(st.join("fleet.toml"));
            if let Some(h) = home_dir() {
                candidates.push(h.join(".config/fleet/fleet.toml"));
            }
            for candidate in &mut candidates {
                expand_home(candidate)?;
            }
            candidates
                .into_iter()
                .find(|p| p.is_absolute() && p.is_file())
        };

        let mut cfg = if let Some(p) = discovered {
            let raw = std::fs::read_to_string(&p)
                .map_err(|e| format!("failed reading config {}: {e}", p.display()))?;
            toml::from_str::<KeelConfig>(&raw)
                .map_err(|e| format!("invalid TOML config {}: {e}", p.display()))?
        } else {
            Self::default()
        };
        cfg.normalize()?;
        Ok(cfg)
    }

    /// Normalize defaults, validate target names, and merge shared settings.
    pub fn normalize(&mut self) -> Result<(), String> {
        for path in [&mut self.state_dir, &mut self.lock_dir]
            .into_iter()
            .chain(&mut self.legacy_lock_dir)
            .chain(&mut self.status_card_path)
            .chain(
                self.nodes
                    .iter_mut()
                    .filter_map(|n| n.memory_log_dir.as_mut()),
            )
        {
            expand_home(path)?;
            if !path.is_absolute() {
                return Err(format!(
                    "path '{}' must be absolute or start with '~/'",
                    path.display()
                ));
            }
        }
        if self.nodes.is_empty() {
            self.nodes = default_nodes();
        }
        for n in &mut self.nodes {
            if n.lock_target.is_empty() {
                n.lock_target = n.name.to_ascii_lowercase();
            }
            if !is_safe_target_token(&n.lock_target) {
                return Err(format!(
                    "invalid node lock_target '{}' (use lowercase letters, digits, '-' or '_')",
                    n.lock_target
                ));
            }
            if let Some(bus) = n.gpu_pci_bus_id.as_deref().map(str::trim) {
                if !bus.is_empty() && !is_safe_gpu_selector(bus) {
                    return Err(format!(
                        "invalid gpu_pci_bus_id '{}' on node '{}' (use hex digits, ':' or '.')",
                        bus, n.name
                    ));
                }
            }
            if n.external_gpu_mem_mb.is_none() {
                n.external_gpu_mem_mb = self.external_gpu_mem_mb;
            }
            if n.ram_total_gb.is_some_and(|v| !v.is_finite() || v <= 0.0)
                || n.gpu_wired_limit_gb
                    .is_some_and(|v| !v.is_finite() || v < 0.0)
                || !n.resident_baseline_gb.is_finite()
                || n.resident_baseline_gb < 0.0
            {
                return Err(format!("invalid RAM limits on node '{}'", n.name));
            }
            if n.min_free_ram_pct
                .is_some_and(|v| !(0.0..=100.0).contains(&v))
                || n.min_free_ram_gb.is_some_and(|v| !v.is_finite() || v < 0.0)
            {
                return Err(format!(
                    "invalid memory headroom floor on node '{}'",
                    n.name
                ));
            }
        }
        if let Some(n) = self.nodes.iter().find(|n| {
            n.cpu_cores == Some(0)
                || n.min_free_cpu_pct
                    .is_some_and(|v| !(0.0..=100.0).contains(&v))
        }) {
            return Err(format!("invalid CPU limits on node '{}'", n.name));
        }
        let node_names: Vec<&str> = self.nodes.iter().map(|n| n.name.as_str()).collect();
        self.thermal.validate(&node_names)?;
        for pat in &self.private_caller_patterns {
            if !self
                .gateway
                .private_caller_patterns
                .iter()
                .any(|p| p.eq_ignore_ascii_case(pat))
            {
                self.gateway.private_caller_patterns.push(pat.clone());
            }
        }
        for pat in &self.gateway.private_caller_patterns {
            if !self
                .private_caller_patterns
                .iter()
                .any(|p| p.eq_ignore_ascii_case(pat))
            {
                self.private_caller_patterns.push(pat.clone());
            }
        }
        self.gateway.normalize_secrets();
        Ok(())
    }

    pub fn effective_lock_dir(&self) -> &Path {
        self.legacy_lock_dir.as_deref().unwrap_or(&self.lock_dir)
    }

    pub fn state_json_path(&self) -> PathBuf {
        self.state_dir.join("state.json")
    }

    pub fn db_path(&self) -> PathBuf {
        let keel_db = self.state_dir.join("keel.db");
        if keel_db.exists() {
            return keel_db;
        }
        let legacy_db = self.state_dir.join("fleet.db");
        if legacy_db.exists() {
            return legacy_db;
        }
        keel_db
    }

    pub fn dashboard_html_path(&self) -> PathBuf {
        self.state_dir.join("dashboard.html")
    }

    pub fn node_by_lock_target(&self, target: &str) -> Option<&NodeConfig> {
        self.nodes
            .iter()
            .find(|n| n.lock_target == target)
            .or_else(|| {
                self.nodes.iter().find(|n| {
                    n.name == target || n.aliases.iter().any(|a| a.eq_ignore_ascii_case(target))
                })
            })
    }

    pub fn known_lock_targets(&self) -> Vec<String> {
        let mut out: Vec<String> = self.nodes.iter().map(|n| n.lock_target.clone()).collect();
        out.sort();
        out.dedup();
        out
    }

    /// Resolve `--node`/`--gang` into lock targets and whether Keel runs the job on just one of
    /// them. `--node auto` (or `any`) offers every configured node, narrowed to `kind` when given
    /// and to SSH-reachable nodes for `--remote`; `any_of` offers an explicit target list instead.
    pub fn resolve_placement(
        &self,
        node: Option<&str>,
        gang: Option<&str>,
        kind: Option<&str>,
        remote: bool,
        any_of: bool,
    ) -> Result<(Vec<String>, bool), String> {
        // A configured node, alias, or group named `auto`/`any` keeps its explicit meaning.
        let auto = !any_of
            && node
                .is_some_and(|n| is_auto_node(n) && self.resolve_targets(Some(n), None).is_err());
        if !auto && !any_of {
            if kind.is_some() {
                return Err("--kind only applies to --node auto".into());
            }
            return Ok((self.resolve_targets(node, gang)?, false));
        }
        let kind = match kind.map(|k| k.trim().to_ascii_lowercase()).as_deref() {
            None => None,
            Some("macos") => Some(NodeKind::Macos),
            Some("linux-nvidia") => Some(NodeKind::LinuxNvidia),
            Some(other) => {
                return Err(format!(
                    "invalid --kind '{other}' (use macos or linux-nvidia)"
                ))
            }
        };
        let offered = match (auto, gang) {
            (true, Some(_)) => return Err("specify either --node or --gang, not both".into()),
            (true, None) => None,
            // A detached auto waiter replays canonical targets, not a new group or alias.
            (false, None) if any_of => Some(
                node.unwrap_or_default()
                    .split(',')
                    .map(str::to_owned)
                    .collect(),
            ),
            (false, _) => Some(self.resolve_targets(node, gang)?),
        };
        let mut out: Vec<String> = Vec::new();
        for n in &self.nodes {
            if offered
                .as_ref()
                .is_some_and(|o| !o.contains(&n.lock_target))
                || kind.is_some_and(|k| n.effective_kind() != k)
                || (remote && n.ssh_host.is_none())
                || out.contains(&n.lock_target)
            {
                continue;
            }
            out.push(n.lock_target.clone());
        }
        if out.is_empty() {
            return Err("no configured node matches the --node auto requirements".into());
        }
        out.sort();
        Ok((out, true))
    }

    pub fn is_known_target(&self, target: &str) -> bool {
        is_safe_target_token(target) && self.nodes.iter().any(|n| n.lock_target == target)
    }

    /// Resolve `--node` or `--gang` into canonically sorted `lock_target`s from `[[nodes]]` and `[groups]`.
    pub fn resolve_targets(
        &self,
        node: Option<&str>,
        gang: Option<&str>,
    ) -> Result<Vec<String>, String> {
        let raw = match (node, gang) {
            (Some(_), Some(_)) => return Err("specify either --node or --gang, not both".into()),
            (Some(n), None) => n,
            (None, Some(g)) => g,
            (None, None) => return Err("must specify --node or --gang".into()),
        };
        let mut out = Vec::new();
        for tok in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let low = tok.to_ascii_lowercase();
            if let Some(members) = self
                .groups
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(&low))
                .map(|(_, v)| v)
            {
                if members.is_empty() {
                    return Err(format!("group '{tok}' has no members"));
                }
                for m in members {
                    let resolved = self.resolve_single_node(m)?;
                    out.push(resolved);
                }
            } else {
                out.push(self.resolve_single_node(tok)?);
            }
        }
        if out.is_empty() {
            return Err("no valid targets specified".into());
        }
        out.sort();
        out.dedup();
        Ok(out)
    }

    fn resolve_single_node(&self, tok: &str) -> Result<String, String> {
        let low = tok.to_ascii_lowercase();
        let found = self.nodes.iter().find(|n| {
            n.lock_target.eq_ignore_ascii_case(&low)
                || n.name.eq_ignore_ascii_case(&low)
                || n.aliases.iter().any(|a| a.eq_ignore_ascii_case(&low))
        });
        match found {
            Some(n) if is_safe_target_token(&n.lock_target) => Ok(n.lock_target.clone()),
            Some(n) => Err(format!(
                "invalid lock_target '{}' on node '{}'",
                n.lock_target, n.name
            )),
            None => Err(format!(
                "unknown target '{tok}' (define it under [[nodes]] or [groups] in keel.toml)"
            )),
        }
    }

    pub fn allowlisted_ssh_hosts(&self) -> Vec<String> {
        let mut hosts = Vec::new();
        for n in &self.nodes {
            for h in [&n.ssh_host, &n.via_ssh_host, &n.pause_window_ssh_host]
                .into_iter()
                .flatten()
            {
                if is_safe_ssh_host_token(h) && !hosts.contains(h) {
                    hosts.push(h.clone());
                }
            }
        }
        hosts
    }

    pub fn is_allowed_notify_target(&self, target: &str) -> bool {
        let b = target.as_bytes();
        let valid_syntax = (1..=64).contains(&b.len())
            && b[0].is_ascii_alphanumeric()
            && b.iter().all(|c| {
                c.is_ascii_lowercase()
                    || c.is_ascii_digit()
                    || matches!(c, b'_' | b'-' | b':' | b'.' | b'/')
            });
        valid_syntax && self.notify_targets.iter().any(|a| a == target)
    }

    pub fn resident_patterns_for_node(&self, node_name: &str) -> Vec<&str> {
        let mut out = Vec::new();
        for svc in &self.services {
            if svc.node == node_name || svc.nodes.iter().any(|n| n == node_name) {
                out.extend(svc.resident_process_match.iter().map(String::as_str));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{Ipv4Addr, Ipv6Addr};

    #[test]
    fn config_paths_do_not_depend_on_the_working_directory() {
        let home = std::env::home_dir().unwrap();
        let mut cfg: KeelConfig = toml::from_str(
            "state_dir='~/state'\nlock_dir='~/locks'\nlegacy_lock_dir='~/shared'\nstatus_card_path='~/status'",
        )
        .unwrap();
        cfg.normalize().unwrap();
        assert_eq!(cfg.state_dir, home.join("state"));
        assert_eq!(cfg.lock_dir, home.join("locks"));
        assert_eq!(cfg.effective_lock_dir(), home.join("shared"));
        assert_eq!(cfg.status_card_path.unwrap(), home.join("status"));
    }

    #[test]
    fn relative_lock_roots_are_rejected() {
        let mut cfg: KeelConfig = toml::from_str("lock_dir='locks'").unwrap();
        assert!(cfg.normalize().is_err());
    }

    #[test]
    fn no_home_never_discovers_config_in_shared_tmp() {
        if std::env::var_os("HOME").is_some() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .env_clear()
                .args([
                    "--exact",
                    "config::tests::no_home_never_discovers_config_in_shared_tmp",
                ])
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        let mut cfg = KeelConfig::default();
        if cfg.normalize().is_ok() {
            assert_eq!(
                cfg.state_dir,
                std::env::home_dir().unwrap().join(".local/share/keel")
            );
            assert_ne!(cfg.state_dir, Path::new("/tmp/keel"));
        }
    }

    #[test]
    fn invalid_memory_limits_cannot_disable_admission_checks() {
        for setting in [
            "ram_total_gb = -1.0",
            "resident_baseline_gb = nan",
            "gpu_wired_limit_gb = inf",
        ] {
            let mut cfg: KeelConfig =
                toml::from_str(&format!("[[nodes]]\nname = 'a'\n{setting}")).unwrap();
            assert!(cfg.normalize().is_err(), "{setting}");
        }
    }

    #[test]
    fn resolves_callers_canonical_ip_listener_default_and_blocks_loopback_p0_spoof() {
        let mut cfg = GatewayConfig {
            private_caller_patterns: vec!["vault-bot".into()],
            ..GatewayConfig::default()
        };
        cfg.ip_rules.insert(
            "192.0.2.10".into(),
            CallerRule {
                label: "owner-laptop".into(),
                priority: Priority::P0,
                may_escalate: true,
                suppress_size_log: false,
            },
        );
        cfg.ip_rules.insert(
            "192.0.2.20".into(),
            CallerRule {
                label: "chat-host".into(),
                priority: Priority::P0,
                may_escalate: false,
                suppress_size_log: true,
            },
        );
        for ip in ["192.0.2.30", "127.0.0.1", "::1"] {
            cfg.ip_rules.insert(
                ip.into(),
                CallerRule {
                    label: "workstation".into(),
                    priority: Priority::P1,
                    may_escalate: false,
                    suppress_size_log: false,
                },
            );
        }
        cfg.api_keys.insert(
            "trusted-p0-key".into(),
            CallerRule {
                label: "owner-api".into(),
                priority: Priority::P0,
                may_escalate: true,
                suppress_size_log: false,
            },
        );
        cfg.normalize_secrets();
        assert!(cfg.api_keys.is_empty());

        let l_main = ListenerConfig {
            bind: "127.0.0.1:8888".into(),
            default_priority: Priority::P2,
            ..ListenerConfig::default()
        };
        let mut batch_ip_rules = HashMap::new();
        batch_ip_rules.insert(
            "192.0.2.20".into(),
            CallerRule {
                label: "batch-indexer".into(),
                priority: Priority::P2,
                may_escalate: false,
                suppress_size_log: false,
            },
        );
        let l_batch = ListenerConfig {
            bind: "127.0.0.1:8889".into(),
            default_priority: Priority::P2,
            force_priority: Some(Priority::P2),
            default_label: Some("batch-indexer".into()),
            ip_rules: batch_ip_rules,
        };

        let mapped = IpAddr::V6(Ipv4Addr::new(192, 0, 2, 10).to_ipv6_mapped());
        let owner = cfg.resolve_caller(mapped, &l_main, None, None, None);
        assert_eq!(
            (owner.label.as_str(), owner.priority),
            ("owner-laptop", Priority::P0)
        );

        let chat_host = IpAddr::V4(Ipv4Addr::new(192, 0, 2, 20));
        assert_eq!(
            cfg.resolve_caller(chat_host, &l_main, None, None, None)
                .priority,
            Priority::P0
        );
        let batch = cfg.resolve_caller(chat_host, &l_batch, None, None, Some("p0"));
        assert_eq!(
            (batch.label.as_str(), batch.priority),
            ("batch-indexer", Priority::P2)
        );

        let bot = cfg.resolve_caller(
            IpAddr::V6(Ipv6Addr::LOCALHOST),
            &l_main,
            None,
            Some("worker-a"),
            Some("p0"),
        );
        assert_eq!(bot.priority, Priority::P1);

        let down = cfg.resolve_caller(
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            &l_main,
            None,
            Some("worker-b"),
            Some("p2"),
        );
        assert_eq!(down.priority, Priority::P2);

        let speech = ListenerConfig {
            bind: "127.0.0.1:18793".into(),
            default_priority: Priority::P0,
            default_label: Some("tts-client".into()),
            ..ListenerConfig::default()
        };
        let unk = cfg.resolve_caller(
            IpAddr::V4(Ipv4Addr::new(198, 51, 100, 9)),
            &speech,
            None,
            Some("spoof"),
            None,
        );
        assert_eq!(
            (unk.label.as_str(), unk.priority),
            ("tts-client", Priority::P0)
        );

        let priv_caller = cfg.resolve_caller(
            IpAddr::V4(Ipv4Addr::new(192, 0, 2, 30)),
            &l_main,
            None,
            Some("Vault-Bot/42"),
            None,
        );
        assert_eq!(priv_caller.label, "vault-bot (private)");
        assert!(priv_caller.suppress_size_log);

        let authed = cfg.resolve_caller(
            IpAddr::V4(Ipv4Addr::new(198, 51, 100, 9)),
            &l_main,
            Some("Bearer trusted-p0-key"),
            None,
            None,
        );
        assert_eq!(
            (authed.label.as_str(), authed.priority),
            ("owner-api", Priority::P0)
        );
        assert!(!format!("{cfg:?}").contains("trusted-p0-key"));
    }
}
