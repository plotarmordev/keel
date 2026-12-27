use crate::config::Priority;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::str::FromStr;

/// P2 jobs waiting at least this long are promoted to effective P1 (never P0).
pub const AGING_PROMOTE_SECS: u64 = 1800;
/// Minimum remaining seconds required in an open pause window before starting a job.
pub const PAUSE_WINDOW_MIN_REMAINING_SECS: u64 = 60;
/// Safety buffer before a pause window closes to stop running jobs cleanly.
pub const PAUSE_WINDOW_STOP_BUFFER_SECS: u64 = 30;

/// GPU sharing policy for a lease.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GpuMode {
    #[default]
    Exclusive,
    Shared,
    None,
}

impl GpuMode {
    pub fn as_str(self) -> &'static str {
        match self {
            GpuMode::Exclusive => "exclusive",
            GpuMode::Shared => "shared",
            GpuMode::None => "none",
        }
    }
}

impl fmt::Display for GpuMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(self.as_str())
    }
}

impl FromStr for GpuMode {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "exclusive" | "excl" => Ok(GpuMode::Exclusive),
            "shared" => Ok(GpuMode::Shared),
            "none" | "cpu" => Ok(GpuMode::None),
            other => Err(format!(
                "invalid gpu mode '{other}' (expected exclusive, shared, or none)"
            )),
        }
    }
}

/// Lifecycle state of a lease in the unified queue view.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LeaseState {
    Active,
    Queued,
    /// Durable job whose waiter process is gone; `keel daemon` restarts or finalizes it.
    Orphaned,
}

impl LeaseState {
    pub fn as_str(self) -> &'static str {
        match self {
            LeaseState::Active => "active",
            LeaseState::Queued => "queued",
            LeaseState::Orphaned => "orphaned",
        }
    }
}

impl fmt::Display for LeaseState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(self.as_str())
    }
}

/// Typed state of a node's optional pause window.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PauseWindowState {
    #[default]
    NoneConfigured,
    Open {
        until_epoch: Option<u64>,
    },
    Closed,
    Unknown,
}

impl PauseWindowState {
    pub fn from_raw(state: &str, until_epoch: Option<i64>) -> Self {
        let until = until_epoch.and_then(|u| u64::try_from(u).ok());
        match state.trim().to_ascii_lowercase().as_str() {
            "open" => PauseWindowState::Open { until_epoch: until },
            "closed" => PauseWindowState::Closed,
            _ => PauseWindowState::Unknown,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            PauseWindowState::NoneConfigured => "none",
            PauseWindowState::Open { .. } => "open",
            PauseWindowState::Closed => "closed",
            PauseWindowState::Unknown => "unknown",
        }
    }
}

/// Pure RAM budget check parameters (decimal GB).
#[derive(Debug, Clone, PartialEq)]
pub struct RamBudgetCheck {
    pub total_gb: f64,
    pub resident_models_gb: f64,
    pub active_declared_gb: f64,
    pub live_available_gb: f64,
    pub safety_margin_gb: f64,
    pub gpu_wired_limit_gb: Option<f64>,
    pub requested_gb: f64,
    pub uses_gpu: bool,
}

/// Verify total capacity, OS safety margin, live free RAM, and optional GPU wired cap.
pub fn verify_ram_budget(c: &RamBudgetCheck) -> Result<(), String> {
    if !c.requested_gb.is_finite() || c.requested_gb < 0.0 {
        return Err(format!("invalid RAM request ({} GB)", c.requested_gb));
    }
    if c.requested_gb == 0.0 {
        return Ok(());
    }
    if !c.total_gb.is_finite() || c.total_gb <= 0.0 || !c.live_available_gb.is_finite() {
        return Err("invalid host RAM telemetry".into());
    }
    let after = c.resident_models_gb + c.active_declared_gb + c.requested_gb;
    let max_decl = c.total_gb - c.safety_margin_gb;
    if after > max_decl {
        return Err(format!(
            "RAM budget exceeded (declared {after:.1} GB > {max_decl:.1} GB cap with {:.0} GB OS safety margin)",
            c.safety_margin_gb
        ));
    }
    let needed = c.requested_gb + c.safety_margin_gb;
    if c.live_available_gb < needed {
        return Err(format!(
            "live free RAM too low ({:.1} GB available < {needed:.1} GB needed incl. {:.0} GB OS margin)",
            c.live_available_gb, c.safety_margin_gb
        ));
    }
    if c.uses_gpu {
        if let Some(cap) = c.gpu_wired_limit_gb.filter(|&cap| after > cap) {
            return Err(format!(
                "GPU wired memory ceiling exceeded ({after:.1} GB > {cap:.1} GB wired cap)"
            ));
        }
    }
    Ok(())
}

/// Pure pause-window fit check: requires open state, explicit `until`, and >= 60 s remaining.
pub fn check_pause_window_fit(
    win: &PauseWindowState,
    now: u64,
    requested_max_secs: u64,
) -> Result<u64, String> {
    match win {
        PauseWindowState::NoneConfigured => Ok(requested_max_secs),
        PauseWindowState::Open { until_epoch: None } => {
            Err("pause window missing explicit 'until' deadline (failing closed)".into())
        }
        PauseWindowState::Open {
            until_epoch: Some(until),
        } => {
            if *until <= now {
                return Err("pause window deadline already passed".into());
            }
            let remaining = until - now;
            if remaining < PAUSE_WINDOW_MIN_REMAINING_SECS {
                return Err(format!(
                    "pause window closing too soon ({remaining}s remaining < {PAUSE_WINDOW_MIN_REMAINING_SECS}s minimum)"
                ));
            }
            let safe_cap = remaining
                .saturating_sub(PAUSE_WINDOW_STOP_BUFFER_SECS)
                .max(1);
            Ok(if requested_max_secs == 0 {
                safe_cap
            } else {
                requested_max_secs.min(safe_cap)
            })
        }
        other => Err(format!("pause window not open (state={})", other.label())),
    }
}

/// Effective priority with 30-minute P2 -> P1 aging (never P0). Collapses under legacy FIFO.
pub fn effective_priority(
    base: Option<Priority>,
    created_at: u64,
    now: u64,
    global_legacy: bool,
) -> Priority {
    if global_legacy {
        return Priority::P1;
    }
    let p = base.unwrap_or(Priority::P1);
    if p == Priority::P2 && created_at > 0 && now.saturating_sub(created_at) >= AGING_PROMOTE_SECS {
        Priority::P1
    } else {
        p
    }
}

/// Immutable per-node state fed into `decide`.
#[derive(Debug, Clone, PartialEq)]
pub struct NodeState {
    pub target: String,
    pub is_remote: bool,
    pub reachable: bool,
    pub ram_total_gb: Option<f64>,
    pub ram_available_gb: Option<f64>,
    pub ram_safety_margin_gb: f64,
    pub resident_baseline_gb: f64,
    pub gpu_wired_limit_gb: Option<f64>,
    pub external_manual_busy: bool,
    pub external_manual_reason: Option<String>,
    pub pause_window: PauseWindowState,
    pub active_lock_exclusive: bool,
    pub active_lock_shared: bool,
    /// Explanation while the node is in a thermal hold (see `thermal`); holds new GPU leases.
    pub thermal_hold: Option<String>,
}

impl NodeState {
    pub fn healthy_local(target: impl Into<String>, total_gb: f64, avail_gb: f64) -> Self {
        Self {
            target: target.into(),
            is_remote: false,
            reachable: true,
            ram_total_gb: Some(total_gb),
            ram_available_gb: Some(avail_gb),
            ram_safety_margin_gb: crate::config::NodeConfig::default().memory_floor(total_gb),
            resident_baseline_gb: 0.0,
            gpu_wired_limit_gb: None,
            external_manual_busy: false,
            external_manual_reason: None,
            pause_window: PauseWindowState::NoneConfigured,
            active_lock_exclusive: false,
            active_lock_shared: false,
            thermal_hold: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteScopeSnapshot {
    pub host: String,
    pub unit: String,
    pub orphaned: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ActiveLease {
    pub lease_id: String,
    pub ticket: Option<String>,
    pub targets: Vec<String>,
    pub owner: String,
    pub priority: Priority,
    pub gpu_mode: GpuMode,
    pub ram_gb: f64,
    pub interruptible: bool,
    pub started_at: u64,
    pub max_until: Option<u64>,
    pub owner_alive: bool,
    pub remote_scope: Option<RemoteScopeSnapshot>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FenceReason {
    DeadOwner {
        lease_id: String,
        host: String,
        unit: String,
    },
    Orphaned {
        lease_id: String,
        host: String,
        unit: String,
    },
    Expired {
        lease_id: String,
        host: String,
        unit: String,
    },
    UnreadableOrCorrupt {
        detail: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteFence {
    pub target: String,
    pub reason: FenceReason,
}

#[derive(Debug, Clone, PartialEq)]
pub struct QueuedRequest {
    pub lease_id: String,
    pub ticket: String,
    pub seq: u64,
    pub targets: Vec<String>,
    pub owner: String,
    /// `None` denotes a legacy external `gpu-lock` ticket without priority.
    pub priority: Option<Priority>,
    pub gpu_mode: GpuMode,
    pub ram_gb: f64,
    pub interruptible: bool,
    pub created_at: u64,
    pub max_secs: u64,
    pub no_preflight: bool,
    pub notify_target: Option<String>,
}

/// Complete, immutable, zero-I/O cluster snapshot passed to `decide`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ClusterSnapshot {
    pub nodes: Vec<NodeState>,
    pub active_leases: Vec<ActiveLease>,
    pub queued: Vec<QueuedRequest>,
    pub remote_fences: Vec<RemoteFence>,
    /// True if any target holds a live legacy priority-less ticket (forces global pure-FIFO).
    pub legacy_fifo_mode: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeferReason {
    FencedRemoteScope { target: String, detail: String },
    NodeUnreachable { target: String },
    ExternalManualBusy { target: String, detail: String },
    PauseWindowClosed { target: String, detail: String },
    GpuBusy { target: String },
    QueuedBehind { target: String, ahead_owner: String },
    RamBudgetExceeded { target: String, detail: String },
    TelemetryUnavailable { target: String },
    ThermalHold { target: String, detail: String },
}

impl fmt::Display for DeferReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DeferReason::FencedRemoteScope { target, detail } => {
                write!(f, "{target} fenced by {detail}")
            }
            DeferReason::NodeUnreachable { target } => write!(f, "{target} is unreachable"),
            DeferReason::ExternalManualBusy { detail, .. }
            | DeferReason::PauseWindowClosed { detail, .. }
            | DeferReason::RamBudgetExceeded { detail, .. }
            | DeferReason::ThermalHold { detail, .. } => write!(f, "{detail}"),
            DeferReason::GpuBusy { target } => write!(f, "{target} GPU lock is busy"),
            DeferReason::QueuedBehind {
                target,
                ahead_owner,
            } => write!(f, "{target} queued behind {ahead_owner}"),
            DeferReason::TelemetryUnavailable { target } => {
                write!(f, "{target} RAM telemetry unavailable (failing closed)")
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FatalReason {
    UnknownTarget { target: String },
    InvalidRequest { detail: String },
}

impl fmt::Display for FatalReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FatalReason::UnknownTarget { target } => write!(f, "unknown target '{target}'"),
            FatalReason::InvalidRequest { detail } => write!(f, "{detail}"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NotifyEvent {
    Started,
    Completed {
        exit_code: i32,
    },
    Failed {
        detail: String,
    },
    Cancelled {
        detail: String,
    },
    Expired {
        detail: String,
    },
    /// A durable queued job lost its waiter and was put back in the queue.
    Requeued {
        attempt: u32,
    },
}

impl NotifyEvent {
    pub fn as_str(&self) -> &'static str {
        match self {
            NotifyEvent::Started => "started",
            NotifyEvent::Completed { .. } => "completed",
            NotifyEvent::Failed { .. } => "failed",
            NotifyEvent::Cancelled { .. } => "cancelled",
            NotifyEvent::Expired { .. } => "expired",
            NotifyEvent::Requeued { .. } => "requeued",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Action {
    ReapRemoteScope {
        lease_id: String,
        host: String,
        unit: String,
        targets: Vec<String>,
    },
    FailClosedRemote {
        target: String,
        detail: String,
    },
    PromoteAging {
        lease_id: String,
        from: Priority,
        to: Priority,
    },
    YieldP2 {
        target: String,
        holder_lease_id: String,
        holder_ticket: Option<String>,
        requested_by: String,
    },
    StopRunning {
        lease_id: String,
        reason: String,
    },
    Grant {
        lease_id: String,
        targets: Vec<String>,
        gpu_mode: GpuMode,
        ram_gb: f64,
        effective_max_secs: u64,
    },
    Defer {
        lease_id: String,
        reason: DeferReason,
        backoff_ms: u64,
    },
    RejectFatal {
        lease_id: String,
        reason: FatalReason,
    },
    Notify {
        lease_id: String,
        target_dest: String,
        event: NotifyEvent,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum SingleDecision {
    Grant {
        effective_max_secs: u64,
        yield_signals: Vec<(String, Option<String>)>,
    },
    Defer {
        reason: DeferReason,
        backoff_ms: u64,
        yield_signals: Vec<(String, Option<String>)>,
    },
    Fatal(FatalReason),
}

struct TargetAccounting {
    exclusive_held: bool,
    shared_count: usize,
    declared_ram_gb: f64,
    blocked_by: Option<(String, GpuMode)>,
}

/// Pure, deterministic scheduling core.
///
/// Guarantees: (1) never grants conflicting exclusive/shared GPU leases on a target,
/// (2) never overcommits host RAM, OS margin, live free RAM, or GPU wired cap, and
/// (3) never silently drops a valid queued job.
pub fn decide(snapshot: &ClusterSnapshot, now: u64) -> Vec<Action> {
    // Without a host map only local targets are known to share RAM.
    decide_with_hosts(snapshot, now, &|a, b| !a.is_remote && !b.is_remote)
}

pub(crate) fn decide_with_hosts(
    snapshot: &ClusterSnapshot,
    now: u64,
    same_host: &dyn Fn(&NodeState, &NodeState) -> bool,
) -> Vec<Action> {
    let mut actions = Vec::new();
    let nodes: HashMap<&str, &NodeState> = snapshot
        .nodes
        .iter()
        .map(|n| (n.target.as_str(), n))
        .collect();
    let fenced = evaluate_fences_and_active(snapshot, &nodes, now, &mut actions);
    let mut acct = init_target_accounting(snapshot);

    let global_legacy =
        snapshot.legacy_fifo_mode || snapshot.queued.iter().any(|q| q.priority.is_none());
    let mut ranked: Vec<(Priority, &QueuedRequest)> = snapshot
        .queued
        .iter()
        .map(|q| {
            let eff = effective_priority(q.priority, q.created_at, now, global_legacy);
            if !global_legacy && q.priority == Some(Priority::P2) && eff == Priority::P1 {
                actions.push(Action::PromoteAging {
                    lease_id: q.lease_id.clone(),
                    from: Priority::P2,
                    to: Priority::P1,
                });
            }
            (eff, q)
        })
        .collect();

    ranked.sort_by(|(pa, a), (pb, b)| {
        if global_legacy {
            a.seq.cmp(&b.seq)
        } else {
            pa.cmp(pb).then_with(|| a.seq.cmp(&b.seq))
        }
        .then_with(|| a.ticket.cmp(&b.ticket))
        .then_with(|| a.lease_id.cmp(&b.lease_id))
    });

    let mut yielded: HashSet<(String, String)> = HashSet::new();
    for (eff_prio, req) in ranked {
        evaluate_queued_request(
            snapshot,
            same_host,
            &nodes,
            &fenced,
            &mut acct,
            &mut yielded,
            global_legacy,
            eff_prio,
            req,
            now,
            &mut actions,
        );
    }
    actions
}

fn evaluate_fences_and_active(
    snapshot: &ClusterSnapshot,
    nodes: &HashMap<&str, &NodeState>,
    now: u64,
    actions: &mut Vec<Action>,
) -> HashMap<String, String> {
    let mut fenced: HashMap<String, String> = HashMap::new();
    let mut reaped_ids: HashSet<String> = HashSet::new();
    let mut fail_closed: HashSet<String> = HashSet::new();

    for fence in &snapshot.remote_fences {
        match &fence.reason {
            FenceReason::DeadOwner {
                lease_id,
                host,
                unit,
            }
            | FenceReason::Orphaned {
                lease_id,
                host,
                unit,
            }
            | FenceReason::Expired {
                lease_id,
                host,
                unit,
            } => {
                fenced.entry(fence.target.clone()).or_insert_with(|| {
                    format!("unverified remote scope {unit} on {host} (lease {lease_id})")
                });
                if reaped_ids.insert(lease_id.clone()) {
                    let mut targets: Vec<String> = snapshot
                        .remote_fences
                        .iter()
                        .filter(|f| {
                            matches!(
                                &f.reason,
                                FenceReason::DeadOwner { lease_id: id, .. }
                                | FenceReason::Orphaned { lease_id: id, .. }
                                | FenceReason::Expired { lease_id: id, .. } if id == lease_id
                            )
                        })
                        .map(|f| f.target.clone())
                        .collect();
                    targets.sort();
                    targets.dedup();
                    actions.push(Action::ReapRemoteScope {
                        lease_id: lease_id.clone(),
                        host: host.clone(),
                        unit: unit.clone(),
                        targets,
                    });
                }
            }
            FenceReason::UnreadableOrCorrupt { detail } => {
                fenced
                    .entry(fence.target.clone())
                    .or_insert_with(|| detail.clone());
                if fail_closed.insert(fence.target.clone()) {
                    actions.push(Action::FailClosedRemote {
                        target: fence.target.clone(),
                        detail: detail.clone(),
                    });
                }
            }
        }
    }

    for active in &snapshot.active_leases {
        let expired = active.max_until.is_some_and(|u| now >= u);
        if let Some(scope) = &active.remote_scope {
            if !active.owner_alive || scope.orphaned || expired {
                for t in &active.targets {
                    fenced.entry(t.clone()).or_insert_with(|| {
                        format!(
                            "unverified remote scope {} on {} (lease {})",
                            scope.unit, scope.host, active.lease_id
                        )
                    });
                }
                if reaped_ids.insert(active.lease_id.clone()) {
                    actions.push(Action::ReapRemoteScope {
                        lease_id: active.lease_id.clone(),
                        host: scope.host.clone(),
                        unit: scope.unit.clone(),
                        targets: active.targets.clone(),
                    });
                }
            }
        }
        if !active.owner_alive {
            continue;
        }
        if expired {
            actions.push(Action::StopRunning {
                lease_id: active.lease_id.clone(),
                reason: "hard max TTL exceeded".into(),
            });
            continue;
        }
        for t in &active.targets {
            if let Some(node) = nodes.get(t.as_str()) {
                let stop_reason = match node.pause_window {
                    PauseWindowState::NoneConfigured => None,
                    PauseWindowState::Open {
                        until_epoch: Some(u),
                    } if now.saturating_add(PAUSE_WINDOW_STOP_BUFFER_SECS) >= u => {
                        Some("pause window deadline reached")
                    }
                    PauseWindowState::Open {
                        until_epoch: Some(_),
                    } => None,
                    PauseWindowState::Open { until_epoch: None } => {
                        Some("pause window missing 'until' deadline")
                    }
                    PauseWindowState::Closed => Some("pause window closed early"),
                    PauseWindowState::Unknown => Some("pause window state unknown"),
                };
                if let Some(reason) = stop_reason {
                    actions.push(Action::StopRunning {
                        lease_id: active.lease_id.clone(),
                        reason: reason.into(),
                    });
                    break;
                }
            }
        }
    }
    fenced
}

fn init_target_accounting(snapshot: &ClusterSnapshot) -> HashMap<&str, TargetAccounting> {
    let mut acct: HashMap<&str, TargetAccounting> = snapshot
        .nodes
        .iter()
        .map(|n| {
            (
                n.target.as_str(),
                TargetAccounting {
                    exclusive_held: n.active_lock_exclusive,
                    shared_count: usize::from(n.active_lock_shared),
                    declared_ram_gb: 0.0,
                    blocked_by: None,
                },
            )
        })
        .collect();
    for active in snapshot.active_leases.iter().filter(|a| a.owner_alive) {
        for t in &active.targets {
            if let Some(ta) = acct.get_mut(t.as_str()) {
                match active.gpu_mode {
                    GpuMode::Exclusive => ta.exclusive_held = true,
                    GpuMode::Shared => ta.shared_count += 1,
                    GpuMode::None => {}
                }
                if active.ram_gb.is_finite() && active.ram_gb > 0.0 {
                    ta.declared_ram_gb += active.ram_gb;
                }
            }
        }
    }
    acct
}

#[allow(clippy::too_many_arguments)]
fn evaluate_queued_request(
    snapshot: &ClusterSnapshot,
    same_host: &dyn Fn(&NodeState, &NodeState) -> bool,
    nodes: &HashMap<&str, &NodeState>,
    fenced: &HashMap<String, String>,
    acct: &mut HashMap<&str, TargetAccounting>,
    yielded: &mut HashSet<(String, String)>,
    global_legacy: bool,
    eff_prio: Priority,
    req: &QueuedRequest,
    now: u64,
    actions: &mut Vec<Action>,
) {
    if req.targets.is_empty() {
        actions.push(Action::RejectFatal {
            lease_id: req.lease_id.clone(),
            reason: FatalReason::InvalidRequest {
                detail: "request has no targets".into(),
            },
        });
        return;
    }
    if !req.ram_gb.is_finite() || req.ram_gb < 0.0 {
        actions.push(Action::RejectFatal {
            lease_id: req.lease_id.clone(),
            reason: FatalReason::InvalidRequest {
                detail: format!("invalid RAM request ({} GB)", req.ram_gb),
            },
        });
        return;
    }
    if let Some(missing) = req.targets.iter().find(|t| !nodes.contains_key(t.as_str())) {
        actions.push(Action::RejectFatal {
            lease_id: req.lease_id.clone(),
            reason: FatalReason::UnknownTarget {
                target: missing.clone(),
            },
        });
        return;
    }

    // Statically impossible RAM requests must die fast and deterministically instead of
    // retrying forever: `requested + resident_baseline + margin` beyond total RAM can never
    // fit no matter how the cluster drains, and the deferred job's head-of-line GPU
    // reservation would otherwise starve every valid job behind it permanently.
    if req.ram_gb > 0.0 {
        for t in &req.targets {
            let node = nodes[t.as_str()];
            if let Some(total) = node.ram_total_gb.filter(|v| v.is_finite() && *v > 0.0) {
                let statically_impossible =
                    req.ram_gb + node.resident_baseline_gb + node.ram_safety_margin_gb > total
                        || (req.gpu_mode != GpuMode::None
                            && node
                                .gpu_wired_limit_gb
                                .is_some_and(|cap| req.ram_gb + node.resident_baseline_gb > cap));
                if statically_impossible {
                    actions.push(Action::RejectFatal {
                        lease_id: req.lease_id.clone(),
                        reason: FatalReason::InvalidRequest {
                            detail: format!(
                                "requested {:.1} GB RAM can never fit on {t} ({:.1} GB total minus {:.1} GB resident baseline and {:.0} GB OS safety margin)",
                                req.ram_gb, total, node.resident_baseline_gb, node.ram_safety_margin_gb
                            ),
                        },
                    });
                    return;
                }
            }
        }
    }

    let mut targets = req.targets.clone();
    targets.sort();
    targets.dedup();

    let can_yield = |a: &ActiveLease, target: &String| {
        a.owner_alive
            && a.priority == Priority::P2
            && a.interruptible
            && a.targets.contains(target)
            && (a.gpu_mode == GpuMode::Exclusive
                || (a.gpu_mode == GpuMode::Shared && req.gpu_mode == GpuMode::Exclusive))
    };
    // A gang can need several holders to yield together. Never signal any of them
    // unless the entire request fits after releasing their declared memory.
    let check_ram = |after_yield: bool| {
        if req.ram_gb == 0.0 {
            return Ok(());
        }
        for t in &targets {
            let node = nodes[t.as_str()];
            let (Some(tot), Some(avail)) = (node.ram_total_gb, node.ram_available_gb) else {
                return Err(DeferReason::TelemetryUnavailable { target: t.clone() });
            };
            // Declarations in acct are per target; available memory is per host.
            // This is an upper bound. Admission checks measured usage before signalling.
            let (mut released, mut reclaimable) = (0.0, 0.0);
            if after_yield {
                let mut seen = HashSet::new();
                for a in &snapshot.active_leases {
                    if can_yield(a, t) {
                        released += a.ram_gb;
                    } else if !targets
                        .iter()
                        .any(|other| can_yield(a, other) && same_host(node, nodes[other.as_str()]))
                    {
                        continue;
                    }
                    if targets.len() == 1 || seen.insert(&a.lease_id) {
                        reclaimable += a.ram_gb;
                    }
                }
            }
            let check = RamBudgetCheck {
                total_gb: tot,
                resident_models_gb: node.resident_baseline_gb,
                active_declared_gb: (acct[t.as_str()].declared_ram_gb - released).max(0.0),
                live_available_gb: avail + reclaimable,
                safety_margin_gb: node.ram_safety_margin_gb,
                gpu_wired_limit_gb: node.gpu_wired_limit_gb,
                requested_gb: req.ram_gb,
                uses_gpu: req.gpu_mode != GpuMode::None,
            };
            if let Err(detail) = verify_ram_budget(&check) {
                return Err(DeferReason::RamBudgetExceeded {
                    target: t.clone(),
                    detail,
                });
            }
        }
        Ok(())
    };

    let defer = |acct: &mut HashMap<&str, TargetAccounting>,
                 actions: &mut Vec<Action>,
                 reason: DeferReason,
                 backoff_ms: u64| {
        if req.gpu_mode != GpuMode::None {
            for t in &targets {
                if let Some(ta) = acct.get_mut(t.as_str()) {
                    if ta.blocked_by.is_none() {
                        ta.blocked_by = Some((req.owner.clone(), req.gpu_mode));
                    }
                }
            }
        }
        actions.push(Action::Defer {
            lease_id: req.lease_id.clone(),
            reason,
            backoff_ms,
        });
    };

    if let Some((ft, detail)) = targets
        .iter()
        .find_map(|t| fenced.get(t).map(|d| (t.clone(), d.clone())))
    {
        return defer(
            acct,
            actions,
            DeferReason::FencedRemoteScope { target: ft, detail },
            1000,
        );
    }

    if req.gpu_mode != GpuMode::None {
        let hol = targets.iter().find_map(|t| {
            let (ahead_owner, ahead_mode) = acct.get(t.as_str())?.blocked_by.as_ref()?;
            let can_share =
                !global_legacy && req.gpu_mode == GpuMode::Shared && *ahead_mode == GpuMode::Shared;
            (!can_share).then(|| (t.clone(), ahead_owner.clone()))
        });
        if let Some((target, ahead_owner)) = hol {
            return defer(
                acct,
                actions,
                DeferReason::QueuedBehind {
                    target,
                    ahead_owner,
                },
                120,
            );
        }

        let gpu_busy = targets.iter().find(|t| {
            acct.get(t.as_str()).is_some_and(|ta| match req.gpu_mode {
                GpuMode::Exclusive => ta.exclusive_held || ta.shared_count > 0,
                GpuMode::Shared => ta.exclusive_held,
                GpuMode::None => false,
            })
        });
        if let Some(busy_t) = gpu_busy {
            if !global_legacy
                && matches!(eff_prio, Priority::P0 | Priority::P1)
                && check_ram(true).is_ok()
            {
                for target in &targets {
                    for active in snapshot
                        .active_leases
                        .iter()
                        .filter(|a| can_yield(a, target))
                    {
                        if yielded.insert((target.clone(), active.lease_id.clone())) {
                            actions.push(Action::YieldP2 {
                                target: target.clone(),
                                holder_lease_id: active.lease_id.clone(),
                                holder_ticket: active.ticket.clone(),
                                requested_by: req.lease_id.clone(),
                            });
                        }
                    }
                }
            }
            return defer(
                acct,
                actions,
                DeferReason::GpuBusy {
                    target: busy_t.clone(),
                },
                100,
            );
        }
    }

    let mut effective_max_secs = req.max_secs;
    if !req.no_preflight {
        for t in &targets {
            let node = nodes[t.as_str()];
            if !node.reachable {
                return defer(
                    acct,
                    actions,
                    DeferReason::NodeUnreachable { target: t.clone() },
                    2000,
                );
            }
            if req.gpu_mode != GpuMode::None && node.external_manual_busy {
                let detail = node
                    .external_manual_reason
                    .clone()
                    .unwrap_or_else(|| format!("external/manual GPU job active on {t}"));
                return defer(
                    acct,
                    actions,
                    DeferReason::ExternalManualBusy {
                        target: t.clone(),
                        detail,
                    },
                    2000,
                );
            }
            if req.gpu_mode != GpuMode::None {
                if let Some(detail) = &node.thermal_hold {
                    return defer(
                        acct,
                        actions,
                        DeferReason::ThermalHold {
                            target: t.clone(),
                            detail: detail.clone(),
                        },
                        5000,
                    );
                }
            }
            if node.pause_window != PauseWindowState::NoneConfigured {
                match check_pause_window_fit(&node.pause_window, now, effective_max_secs) {
                    Ok(capped) => effective_max_secs = capped,
                    Err(detail) => {
                        return defer(
                            acct,
                            actions,
                            DeferReason::PauseWindowClosed {
                                target: t.clone(),
                                detail,
                            },
                            2000,
                        )
                    }
                }
            }
        }
    }

    if let Err(reason) = check_ram(false) {
        return defer(acct, actions, reason, 250);
    }

    for t in &targets {
        if let Some(ta) = acct.get_mut(t.as_str()) {
            match req.gpu_mode {
                GpuMode::Exclusive => ta.exclusive_held = true,
                GpuMode::Shared => ta.shared_count += 1,
                GpuMode::None => {}
            }
            if req.ram_gb > 0.0 {
                ta.declared_ram_gb += req.ram_gb;
            }
        }
    }
    actions.push(Action::Grant {
        lease_id: req.lease_id.clone(),
        targets,
        gpu_mode: req.gpu_mode,
        ram_gb: req.ram_gb,
        effective_max_secs,
    });
    if let Some(dest) = &req.notify_target {
        actions.push(Action::Notify {
            lease_id: req.lease_id.clone(),
            target_dest: dest.clone(),
            event: NotifyEvent::Started,
        });
    }
}

/// Evaluate `decide(snapshot, now)` and extract the decision for one specific `lease_id`.
pub fn decide_single_request(
    snapshot: &ClusterSnapshot,
    lease_id: &str,
    now: u64,
) -> SingleDecision {
    decision_for(decide(snapshot, now), lease_id)
}

pub(crate) fn decision_for(actions: Vec<Action>, lease_id: &str) -> SingleDecision {
    let yield_signals: Vec<(String, Option<String>)> = actions
        .iter()
        .filter_map(|act| match act {
            Action::YieldP2 {
                target,
                holder_ticket,
                requested_by,
                ..
            } if requested_by == lease_id => Some((target.clone(), holder_ticket.clone())),
            _ => None,
        })
        .collect();
    for act in actions {
        match act {
            Action::Grant {
                lease_id: id,
                effective_max_secs,
                ..
            } if id == lease_id => {
                return SingleDecision::Grant {
                    effective_max_secs,
                    yield_signals,
                };
            }
            Action::Defer {
                lease_id: id,
                reason,
                backoff_ms,
            } if id == lease_id => {
                return SingleDecision::Defer {
                    reason,
                    backoff_ms,
                    yield_signals,
                };
            }
            Action::RejectFatal {
                lease_id: id,
                reason,
            } if id == lease_id => return SingleDecision::Fatal(reason),
            _ => {}
        }
    }
    SingleDecision::Fatal(FatalReason::InvalidRequest {
        detail: format!("lease '{lease_id}' missing from scheduler snapshot"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(id: &str, targets: &[&str], prio: Option<Priority>, seq: u64) -> QueuedRequest {
        QueuedRequest {
            lease_id: id.into(),
            ticket: format!("{seq:020}-100-501-aabbccdd.json"),
            seq,
            targets: targets.iter().map(|s| (*s).into()).collect(),
            owner: format!("owner-{id}"),
            priority: prio,
            gpu_mode: GpuMode::Exclusive,
            ram_gb: 0.0,
            interruptible: false,
            created_at: 1000,
            max_secs: 600,
            no_preflight: false,
            notify_target: None,
        }
    }

    #[test]
    fn never_grants_two_exclusive_leases_and_allows_shared_pair() {
        let mut snap = ClusterSnapshot {
            nodes: vec![NodeState::healthy_local("mac", 128.0, 100.0)],
            queued: vec![
                req("j1", &["mac"], Some(Priority::P1), 1),
                req("j2", &["mac"], Some(Priority::P1), 2),
            ],
            ..ClusterSnapshot::default()
        };
        let actions = decide(&snap, 2000);
        assert_eq!(
            actions
                .iter()
                .filter(|a| matches!(a, Action::Grant { .. }))
                .count(),
            1
        );
        assert!(matches!(&actions[0], Action::Grant { lease_id, .. } if lease_id == "j1"));
        assert!(actions.iter().any(|a| matches!(a, Action::Defer { lease_id, reason: DeferReason::GpuBusy { .. }, .. } if lease_id == "j2")));

        snap.queued[0].gpu_mode = GpuMode::Shared;
        snap.queued[1].gpu_mode = GpuMode::Shared;
        assert_eq!(
            decide(&snap, 2000)
                .iter()
                .filter(|a| matches!(a, Action::Grant { .. }))
                .count(),
            2
        );
    }

    #[test]
    fn aging_promotes_p2_to_p1_and_never_p0() {
        let mut p2_old = req("old-p2", &["gpu1"], Some(Priority::P2), 1);
        p2_old.created_at = 1000;
        let mut p1_new = req("new-p1", &["gpu1"], Some(Priority::P1), 2);
        p1_new.created_at = 2850;
        let mut p0_new = req("new-p0", &["gpu1"], Some(Priority::P0), 3);
        p0_new.created_at = 2860;

        let snap1 = ClusterSnapshot {
            nodes: vec![NodeState::healthy_local("gpu1", 64.0, 50.0)],
            queued: vec![p1_new.clone(), p2_old.clone()],
            ..ClusterSnapshot::default()
        };
        let acts1 = decide(&snap1, 2900);
        assert!(acts1.iter().any(|a| matches!(a, Action::PromoteAging { lease_id, from: Priority::P2, to: Priority::P1 } if lease_id == "old-p2")));
        assert!(acts1
            .iter()
            .any(|a| matches!(a, Action::Grant { lease_id, .. } if lease_id == "old-p2")));

        let snap2 = ClusterSnapshot {
            nodes: vec![NodeState::healthy_local("gpu1", 64.0, 50.0)],
            queued: vec![p2_old, p1_new, p0_new],
            ..ClusterSnapshot::default()
        };
        assert!(decide(&snap2, 2900)
            .iter()
            .any(|a| matches!(a, Action::Grant { lease_id, .. } if lease_id == "new-p0")));
    }

    #[test]
    fn ram_budget_enforced_even_with_no_preflight_and_across_same_tick_grants() {
        let mut node = NodeState::healthy_local("box64", 64.0, 56.0);
        node.ram_safety_margin_gb = 16.0;
        node.resident_baseline_gb = 8.0;
        let mut a = req("a", &["box64"], Some(Priority::P1), 1);
        a.gpu_mode = GpuMode::Shared;
        a.ram_gb = 25.0;
        a.no_preflight = true;
        let mut b = req("b", &["box64"], Some(Priority::P1), 2);
        b.gpu_mode = GpuMode::Shared;
        b.ram_gb = 20.0;
        b.no_preflight = true;

        let acts = decide(
            &ClusterSnapshot {
                nodes: vec![node],
                queued: vec![a, b],
                ..ClusterSnapshot::default()
            },
            5000,
        );
        assert!(acts
            .iter()
            .any(|x| matches!(x, Action::Grant { lease_id, .. } if lease_id == "a")));
        assert!(acts.iter().any(|x| matches!(x, Action::Defer { lease_id, reason: DeferReason::RamBudgetExceeded { .. }, .. } if lease_id == "b")));
    }

    #[test]
    fn remote_impossible_jobs_leave_the_queue_and_shared_jobs_respect_capacity() {
        let mut node = NodeState::healthy_local("gpu", 32.0, 30.0);
        node.is_remote = true;
        node.ram_safety_margin_gb = 8.0;
        let mut snap = ClusterSnapshot {
            nodes: vec![node],
            ..Default::default()
        };
        for (i, ram) in [25.0, 16.0, 10.0].into_iter().enumerate() {
            let mut job = req(&i.to_string(), &["gpu"], Some(Priority::P1), i as u64);
            job.ram_gb = ram;
            job.gpu_mode = GpuMode::Shared;
            snap.queued.push(job);
        }
        let actions = decide(&snap, 1000);
        assert!(matches!(&actions[0], Action::RejectFatal { lease_id, .. } if lease_id == "0"));
        assert!(matches!(&actions[1], Action::Grant { lease_id, .. } if lease_id == "1"));
        assert!(
            matches!(&actions[2], Action::Defer { lease_id, reason: DeferReason::RamBudgetExceeded { .. }, .. } if lease_id == "2")
        );
    }

    #[test]
    fn legacy_fifo_mode_prevents_gang_divergence_and_fences_fail_closed() {
        let snap = ClusterSnapshot {
            nodes: vec![
                NodeState::healthy_local("g1", 64.0, 50.0),
                NodeState::healthy_local("g2", 64.0, 50.0),
            ],
            queued: vec![
                req("p2-gang", &["g1", "g2"], Some(Priority::P2), 10),
                req("p0-gang", &["g1", "g2"], Some(Priority::P0), 20),
                req("legacy", &["g1"], None, 30),
            ],
            ..ClusterSnapshot::default()
        };
        assert!(decide(&snap, 5000)
            .iter()
            .any(|a| matches!(a, Action::Grant { lease_id, .. } if lease_id == "p2-gang")));

        let fenced_snap = ClusterSnapshot {
            nodes: vec![NodeState::healthy_local("g1", 64.0, 50.0)],
            queued: vec![req("w1", &["g1"], Some(Priority::P0), 1)],
            remote_fences: vec![RemoteFence {
                target: "g1".into(),
                reason: FenceReason::UnreadableOrCorrupt {
                    detail: "corrupt json".into(),
                },
            }],
            ..ClusterSnapshot::default()
        };
        let fenced_acts = decide(&fenced_snap, 5000);
        assert!(fenced_acts
            .iter()
            .any(|a| matches!(a, Action::FailClosedRemote { target, .. } if target == "g1")));
        assert!(fenced_acts.iter().any(|a| matches!(a, Action::Defer { lease_id, reason: DeferReason::FencedRemoteScope { .. }, .. } if lease_id == "w1")));
    }

    #[test]
    fn emits_yield_p2_and_fatal_rejection_deterministically() {
        let mut snap = ClusterSnapshot {
            nodes: vec![NodeState::healthy_local("g1", 64.0, 50.0)],
            active_leases: vec![ActiveLease {
                lease_id: "batch-1".into(),
                ticket: Some("0001-1-1-aaaa1111.json".into()),
                targets: vec!["g1".into()],
                owner: "batch".into(),
                priority: Priority::P2,
                gpu_mode: GpuMode::Exclusive,
                ram_gb: 0.0,
                interruptible: true,
                started_at: 100,
                max_until: Some(5000),
                owner_alive: true,
                remote_scope: None,
            }],
            queued: vec![
                req("p0-work", &["g1"], Some(Priority::P0), 2),
                req("bad-target", &["no-such-node"], Some(Priority::P0), 3),
            ],
            ..ClusterSnapshot::default()
        };
        let run1 = decide(&snap, 500);
        assert_eq!(run1, decide(&snap, 500));
        assert!(run1.iter().any(|a| matches!(a, Action::YieldP2 { holder_lease_id, requested_by, .. } if holder_lease_id == "batch-1" && requested_by == "p0-work")));
        assert!(run1.iter().any(|a| matches!(a, Action::RejectFatal { lease_id, reason: FatalReason::UnknownTarget { .. } } if lease_id == "bad-target")));
        snap.queued[0].ram_gb = 40.0;
        snap.active_leases[0].ram_gb = 5.0;
        let yields = |s: &ClusterSnapshot| {
            decide(s, 500)
                .iter()
                .any(|a| matches!(a, Action::YieldP2 { .. }))
        };
        assert!(!yields(&snap)); // 50 available + 5 freed < 40 requested + 17.92 floor.
        snap.active_leases[0].ram_gb = 8.0;
        assert!(yields(&snap));
        snap.nodes.push(NodeState::healthy_local("g2", 64.0, 40.0));
        snap.queued[0].targets.push("g2".into());
        assert!(!yields(&snap));
        let mut second = snap.active_leases[0].clone();
        second.lease_id = "batch-2".into();
        second.ticket = Some("0002-1-1-aaaa1111.json".into());
        second.targets = vec!["g2".into()];
        second.ram_gb = 18.0;
        snap.active_leases.push(second);
        let actions = decide(&snap, 500);
        for id in ["batch-1", "batch-2"] {
            assert!(actions.iter().any(
                |a| matches!(a, Action::YieldP2 { holder_lease_id, .. } if holder_lease_id == id)
            ));
        }
        let legacy = ClusterSnapshot {
            legacy_fifo_mode: true,
            ..snap
        };
        assert!(!decide(&legacy, 500)
            .iter()
            .any(|a| matches!(a, Action::YieldP2 { .. })));
    }
}
