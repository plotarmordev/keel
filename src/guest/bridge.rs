use super::*;
use crate::queue::{
    self, AcquireOutcome, AcquiredLease, GpuMode, HeldTicket, PreparedRun, Priority, RunOptions,
    TargetLayout,
};
use crate::{memory, telemetry};
use std::{path::PathBuf, process::Stdio};
use tokio::{io::BufReader, time::timeout};

#[cfg(test)]
#[path = "bridge_tests.rs"]
mod tests;

fn fence(cfg: &KeelConfig, target: &str) -> PathBuf {
    cfg.effective_lock_dir()
        .join(target)
        .join("state/guest-fence.json")
}

// Even a zero-RAM, CPU-only, no-preflight or auto-placed owner job must see
// the durable write-ahead fence after the bridge loses its kernel locks.
pub(in crate::queue) fn check_fence(cfg: &KeelConfig, target: &str) -> Result<(), String> {
    if !matches!(
        fs::symlink_metadata(fence(cfg, target)),
        Err(e) if e.kind() == io::ErrorKind::NotFound
    ) {
        return Err(format!("{target} fenced pending guest cleanup"));
    }
    Ok(())
}

fn status(cfg: &KeelConfig, target: &str) -> State {
    let Some(node) = cfg.node_by_lock_target(target) else {
        return State::Unknown;
    };
    let Some(st) = telemetry::load_fresh_state(cfg, 30) else {
        return State::Unknown;
    };
    let Some(node_state) = st
        .nodes
        .iter()
        .find(|n| n.name == target && n.lock_target == target)
    else {
        return State::Unknown;
    };
    if !node_state.reachable || st.timestamp_epoch > now() || memory::check_hold(cfg, node).is_err()
    {
        return State::Unknown;
    }
    if !matches!(
        queue::unverified_remote_scope_for_target(cfg, target),
        Ok(None)
    ) || crate::thermal::active_hold(&cfg.thermal, target, st.thermal.get(target), now())
        .is_some()
    {
        return State::Held;
    }
    match telemetry::probe_file_flocked(&cfg.effective_lock_dir().join(target).join("active.lock"))
    {
        None => State::Unknown,
        Some(false) if !node_state.external_manual_busy && node_state.active_lease.is_none() => {
            State::Free
        }
        _ => State::Busy,
    }
}

struct Waiter {
    job: Request,
    prep: PreparedRun,
    layouts: Vec<TargetLayout>,
    tickets: Vec<HeldTicket>,
    entered: std::time::Instant,
}
impl Waiter {
    fn new(cfg: &KeelConfig, target: &str, owner: &str, job: Request) -> io::Result<Self> {
        require(job.valid(now()))?;
        let mut prep = queue::prepare_run(
            cfg,
            &RunOptions {
                targets: vec![target.into()],
                auto_place: false,
                ram_gb: job.ram_gb.into(),
                cpu: Default::default(),
                gpu_mode: if job.kind == Kind::Gpu {
                    GpuMode::Exclusive
                } else {
                    GpuMode::None
                },
                priority: Priority::P2,
                max_secs: job.seconds.into(),
                timeout_secs: QUEUE_LIMIT as u64,
                yield_grace_secs: 0,
                owner: owner.into(),
                job_key: None,
                lease_id: None,
                notify: None,
                remote: false,
                interruptible: false,
                no_preflight: false,
                cmd: vec!["keel-guest".into()],
            },
        )
        .map_err(Error::other)?;
        prep.non_preempting = true;
        require(prep.safe_owner == owner)?;
        let (layouts, tickets) = queue::enter_queue(cfg, &prep).map_err(Error::other)?;
        Ok(Self {
            job,
            prep,
            layouts,
            tickets,
            entered: std::time::Instant::now(),
        })
    }
    fn position(&self) -> io::Result<usize> {
        queue::list_live_tickets_ordered(&self.layouts[0].tickets_dir)
            .map_err(Error::other)?
            .iter()
            .position(|t| t.lease_id.as_ref() == Some(&self.prep.lease_id))
            .map(|p| p + 1)
            .ok_or_else(|| Error::other("guest ticket missing"))
    }
}

struct Bridge {
    target: String,
    owner: String,
    waiter: Option<Waiter>,
    // These RAII guards retain the actual Keel ticket, RAM and GPU flock
    // through verified removal, not just through Docker CLI exit.
    active: Option<(Grant, Waiter, AcquiredLease)>,
}
impl Bridge {
    fn new(target: impl Into<String>, owner: impl Into<String>) -> Self {
        Self {
            target: target.into(),
            owner: owner.into(),
            waiter: None,
            active: None,
        }
    }

    fn poll(&mut self, cfg: &KeelConfig, offer: Offer) -> io::Result<Reply> {
        if let Some(clean) = offer.cleaned {
            require(self.active.as_ref().is_some_and(|(g, _, _)| g == &clean))?;
            confirm(cfg, &self.target, &self.owner, Some(&clean))?;
            self.active = None;
        }
        let state = status(cfg, &self.target);
        if let Some((grant, _, _)) = &self.active {
            require(
                offer.active.as_ref() == Some(grant)
                    && grant.until > now()
                    && state != State::Unknown,
            )?;
            return Ok(Reply {
                state: State::Busy,
                position: offer.pending.map(|_| 1),
                grant: Some(grant.clone()),
            });
        }
        require(offer.active.is_none())?;
        let mut reply = Reply {
            state,
            position: None,
            grant: None,
        };
        let Some(job) = offer
            .pending
            .filter(|j| j.valid(now()) && state != State::Unknown)
        else {
            self.waiter = None;
            return Ok(reply);
        };
        if self.waiter.as_ref().is_none_or(|w| w.job != job) {
            self.waiter = Some(Waiter::new(cfg, &self.target, &self.owner, job)?);
        }
        let w = self.waiter.as_ref().unwrap();
        require(w.entered.elapsed().as_secs() < QUEUE_LIMIT as u64)?;
        reply.position = Some(w.position()?);
        if state == State::Held {
            return Ok(reply);
        }
        match queue::try_acquire_once(cfg, &w.prep, &w.layouts, &w.tickets) {
            AcquireOutcome::Ready(lease) => {
                let node = cfg.node_by_lock_target(&self.target).unwrap();
                let grant = Grant {
                    owner: self.owner.clone(),
                    target: self.target.clone(),
                    job: w.job.clone(),
                    lease: w.prep.lease_id.clone(),
                    generation: nonce()?,
                    until: now() + lease.effective_max_secs as i64,
                    external_mb: node.effective_external_gpu_mem_mb(),
                };
                require(
                    grant.accepts(&w.job, now(), &self.owner, &self.target)
                        && status(cfg, &self.target) != State::Unknown,
                )?;
                save(&fence(cfg, &self.target), &grant)?;
                self.active = Some((grant.clone(), self.waiter.take().unwrap(), lease));
                reply.grant = Some(grant);
                reply.position = None;
                reply.state = State::Busy;
            }
            AcquireOutcome::Fatal(e) => return Err(Error::other(e)),
            AcquireOutcome::Wait { .. } => {}
        }
        Ok(reply)
    }
}

pub(super) fn confirm(
    cfg: &KeelConfig,
    target: &str,
    owner: &str,
    receipt: Option<&Grant>,
) -> io::Result<()> {
    let path = fence(cfg, target);
    let stored = load::<Grant>(&path)?;
    require(stored.as_ref() == receipt && receipt.is_none_or(|g| g.scoped(owner, target)))?;
    if receipt.is_some() {
        clear(&path)?;
    }
    Ok(())
}

pub(super) async fn run(
    cfg: &KeelConfig,
    target: &str,
    owner: &str,
    ssh_user: &str,
) -> io::Result<()> {
    let node = cfg
        .node_by_lock_target(target)
        .ok_or_else(|| Error::other(format!("missing configured node '{target}'")))?;
    let ssh_host = node
        .ssh_host
        .as_deref()
        .filter(|h| crate::config::is_safe_ssh_host_token(h))
        .ok_or_else(|| Error::other(format!("node '{target}' has no valid ssh_host")))?;
    require(
        node.name == target
            && node.lock_target == target
            && node.effective_kind() == crate::config::NodeKind::LinuxNvidia
            && node.via_ssh_host.is_none()
            && node.peer_alias.is_none()
            && node.pause_window_file.is_none()
            && node.gpu_pci_bus_id.is_none()
            && node.gpu_index.unwrap_or(0) == 0,
    )?;
    let layout =
        queue::ensure_target_layout(cfg.effective_lock_dir(), cfg.lock_group.as_deref(), target)
            .map_err(Error::other)?;
    let _lock = memory::locked_file(&layout.state_dir.join("guest-bridge.lock"), true, 0o600)?;
    let orphan = load::<Grant>(&fence(cfg, target))?;
    require(orphan.as_ref().is_none_or(|g| g.scoped(owner, target)))?;
    let mut ssh = tokio::process::Command::new("/usr/bin/ssh")
        .args([
            "-T",
            "-a",
            "-x",
            "-S",
            "none",
            "-oBatchMode=yes",
            "-oClearAllForwardings=yes",
            "-oStrictHostKeyChecking=yes",
            "-oConnectTimeout=5",
            "-l",
            ssh_user,
            "--",
            ssh_host,
            "/usr/local/libexec/keel guest relay",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .kill_on_drop(true)
        .spawn()?;
    let mut input = BufReader::new(ssh.stdout.take().unwrap());
    let mut output = ssh.stdin.take().unwrap();
    send(&mut output, &orphan).await?;
    let receipt: Option<Grant> = timeout(Duration::from_secs(30), receive(&mut input)).await??;
    confirm(cfg, target, owner, receipt.as_ref())?;
    let mut bridge = Bridge::new(target, owner);
    loop {
        let offer = timeout(LINK_TIMEOUT, receive(&mut input)).await??;
        let reply = bridge.poll(cfg, offer)?;
        timeout(LINK_TIMEOUT, send(&mut output, &reply)).await??;
    }
}
