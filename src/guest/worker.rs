use super::{
    relay::{self, Client, End},
    *,
};
use std::{process::Stdio, sync::Arc};
use tokio::{
    process::Command,
    sync::oneshot,
    time::{timeout, Instant},
};

const DOCKER: &str = "/usr/bin/docker";
const SMI: &str = "/usr/bin/nvidia-smi";
const MARKER: &str = "dirty.json";
const LIMIT: usize = 1_000_000;

#[derive(Serialize, Deserialize)]
struct Dirty {
    grant: Grant,
    cid: Option<String>,
    runtime: Option<Identity>,
}
#[derive(Serialize, Deserialize)]
struct Identity {
    pid: u32,
    birth: String,
    cgroup: String,
}

fn command(program: &str) -> Command {
    let mut cmd = Command::new(program);
    cmd.env_clear()
        .env("PATH", "/usr/bin:/bin")
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    cmd
}
async fn query(program: &str, args: &[&str]) -> io::Result<String> {
    let out = timeout(Duration::from_secs(3), command(program).args(args).output()).await??;
    require(out.status.success())?;
    String::from_utf8(out.stdout).map_err(Error::other)
}
fn labels(g: &Grant) -> [String; 2] {
    [
        format!("keel.guest.job={}", g.job.handle),
        format!("keel.guest.generation={}", g.generation),
    ]
}
fn docker_args(g: &Grant, image: &str, argv: &[String]) -> Vec<String> {
    let [job, generation] = labels(g);
    let mut args: Vec<String> = [
        "create",
        "--rm",
        "--pull=never",
        "--network=none",
        "--ipc=private",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--pids-limit=256",
        "--cpus=6",
        "--shm-size=512m",
        "--log-driver=none",
        "--user=65534:65534",
        "--workdir=/work",
        "--env=HOME=/output",
        "--tmpfs=/output:rw,nosuid,nodev,size=512m,uid=65534,gid=65534,mode=0700",
        "--tmpfs=/tmp:rw,nosuid,nodev,size=256m,mode=1777",
        "--ulimit=core=0:0",
        "--env=NVIDIA_VISIBLE_DEVICES=void",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    let bytes = u64::from(g.job.ram_gb) * 1_000_000_000;
    args.extend([
        format!("--memory={bytes}"),
        format!("--memory-swap={bytes}"),
        format!("--label={job}"),
        format!("--label={generation}"),
        format!("--name=keel-guest-{}", g.generation),
        format!("--mount=type=bind,src={ROOT}/snapshot,dst=/work,readonly,bind-recursive=disabled"),
    ]);
    if g.job.kind == Kind::Gpu {
        args.extend([
            "--device".into(),
            "nvidia.com/gpu=0".into(),
            "--env".into(),
            "NVIDIA_DRIVER_CAPABILITIES=compute,utility".into(),
            "--env=CUDA_VISIBLE_DEVICES=0".into(),
        ]);
    }
    args.extend(["--entrypoint".into(), argv[0].clone(), image.into()]);
    args.extend_from_slice(&argv[1..]);
    args
}

fn idle_memory(raw: &str, threshold: u64) -> bool {
    let Some((used, total)) = raw.trim().split_once(',') else {
        return false;
    };
    match (used.trim(), total.trim()) {
        // Unified-memory NVIDIA GPUs report [N/A] for aggregate VRAM counters. Still require
        // a successful, empty, indexed compute-app query and host MemAvailable below.
        ("[N/A]", "[N/A]") | ("N/A", "N/A") => true,
        (u, t) => {
            matches!((u.parse::<u64>(),t.parse::<u64>()),(Ok(used),Ok(total)) if total>0 && used<=total && (threshold==0 || used<=threshold))
        }
    }
}
async fn gpu_idle(g: &Grant) -> io::Result<()> {
    if g.job.kind == Kind::Cpu {
        return Ok(());
    }
    let mem = query(
        SMI,
        &[
            "-i",
            "0",
            "--query-gpu=memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
    )
    .await?;
    let apps = query(
        SMI,
        &[
            "-i",
            "0",
            "--query-compute-apps=pid",
            "--format=csv,noheader,nounits",
        ],
    )
    .await?;
    require(idle_memory(&mem, g.external_mb) && apps.trim().is_empty())
}
async fn matching(d: &Dirty, policy: &Policy) -> io::Result<Option<String>> {
    require(d.grant.scoped(&policy.owner, &policy.target))?;
    let [job, generation] = labels(&d.grant);
    let ids = query(
        DOCKER,
        &[
            "ps",
            "-aq",
            "--no-trunc",
            "--filter",
            &format!("label={job}"),
            "--filter",
            &format!("label={generation}"),
        ],
    )
    .await?;
    let id = ids.trim();
    if id.is_empty() {
        return Ok(None);
    }
    require(hex(id, 64) && d.cid.as_ref().is_none_or(|expected| expected == id))?;
    Ok(Some(id.into()))
}
async fn remove(d: &Dirty, policy: &Policy) -> io::Result<()> {
    if let Some(id) = matching(d, policy).await? {
        // The labels and the durable generation must both match. Never use
        // a PID, a prefix or the guest-visible handle as a Docker target.
        let _ = query(DOCKER, &["rm", "-f", &id]).await;
        require(matching(d, policy).await?.is_none())?;
    }
    Ok(())
}
fn empty_cgroup(cid: &str) -> io::Result<()> {
    require(hex(cid, 64))?;
    let base = Path::new("/sys/fs/cgroup/system.slice");
    require(base.is_dir())?;
    let scope = base.join(format!("docker-{cid}.scope"));
    if scope.try_exists()? {
        require(
            fs::read_to_string(scope.join("cgroup.events"))?
                .lines()
                .any(|l| l == "populated 0"),
        )?;
    }
    Ok(())
}
async fn identify(cid: &str) -> io::Result<Option<Identity>> {
    let raw = query(DOCKER, &["inspect", "--format", "{{.State.Pid}}", cid]).await?;
    let pid: u32 = raw.trim().parse().map_err(Error::other)?;
    if pid == 0 {
        return Ok(None);
    }
    let birth = crate::telemetry::proc_birth(pid);
    let cgroup = fs::read_to_string(format!("/proc/{pid}/cgroup"))?;
    require(!birth.is_empty() && cgroup.trim() == format!("0::/system.slice/docker-{cid}.scope"))?;
    Ok(Some(Identity { pid, birth, cgroup }))
}

// Only the relay, holding its singleton lock, may issue a clean receipt.
// A process crash at any earlier point leaves both write-ahead fences intact.
pub(super) async fn reconcile(
    root: &Path,
    policy: &Policy,
    expected: Option<&Grant>,
) -> io::Result<()> {
    let path = root.join(MARKER);
    let dirty = load::<Dirty>(&path)?;
    if let Some(d) = &dirty {
        require(expected == Some(&d.grant))?;
        remove(d, policy).await?;
        if let Some(cid) = &d.cid {
            empty_cgroup(cid)?;
        }
        if let Some(id) = &d.runtime {
            require(!crate::telemetry::is_lease_pid_alive(id.pid, &id.birth))?;
        }
    }
    let all = query(
        DOCKER,
        &[
            "ps",
            "-aq",
            "--no-trunc",
            "--filter",
            "label=keel.guest.job",
        ],
    )
    .await?;
    require(all.trim().is_empty())?;
    if let Some(g) = expected {
        require(g.scoped(&policy.owner, &policy.target))?;
        gpu_idle(g).await?;
    }
    let snapshot = root.join("snapshot");
    if snapshot.try_exists()? {
        fs::remove_dir_all(snapshot)?;
    }
    if dirty.is_some() {
        clear(&path)?;
    }
    Ok(())
}

fn memory_kb(mem: &str, field: &str) -> Option<u64> {
    let mut fields = mem
        .lines()
        .find_map(|s| s.strip_prefix(field))?
        .split_whitespace();
    let value = fields.next()?.parse().ok()?;
    (fields.next() == Some("kB") && fields.next().is_none()).then_some(value)
}
fn above_floor(mem: &str, floor: Option<u64>) -> bool {
    let (Some(total), Some(available)) =
        (memory_kb(mem, "MemTotal:"), memory_kb(mem, "MemAvailable:"))
    else {
        return false;
    };
    total > 0
        && available <= total
        && match floor {
            Some(kb) => available >= kb,
            None => {
                u128::from(available) * 100
                    >= u128::from(total) * u128::from(crate::config::DEFAULT_FREE_RAM_PCT)
            }
        }
}
fn safe_memory(policy: &Policy) -> bool {
    fs::read_to_string("/proc/meminfo").is_ok_and(|s| above_floor(&s, policy.floor_kb))
}
pub(super) fn beat(root: &Path, name: &str) -> io::Result<()> {
    fs::File::options()
        .create(true)
        .write(true)
        .truncate(false)
        .open(root.join(name))?
        .set_modified(std::time::SystemTime::now())
}
fn fresh(root: &Path, name: &str, seconds: u64) -> bool {
    fs::metadata(root.join(name))
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.elapsed().ok())
        .is_some_and(|elapsed| elapsed < Duration::from_secs(seconds))
}
pub(super) fn healthy(root: &Path) -> bool {
    fresh(root, "watchdog", 3)
}
pub(super) fn outcome(root: &Path, g: &Grant) -> io::Result<Option<End>> {
    Ok(load::<(String, End)>(&root.join("stop.json"))?
        .filter(|(generation, _)| generation == &g.generation)
        .map(|(_, end)| end))
}
fn check(root: &Path, policy: &Policy, g: &Grant) -> io::Result<()> {
    require(
        healthy(root)
            && fresh(root, "relay", 5)
            && now() < g.until
            && safe_memory(policy)
            && outcome(root, g)?.is_none(),
    )
}
fn stop_reason(prior: Option<End>, safe: bool, expired: bool, connected: bool) -> Option<End> {
    // A transient recovery must not cancel a failed removal for this generation.
    prior.or(if !safe {
        Some(End::OomGuard)
    } else if expired {
        Some(End::Expired)
    } else if !connected {
        Some(End::LostBridge)
    } else {
        None
    })
}
pub(super) async fn watchdog(policy: &Policy) -> io::Result<()> {
    let root = Path::new(ROOT);
    let _lock = crate::memory::locked_file(&root.join("watchdog.lock"), true, 0o600)?;
    let mut tick = tokio::time::interval(Duration::from_secs(1));
    loop {
        tick.tick().await;
        let safe = safe_memory(policy);
        if safe {
            beat(root, "watchdog")?;
        }
        let Some(d) = load::<Dirty>(&root.join(MARKER))? else {
            continue;
        };
        let prior = outcome(root, &d.grant)?;
        let Some(end) = stop_reason(prior, safe, now() >= d.grant.until, fresh(root, "relay", 5))
        else {
            continue;
        };
        if prior.is_none() {
            if end == End::OomGuard {
                eprintln!("[keel-guest] oom_guard: host MemAvailable low or unavailable; stopping guest worker");
            }
            if save(&root.join("stop.json"), &(&d.grant.generation, end)).is_err() {
                eprintln!("[keel-guest] cannot record guard stop");
            }
        }
        if remove(&d, policy).await.is_err() {
            eprintln!("[keel-guest] removal unverified; retaining fence");
        }
    }
}

async fn launch(
    root: &'static Path,
    policy: &Policy,
    d: &mut Dirty,
    argv: Vec<String>,
    stream: Option<Client>,
) -> io::Result<End> {
    let g = &d.grant;
    check(root, policy, g)?;
    // Reject image-declared anonymous volumes: Docker would create uncapped
    // writable host storage despite a read-only root filesystem.
    let volumes = query(
        DOCKER,
        &[
            "image",
            "inspect",
            "--format",
            "{{json .Config.Volumes}}",
            &policy.image,
        ],
    )
    .await?;
    require(matches!(volumes.trim(), "null" | "{}"))?;
    let args = docker_args(g, &policy.image, &argv);
    let id = query(DOCKER, &args.iter().map(String::as_str).collect::<Vec<_>>()).await?;
    let cid = id.trim();
    require(hex(cid, 64))?;
    d.cid = Some(cid.into());
    save(&root.join(MARKER), d)?;
    require(matching(d, policy).await?.as_deref() == Some(cid))?;
    gpu_idle(g).await?;
    check(root, policy, g)?;
    let mut child = command(DOCKER)
        .args(["start", "-a", cid])
        .stdout(Stdio::piped())
        .spawn()?;
    let mut stdout = child.stdout.take().unwrap();
    let drain = async {
        let mut bytes = [0; 2048];
        let mut remaining = LIMIT;
        loop {
            let n = stdout.read(&mut bytes).await?;
            if n == 0 {
                break;
            }
            require(n <= remaining)?;
            remaining -= n;
            relay::output(&stream, &bytes[..n])?;
        }
        Ok::<_, Error>(if child.wait().await?.success() {
            End::Succeeded
        } else {
            End::Failed
        })
    };
    tokio::pin!(drain);
    // A very short command may already be gone by the first inspection.
    loop {
        tokio::select! {
            result=&mut drain => return result,
            _=tokio::time::sleep(Duration::from_millis(100)) => {
                match identify(cid).await {
                    Ok(Some(runtime)) => {d.runtime=Some(runtime); save(&root.join(MARKER),d)?; return drain.await;}
                    Ok(None) => {},
                    Err(e) => {if matching(d, policy).await?.is_some(){return Err(e);} return drain.await;}
                }
            }
        }
    }
}

pub(super) async fn execute(
    root: &'static Path,
    policy: Arc<Policy>,
    grant: Grant,
    workspace: String,
    argv: Vec<String>,
    stream: Option<Client>,
    mut stop: oneshot::Receiver<End>,
) -> io::Result<End> {
    let mut dirty = Dirty {
        grant,
        cid: None,
        runtime: None,
    };
    save(&root.join(MARKER), &dirty)?;
    let until =
        Instant::now() + Duration::from_secs(dirty.grant.until.saturating_sub(now()).max(0) as u64);
    // A blocking copy cannot be aborted by dropping its JoinHandle. Join it
    // before cancellation can free the path for another generation.
    let copied = tokio::task::spawn_blocking(move || {
        let dir = snapshot::directory(Path::new(relay::WORKSPACE), &workspace)?;
        snapshot::copy(dir, &root.join("snapshot"))
    })
    .await?;
    let end = if copied.is_err() {
        End::Failed
    } else {
        tokio::select! {
            biased;
            signal=&mut stop => signal.unwrap_or(End::LostBridge),
            _=tokio::time::sleep_until(until) => End::Expired,
            result=launch(root,&policy,&mut dirty,argv,stream) => result.unwrap_or(End::Failed),
        }
    };
    reconcile(root, &policy, Some(&dirty.grant)).await?;
    Ok(outcome(root, &dirty.grant)?.unwrap_or(end))
}

#[cfg(test)]
#[path = "worker_tests.rs"]
mod tests;
