//! The SSH channel carries resource requests and lease capabilities, never guest
//! argv, paths or output. The only guest-facing listener is on the Linux host.
mod bridge;
mod relay;
mod snapshot;
mod worker;

use super::KeelConfig;
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::{
    fs,
    io::{self, Error, Read},
    path::Path,
    time::Duration,
};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncReadExt, AsyncWrite, AsyncWriteExt};

pub(super) use bridge::check_fence;
const DEFAULT_OWNER: &str = "guest";
const DEFAULT_SSH_USER: &str = "keel-guest";
const DEFAULT_SOCKET: &str = "/run/keel-guest/guest.sock";
const DEFAULT_LEDGER: &str = "guest.json";
const ROOT: &str = "/var/lib/keel-guest";
const QUEUE_LIMIT: i64 = 25 * 60;
const _: () = assert!(QUEUE_LIMIT < crate::scheduler::AGING_PROMOTE_SECS as i64);
const LINK_TIMEOUT: Duration = Duration::from_secs(5);
const FRAME: u64 = 16_384;

#[derive(clap::Subcommand)]
pub enum Command {
    /// Controller host: open one outbound SSH session to the guest host (restart on failure)
    Bridge {
        /// Configured Linux NVIDIA node target name (defaults to `[guest].target` in keel.toml)
        #[arg(long)]
        target: Option<String>,
        /// Lease owner label recorded for guest jobs (defaults to `[guest].owner` or `guest`)
        #[arg(long)]
        owner: Option<String>,
        /// Restricted SSH account on the guest host (defaults to `[guest].ssh_user` or `keel-guest`)
        #[arg(long)]
        ssh_user: Option<String>,
    },
    /// Linux only: forced SSH command for the dedicated keel-guest user
    Relay,
    /// Linux only: independent one-second host memory and worker deadman
    Watchdog,
}

impl Command {
    pub async fn run(self, cfg: &KeelConfig) -> Result<(), String> {
        let result = match self {
            Self::Bridge {
                target,
                owner,
                ssh_user,
            } => {
                let target = target.or_else(|| cfg.guest.target.clone()).ok_or_else(|| {
                    "missing guest target (pass --target <node> or set [guest].target in keel.toml)"
                        .to_string()
                })?;
                let owner = owner
                    .or_else(|| cfg.guest.owner.clone())
                    .unwrap_or_else(|| DEFAULT_OWNER.to_string());
                let ssh_user = ssh_user
                    .or_else(|| cfg.guest.ssh_user.clone())
                    .unwrap_or_else(|| DEFAULT_SSH_USER.to_string());
                if !is_safe_guest_owner(&owner) {
                    return Err(format!("invalid guest owner '{owner}'"));
                }
                if !crate::config::is_safe_ssh_host_token(&ssh_user) {
                    return Err(format!("invalid guest ssh_user '{ssh_user}'"));
                }
                bridge::run(cfg, &target, &owner, &ssh_user).await
            }
            _ if !cfg!(target_os = "linux") => {
                return Err("guest relay and watchdog require Linux".into())
            }
            Self::Relay => relay::run(Policy::load()?).await,
            Self::Watchdog => worker::watchdog(&Policy::load()?).await,
        };
        result.map_err(|e| e.to_string())
    }
}

pub(super) fn is_safe_guest_owner(owner: &str) -> bool {
    let b = owner.as_bytes();
    (1..=48).contains(&b.len())
        && b[0].is_ascii_alphanumeric()
        && b.iter()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b':' | b'-' | b'_' | b'.'))
}

fn is_safe_ledger_name(name: &str) -> bool {
    let b = name.as_bytes();
    (1..=64).contains(&b.len())
        && b[0].is_ascii_alphanumeric()
        && !name.contains("..")
        && b.iter()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_' | b'.'))
}

fn is_safe_socket_path(path: &str) -> bool {
    let p = Path::new(path);
    p.is_absolute()
        && path.len() <= 104
        && !path.contains('\0')
        && p.components()
            .all(|c| !matches!(c, std::path::Component::ParentDir))
        && p.parent().is_some_and(|parent| parent != Path::new("/"))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Policy {
    mapped_uid: u32,
    image: String,
    target: String,
    #[serde(default = "default_owner")]
    owner: String,
    #[serde(default = "default_socket")]
    socket: String,
    #[serde(default = "default_ledger")]
    ledger: String,
    floor_kb: Option<u64>,
}
fn default_owner() -> String {
    DEFAULT_OWNER.into()
}
fn default_socket() -> String {
    DEFAULT_SOCKET.into()
}
fn default_ledger() -> String {
    DEFAULT_LEDGER.into()
}
impl Policy {
    fn parse(raw: &str) -> Result<Self, String> {
        let policy: Self = toml::from_str(raw).map_err(|_| "invalid guest config")?;
        if policy.mapped_uid < 65536
            || policy.floor_kb == Some(0)
            || !crate::config::is_safe_target_token(&policy.target)
            || !is_safe_guest_owner(&policy.owner)
            || !is_safe_socket_path(&policy.socket)
            || !is_safe_ledger_name(&policy.ledger)
            || !policy
                .image
                .strip_prefix("sha256:")
                .is_some_and(|s| hex(s, 64))
        {
            return Err(
                "require mapped host UID (>= 65536), safe target/owner/socket/ledger, positive floor, and pinned Docker image ID".into(),
            );
        }
        Ok(policy)
    }

    fn load() -> Result<Self, String> {
        let raw = fs::read_to_string("/etc/keel-guest.toml").map_err(|e| e.to_string())?;
        Self::parse(&raw)
    }
}

fn now() -> i64 {
    chrono::Utc::now().timestamp()
}
fn hex(s: &str, len: usize) -> bool {
    s.len() == len
        && s.bytes()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
}
fn nonce() -> io::Result<String> {
    let mut bytes = [0; 16];
    fs::File::open("/dev/urandom")?.read_exact(&mut bytes)?;
    Ok(format!("{:032x}", u128::from_be_bytes(bytes)))
}
fn require(condition: bool) -> io::Result<()> {
    if condition {
        Ok(())
    } else {
        Err(Error::other("guest safety check failed"))
    }
}
fn load<T: DeserializeOwned>(path: &Path) -> io::Result<Option<T>> {
    match fs::read(path) {
        Ok(b) => Ok(Some(serde_json::from_slice(&b)?)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}
fn save(path: &Path, value: &impl Serialize) -> io::Result<()> {
    crate::telemetry::atomic_write(path, &serde_json::to_vec(value)?, 0o600)
        .map_err(Error::other)?;
    fs::File::open(path.parent().unwrap())?.sync_all()
}
fn clear(path: &Path) -> io::Result<()> {
    fs::remove_file(path)?;
    fs::File::open(path.parent().unwrap())?.sync_all()
}
async fn receive<T: DeserializeOwned>(r: &mut (impl AsyncBufRead + Unpin)) -> io::Result<T> {
    let mut bytes = Vec::new();
    r.take(FRAME).read_until(b'\n', &mut bytes).await?;
    require(bytes.last() == Some(&b'\n'))?;
    Ok(serde_json::from_slice(&bytes)?)
}
async fn send(w: &mut (impl AsyncWrite + Unpin), msg: &impl Serialize) -> io::Result<()> {
    let mut data = serde_json::to_vec(msg)?;
    data.push(b'\n');
    require(data.len() <= FRAME as usize)?;
    w.write_all(&data).await?;
    w.flush().await
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Kind {
    Cpu,
    Gpu,
}
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    handle: String,
    kind: Kind,
    ram_gb: u8,
    seconds: u16,
    expires: i64,
}
impl Request {
    fn valid(&self, at: i64) -> bool {
        hex(&self.handle, 32)
            && matches!(self.ram_gb, 4 | 8 | 16 | 32 | 48 | 64)
            && (1..=3600).contains(&self.seconds)
            && (1..=QUEUE_LIMIT).contains(&self.expires.saturating_sub(at))
    }
}
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Grant {
    owner: String,
    target: String,
    job: Request,
    lease: String,
    generation: String,
    until: i64,
    external_mb: u64,
}
impl Grant {
    fn scoped(&self, expected_owner: &str, expected_target: &str) -> bool {
        self.owner == expected_owner
            && self.target == expected_target
            && hex(&self.job.handle, 32)
            && super::is_valid_lease_id(&self.lease)
            && hex(&self.generation, 32)
    }
    fn accepts(&self, job: &Request, at: i64, expected_owner: &str, expected_target: &str) -> bool {
        self.scoped(expected_owner, expected_target)
            && &self.job == job
            && job.valid(at)
            && (1..=i64::from(job.seconds)).contains(&self.until.saturating_sub(at))
    }
}
#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum State {
    Free,
    Busy,
    Held,
    Unknown,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Offer {
    pending: Option<Request>,
    active: Option<Grant>,
    cleaned: Option<Grant>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Reply {
    state: State,
    position: Option<usize>,
    grant: Option<Grant>,
}

#[cfg(test)]
mod tests;
