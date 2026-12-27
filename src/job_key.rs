//! Per-account job identity for opt-in duplicate protection across run/enqueue and restarts.
use crate::config::KeelConfig;
use crate::jobs::JobStore;
use crate::memory::locked_file;
use crate::queue::{ensure_subdir, is_valid_lease_id, pgroup_alive};
use crate::telemetry::{atomic_write, proc_birth, proc_identity_for};
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::ErrorKind;
use std::os::unix::io::{AsRawFd, RawFd};
use std::path::{Path, PathBuf};

#[derive(Deserialize, Serialize)]
struct Claim {
    lease_id: String,
    durable: bool,
    child: Option<(u32, String)>,
}

pub(crate) struct KeyGuard {
    file: File,
    path: PathBuf,
    claim: Claim,
}

pub(crate) fn hash(key: &str) -> Result<String, String> {
    if key.trim().is_empty() || key.len() > 256 || key.chars().any(char::is_control) {
        return Err("--job-key must be 1–256 bytes with no control characters".into());
    }
    Ok(crate::sha256_hex(key.as_bytes()))
}

fn path_exists(path: &Path) -> Result<bool, String> {
    match fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(false),
        Err(e) => Err(format!("cannot verify prior job-key claim: {e}")),
    }
}

impl KeyGuard {
    pub(crate) fn acquire(
        cfg: &KeelConfig,
        hash: &str,
        lease_id: &str,
        durable: bool,
        attach: bool,
    ) -> Result<Self, String> {
        const BUSY: &str = "duplicate job key: an earlier job is queued or still running";
        if hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("invalid stored job-key hash".into());
        }
        let dir = ensure_subdir(
            cfg.effective_lock_dir(),
            cfg.lock_group.as_deref(),
            "job-keys",
            0o2775,
            true,
        )?;
        let uid = unsafe { libc::getuid() };
        let path = dir.join(format!("{uid}-{hash}.json"));
        // Never wait behind a running child that inherited the previous waiter's lock.
        let file = locked_file(&path.with_extension("lock"), true, 0o600).map_err(|e| {
            if e.kind() == ErrorKind::WouldBlock {
                BUSY.into()
            } else {
                format!("cannot lock job key: {e}")
            }
        })?;
        match fs::read(&path) {
            Ok(raw) => {
                let prev: Claim =
                    serde_json::from_slice(&raw).map_err(|_| "invalid prior job-key claim")?;
                if !is_valid_lease_id(&prev.lease_id) {
                    return Err("invalid prior job-key lease".into());
                }
                // An attaching waiter must not erase a running child's identity before
                // claim_durable_job has checked that the durable lease is still queued.
                if attach {
                    if prev.lease_id != lease_id || !prev.durable {
                        return Err(BUSY.into());
                    }
                    return Ok(Self {
                        file,
                        path,
                        claim: prev,
                    });
                }
                if let Some((pid, birth)) = &prev.child {
                    // When the leader exits, the process group can still contain descendants.
                    if (birth.is_empty()
                        || proc_identity_for(*pid, birth).is_none_or(|(_, _, b)| b == *birth))
                        && i32::try_from(*pid).is_ok_and(|pid| pid > 1 && pgroup_alive(pid))
                    {
                        return Err(BUSY.into());
                    }
                }
                let scope = cfg
                    .effective_lock_dir()
                    .join("remote-scopes")
                    .join(format!("{}.json", prev.lease_id));
                if path_exists(&scope)? {
                    return Err(BUSY.into());
                }
                if prev.durable {
                    let store = JobStore::at(cfg);
                    if path_exists(&store.record_path(&prev.lease_id))?
                        && store
                            .load(&prev.lease_id)
                            .is_none_or(|job| !job.record.state.is_terminal())
                    {
                        return Err(BUSY.into());
                    }
                }
            }
            Err(e) if e.kind() == ErrorKind::NotFound && !attach => {}
            Err(e) => return Err(format!("cannot read prior job-key claim: {e}")),
        }
        let guard = Self {
            file,
            path,
            claim: Claim {
                lease_id: lease_id.into(),
                durable,
                child: None,
            },
        };
        guard.save()?;
        Ok(guard)
    }

    pub(crate) fn fd(&self) -> RawFd {
        self.file.as_raw_fd()
    }

    pub(crate) fn record_child(&mut self, pid: u32) -> Result<(), String> {
        self.claim.child = Some((pid, proc_birth(pid)));
        self.save()
    }

    fn save(&self) -> Result<(), String> {
        let bytes = serde_json::to_vec(&self.claim).map_err(|e| e.to_string())?;
        atomic_write(&self.path, &bytes, 0o600)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::process::CommandExt;

    /// Take a key that was just freed. Parallel tests fork constantly; a sibling caught between
    /// fork and exec briefly shares the key lock, so the first try may still be refused.
    fn acquire_freed(cfg: &KeelConfig, key: &str, lease_id: &str, attach: bool) -> KeyGuard {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            match KeyGuard::acquire(cfg, key, lease_id, attach, attach) {
                Ok(guard) => return guard,
                Err(e) => assert!(std::time::Instant::now() < deadline, "key never freed: {e}"),
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    }

    #[test]
    fn durable_attach_refuses_an_owned_key_without_waiting_for_its_holder() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = KeelConfig {
            lock_dir: tmp.path().join("locks"),
            ..Default::default()
        };
        let key = hash("same-job").unwrap();
        let lease_id = "keel-0000000000000001";
        let guard = KeyGuard::acquire(&cfg, &key, lease_id, true, false).unwrap();
        let (send, receive) = std::sync::mpsc::channel();
        let waiter = std::thread::spawn(move || {
            let result = KeyGuard::acquire(&cfg, &key, lease_id, true, true);
            send.send(result.err()).unwrap();
        });
        let result = receive.recv_timeout(std::time::Duration::from_secs(2));
        drop(guard);
        waiter.join().unwrap();
        assert!(result.unwrap().unwrap().contains("duplicate job key"));
    }

    #[test]
    fn late_durable_waiter_does_not_clear_a_live_child_without_its_lock_fd() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = KeelConfig {
            lock_dir: tmp.path().join("locks"),
            ..Default::default()
        };
        let key = hash("same-job").unwrap();
        let original = "keel-0000000000000001";
        let retry = "keel-0000000000000002";
        let mut child = std::process::Command::new("/bin/sleep")
            .arg("30")
            .process_group(0)
            .spawn()
            .unwrap();
        let mut guard = KeyGuard::acquire(&cfg, &key, original, true, false).unwrap();
        guard.record_child(child.id()).unwrap();
        drop(guard);
        drop(acquire_freed(&cfg, &key, original, true));
        let denied = KeyGuard::acquire(&cfg, &key, retry, false, false).err();
        child.kill().unwrap();
        child.wait().unwrap();
        assert!(denied.unwrap().contains("duplicate job key"));
        acquire_freed(&cfg, &key, retry, false);
    }
}
