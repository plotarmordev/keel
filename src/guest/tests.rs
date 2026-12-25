use super::*;
use std::os::unix::fs::symlink;
use tempfile::tempdir;

pub(super) const TEST_TARGET: &str = "gpu-node-1";
pub(super) const TEST_OWNER: &str = "guest:sandbox";

pub(super) fn test_policy() -> Policy {
    Policy {
        mapped_uid: 100_000,
        image: format!("sha256:{}", "a".repeat(64)),
        target: TEST_TARGET.into(),
        owner: TEST_OWNER.into(),
        socket: DEFAULT_SOCKET.into(),
        ledger: DEFAULT_LEDGER.into(),
        floor_kb: None,
    }
}

pub(super) fn grant(job: Request) -> Grant {
    Grant {
        owner: TEST_OWNER.into(),
        target: TEST_TARGET.into(),
        lease: "keel-0123456789abcdef".into(),
        generation: nonce().unwrap(),
        until: now() + i64::from(job.seconds),
        job,
        external_mb: 2000,
    }
}
pub(super) fn request() -> Request {
    Request {
        handle: nonce().unwrap(),
        kind: Kind::Gpu,
        ram_gb: 8,
        seconds: 60,
        expires: now() + QUEUE_LIMIT,
    }
}
#[test]
fn reject_expiry_promotion_and_resource_overrides() {
    let mut job = request();
    let t = job.expires - QUEUE_LIMIT;
    assert!(job.valid(t));
    assert!(!job.valid(t + QUEUE_LIMIT));
    job.expires = t + crate::scheduler::AGING_PROMOTE_SECS as i64;
    assert!(!job.valid(t));
    job.expires = t + 10;
    for gb in [0, 1, 65, 255] {
        job.ram_gb = gb;
        assert!(!job.valid(t));
    }
    job.ram_gb = 8;
    for secs in [0, 3601, u16::MAX] {
        job.seconds = secs;
        assert!(!job.valid(t));
    }
}
#[test]
fn grant_is_for_one_exact_job_target_tenant_and_deadline() {
    let job = request();
    let mut g = grant(job.clone());
    assert!(g.accepts(&job, now(), TEST_OWNER, TEST_TARGET));
    assert!(!g.accepts(&request(), now(), TEST_OWNER, TEST_TARGET));
    g.until += 100;
    assert!(!g.accepts(&job, now(), TEST_OWNER, TEST_TARGET));
    g.until = now() + 5;
    g.owner = "other".into();
    assert!(!g.accepts(&job, now(), TEST_OWNER, TEST_TARGET));
    g.owner = TEST_OWNER.into();
    g.target = "other".into();
    assert!(!g.accepts(&job, now(), TEST_OWNER, TEST_TARGET));
}

#[test]
fn policy_validates_target_owner_socket_ledger_and_image() {
    let img = format!("sha256:{}", "a".repeat(64));
    let ok = Policy::parse(&format!(
        "mapped_uid = 100000\nimage = \"{img}\"\ntarget = \"gpu-node-1\"\n"
    ))
    .unwrap();
    assert_eq!(ok.owner, DEFAULT_OWNER);
    assert_eq!(ok.socket, DEFAULT_SOCKET);
    assert_eq!(ok.ledger, DEFAULT_LEDGER);
    assert!(Policy::parse(&format!(
        "mapped_uid = 100000\nimage = \"{img}\"\ntarget = \"gpu-node-1\"\nfloor_kb = 0\n"
    ))
    .is_err());

    assert!(Policy::parse(&format!(
        "mapped_uid = 100000\nimage = \"{img}\"\ntarget = \"../bad\"\n"
    ))
    .is_err());
    assert!(Policy::parse(&format!(
        "mapped_uid = 100000\nimage = \"{img}\"\ntarget = \"gpu-node-1\"\nledger = \"../escape.json\"\n"
    ))
    .is_err());
    assert!(Policy::parse(&format!(
        "mapped_uid = 100000\nimage = \"{img}\"\ntarget = \"gpu-node-1\"\nsocket = \"relative.sock\"\n"
    ))
    .is_err());
}
#[tokio::test]
async fn bounded_frames_reject_oversized_and_truncated_messages() {
    let data = format!("{}null\n", " ".repeat(FRAME as usize));
    assert!(receive::<Option<Grant>>(&mut data.as_bytes())
        .await
        .is_err());
    assert!(receive::<Option<Grant>>(&mut &b"null"[..]).await.is_err());
    assert!(receive::<Option<Grant>>(&mut &b"null\n"[..])
        .await
        .unwrap()
        .is_none());
}
#[test]
fn workspace_is_fd_pinned_and_snapshot_is_not_a_live_mount() {
    let tmp = tempdir().unwrap();
    let root = tmp.path();
    fs::create_dir_all(root.join("source/project")).unwrap();
    fs::write(root.join("source/project/data"), b"safe").unwrap();
    let pinned = snapshot::directory(root, "source/project").unwrap();
    fs::rename(root.join("source/project"), root.join("old")).unwrap();
    symlink("..", root.join("source/project")).unwrap();
    assert!(snapshot::directory(root, "source/project").is_err());
    snapshot::copy(pinned, &root.join("copy")).unwrap();
    fs::write(root.join("old/data"), b"changed").unwrap();
    assert_eq!(fs::read(root.join("copy/data")).unwrap(), b"safe");
    symlink("../../outside", root.join("old/link")).unwrap();
    assert!(snapshot::copy(
        snapshot::directory(root, "old").unwrap(),
        &root.join("copy2")
    )
    .is_err());
}
#[test]
fn reject_hardlinked_data() {
    let tmp = tempdir().unwrap();
    let root = tmp.path();
    fs::create_dir(root.join("job")).unwrap();
    fs::write(root.join("outside"), b"private").unwrap();
    fs::hard_link(root.join("outside"), root.join("job/file")).unwrap();
    assert!(snapshot::copy(
        snapshot::directory(root, "job").unwrap(),
        &root.join("snap")
    )
    .is_err());
}
