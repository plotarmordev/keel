use super::*;

const NOW: i64 = 1_000_000;

fn ticket(id: &str, cores: u32, seq: u64, since: Option<i64>) -> TicketMeta {
    TicketMeta {
        ticket: format!("{seq:020}-1-1-00000000.json"),
        seq,
        target: "host".into(),
        owner: "tester".into(),
        priority: Some(Priority::P1),
        ram_gb: 0.0,
        gpu_mode: GpuMode::None,
        interruptible: false,
        pid: 0,
        child_pid: None,
        uid: 0,
        user: String::new(),
        birth: String::new(),
        created_at: NOW as f64,
        lease_id: Some(id.into()),
        auto_place: false,
        cpu: CpuRequest::Cores(cores),
        cmd: Vec::new(),
        cpu_since: since,
    }
}

fn pool(schedulable: u32, idle: Option<f64>) -> CpuPool {
    CpuPool {
        cores: schedulable + 6,
        schedulable,
        idle,
        sampled_at: NOW,
    }
}

fn node_pool(cores: u32, edit: impl Fn(&mut NodeConfig)) -> CpuPool {
    let mut cfg = KeelConfig::default();
    edit(&mut cfg.nodes[0]);
    let reading = CpuReading {
        cores,
        idle: None,
        load_1m: None,
        sampled_at: NOW,
    };
    CpuPool::new(&cfg, &cfg.nodes[0], Some(reading)).unwrap()
}

#[test]
fn capacity_follows_the_host_and_its_limits() {
    // (cores, schedulable = `all`, `auto`): a mini, a Spark and a Studio among them.
    for (cores, all, auto) in [
        (1, 1, 1),
        (2, 1, 1),
        (3, 1, 1),
        (4, 2, 1),
        (8, 6, 1),
        (10, 8, 2),
        (20, 18, 4),
        (21, 18, 4),
        (36, 32, 8),
        (128, 115, 28),
    ] {
        let pool = node_pool(cores, |_| ());
        assert_eq!(pool.schedulable, all, "{cores} cores");
        assert_eq!(CpuRequest::All.resolve(all), Some(all));
        assert_eq!(CpuRequest::Auto.resolve(all), Some(auto), "{cores} cores");
        assert_eq!(CpuRequest::Cores(all).resolve(all), Some(all));
        assert_eq!(CpuRequest::Cores(all + 1).resolve(all), None);
        assert_eq!(CpuRequest::Cores(u32::MAX).resolve(all), None);
    }
    assert_eq!(node_pool(36, |n| n.cpu_cores = Some(8)).schedulable, 6);
    assert_eq!(node_pool(8, |n| n.cpu_cores = Some(36)).cores, 8);
    assert_eq!(
        node_pool(36, |n| n.min_free_cpu_pct = Some(0.0)).schedulable,
        36
    );
    assert_eq!(
        node_pool(36, |n| n.min_free_cpu_pct = Some(15.0)).schedulable,
        30
    );
    assert_eq!(
        node_pool(36, |n| n.min_free_cpu_cores = Some(1)).schedulable,
        35
    );
    assert_eq!(
        node_pool(4, |n| n.min_free_cpu_cores = Some(99)).schedulable,
        1
    );

    // Without a reading only `cpu_cores` can say; two GPUs of one host share the tighter limits.
    let mut cfg = KeelConfig::default();
    assert_eq!(CpuPool::new(&cfg, &cfg.nodes[0], None), None);
    let mut second = cfg.nodes[0].clone();
    second.lock_target = "gpu1".into();
    second.min_free_cpu_cores = Some(10);
    cfg.nodes.push(second);
    cfg.nodes[0].cpu_cores = Some(20);
    let pool = CpuPool::new(&cfg, &cfg.nodes[0], None).unwrap();
    assert_eq!((pool.cores, pool.schedulable), (20, 10));
}

#[test]
fn requests_parse_strictly_and_round_trip() {
    for (raw, want) in [
        ("0", CpuRequest::Cores(0)),
        ("007", CpuRequest::Cores(7)),
        (" 8 ", CpuRequest::Cores(8)),
        ("AUTO", CpuRequest::Auto),
        ("all", CpuRequest::All),
    ] {
        assert_eq!(raw.parse(), Ok(want), "{raw}");
        let json = serde_json::to_string(&want).unwrap();
        assert_eq!(serde_json::from_str::<CpuRequest>(&json).unwrap(), want);
    }
    for raw in [
        "",
        "2.5",
        "-1",
        "+4",
        "1e3",
        "4294967296",
        "half",
        "8 cores",
    ] {
        assert!(raw.parse::<CpuRequest>().is_err(), "{raw}");
    }
}

#[test]
fn load_delays_the_head_but_never_lets_smaller_jobs_pass_it() {
    let verify = |pool: &CpuPool, queue: &[TicketMeta], id: &str, now: i64| {
        verify_cpu_budget(pool, queue, id, now)
    };
    // 36 cores with 10 busy elsewhere: a 20-core head does not fit beside 8 running cores, and the
    // 2-core job behind it, which would, has to wait as well.
    let old = Some(NOW - 60);
    let queue = [
        ticket("small-0", 8, 1, old),
        ticket("big", 20, 2, None),
        ticket("small-1", 2, 3, None),
    ];
    let busy = pool(30, Some(18.0));
    assert!(verify(&busy, &queue, "big", NOW)
        .unwrap_err()
        .contains("busy"));
    assert!(verify(&busy, &queue, "small-1", NOW).is_err());
    assert!(verify(&pool(30, Some(28.0)), &queue, "big", NOW).is_ok());

    // One long 1-core lease must not hold back a job the budget allows forever.
    let queue = [ticket("long", 1, 1, Some(NOW)), ticket("big", 29, 2, None)];
    let late = |secs| verify(&pool(30, Some(27.0)), &queue, "big", NOW + secs);
    assert!(late(AGING_PROMOTE_SECS as i64 - 1).is_err());
    assert!(late(AGING_PROMOTE_SECS as i64).is_ok());

    // On a saturated host the head starts after the grace period, and only the head.
    let queue = [ticket("a", 4, 1, None), ticket("b", 4, 2, None)];
    let full = pool(30, Some(0.0));
    assert!(verify(&full, &queue, "a", NOW + LOAD_GRACE_SECS - 1).is_err());
    assert!(verify(&full, &queue, "a", NOW + LOAD_GRACE_SECS).is_ok());
    assert!(verify(&full, &queue, "b", NOW + LOAD_GRACE_SECS).is_err());

    // Background ticks do not hold back a job that fits, on one core or on all of them.
    assert!(verify(&pool(1, Some(0.97)), &[ticket("a", 1, 1, None)], "a", NOW).is_ok());
    // Without a measurement only the budget counts.
    assert!(verify(&pool(30, None), &queue, "b", NOW).is_ok());
}

#[test]
fn a_burst_counts_leases_the_idle_sample_has_not_seen() {
    // 16 idle cores: two 7-core jobs start at once, the third waits although the sample still
    // shows 16 idle. Once the first two show up in the sample they no longer count twice.
    let idle = pool(30, Some(16.0));
    let mut queue = [
        ticket("a", 7, 1, None),
        ticket("b", 7, 2, None),
        ticket("c", 7, 3, None),
    ];
    for (i, id) in ["a", "b"].iter().enumerate() {
        verify_cpu_budget(&idle, &queue, id, NOW).unwrap();
        queue[i].cpu_since = Some(NOW);
    }
    assert!(verify_cpu_budget(&idle, &queue, "c", NOW).is_err());
    let later = CpuPool {
        sampled_at: NOW + RAMP_SECS,
        ..idle
    };
    assert!(verify_cpu_budget(&later, &queue, "c", NOW + RAMP_SECS).is_ok());
    // A clock that stepped back leaves start times in the future; they count once, not twice.
    queue[0].cpu_since = Some(NOW + 9_000);
    queue[1].cpu_since = Some(NOW + 9_000);
    assert!(verify_cpu_budget(&idle, &queue, "c", NOW).is_ok());
}

#[test]
fn an_auto_placed_lease_waiting_twice_on_one_host_counts_once() {
    let mut queue = vec![
        ticket("auto", 16, 1, None),
        ticket("auto", 16, 1, None),
        ticket("next", 14, 2, None),
    ];
    assert!(verify_cpu_budget(&pool(30, None), &queue, "auto", NOW).is_ok());
    assert!(verify_cpu_budget(&pool(30, None), &queue, "next", NOW).is_ok());
    queue.remove(0);
    assert!(verify_cpu_budget(&pool(29, None), &queue, "next", NOW).is_err());
    assert!(verify_cpu_budget(&pool(30, None), &queue, "gone", NOW).is_err());
}

#[test]
fn tick_counters_parse_and_wrap() {
    let line = "cpu  100 20 30 800 40 5 5 10 999 999";
    let t = Ticks::parse(line).unwrap();
    assert_eq!((t.idle, t.busy), (840, 170));
    assert_eq!(Ticks::parse("cpu0 1 2 3 4 5 6 7 8"), None);
    assert_eq!(Ticks::parse("cpu  1 2 x 4 5"), None);
    let share = |a: (u32, u32), b: (u32, u32)| {
        let ticks = |(idle, busy)| Ticks { idle, busy };
        ticks(b).idle_share(ticks(a))
    };
    assert_eq!(share((100, 100), (175, 125)), Some(0.75));
    assert_eq!(share((u32::MAX - 24, 10), (50, 35)), Some(0.75));
    assert_eq!(share((5, 5), (5, 5)), None);
    assert_eq!(share((5, 5), (4, 9)), None, "a counter that went backwards");
}

#[test]
fn a_pinned_process_sees_only_the_idle_time_of_its_own_cpus() {
    // CPUs 0, 1 and 8 are busy, 2 and 3 idle: two idle cores on the host, none for a job pinned
    // to the busy three.
    let stat = |busy: u32, idle: u32| {
        format!(
            "cpu  {0} 0 0 {1} 0 0 0 0 0 0\ncpu0 {busy} 0 0 9 0 0 0 0 0 0\ncpu1 {busy} 0 0 9 0 0 0 0 0 0\n\
             cpu2 9 0 0 {idle} 0 0 0 0 0 0\ncpu3 9 0 0 {idle} 0 0 0 0 0 0\n\
             cpu8 {busy} 0 0 9 0 0 0 0 0 0\nintr 12345\n",
            3 * busy + 18,
            2 * idle + 27
        )
    };
    let idle = |allowed: &str| {
        let (before, _) = Ticks::parse_allowed(&stat(100, 100), allowed).unwrap();
        let (after, cpus) = Ticks::parse_allowed(&stat(200, 200), allowed).unwrap();
        (after.idle_share(before).unwrap() * f64::from(cpus), cpus)
    };
    assert_eq!(idle("\t0-1,8"), (0.0, 3));
    assert_eq!(idle("2-3"), (2.0, 2));
    // CPUs that are allowed but offline have no counters and do not count.
    assert_eq!(idle("0-63"), (2.0, 5));
    assert_eq!(Ticks::parse_allowed(&stat(1, 1), "40-41"), None);
}

#[test]
fn remote_section_reads_cores_quota_load_and_idle() {
    let section = "\ncores 20\nonline 20\nload 3.50 2.00 1.00 2/900 4242\n\
        cpu  1000 0 0 9000 0 0 0 0 0 0\ncpu  1100 0 0 9300 0 0 0 0 0 0\nquota max 100000\nquota \n";
    let r = parse_remote_reading(section, NOW).unwrap();
    assert_eq!((r.cores, r.idle, r.load_1m), (20, Some(15.0), Some(3.5)));
    let limited = section.replace("quota max", "quota 650000");
    assert_eq!(parse_remote_reading(&limited, NOW).unwrap().cores, 6);
    // An older collector's probe or a host without /proc: no guess.
    assert_eq!(parse_remote_reading("", NOW), None);
    let blind = parse_remote_reading("cores 8\nonline 8\nload \n", NOW).unwrap();
    assert_eq!((blind.cores, blind.idle, blind.load_1m), (8, None, None));
    assert!(!REMOTE_PROBE.contains('\''), "embedded in single quotes");
}

#[test]
fn this_machine_can_be_measured() {
    let mut meter = LocalMeter::default();
    let first = meter.read().unwrap();
    let online = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) } as f64;
    assert!(first.cores >= 1);
    assert!((0.0..=online).contains(&first.idle.unwrap()));
    assert!(first.load_1m.unwrap() >= 0.0);
    assert_eq!(meter.read(), Some(first), "too soon for a new sample");
}

#[test]
fn thread_hints_stay_within_the_reservation() {
    let env = |cores, set: &[(&str, &str)]| -> Vec<String> {
        let get = |key: &str| {
            set.iter()
                .find(|(k, _)| *k == key)
                .map(|(_, v)| v.to_string())
        };
        thread_env(cores, get).into_iter().map(|(_, v)| v).collect()
    };
    // Order: KEEL_ALLOCATED_CPUS, LEAN_NUM_THREADS, RAYON_NUM_THREADS, CARGO_BUILD_JOBS.
    assert_eq!(env(8, &[]), ["8", "8", "8", "8"]);
    assert_eq!(
        env(1, &[]),
        ["1", "2", "1", "1"],
        "one Lean thread can hang"
    );
    let preset = [
        ("LEAN_NUM_THREADS", "3"),
        ("RAYON_NUM_THREADS", "0"),
        ("CARGO_BUILD_JOBS", "-2"),
    ];
    assert_eq!(env(8, &preset), ["8", "3", "8", "8"]);
    assert_eq!(env(8, &[("CARGO_BUILD_JOBS", "64")]), ["8", "8", "8", "8"]);
    // Sizes handed down by an outer 2-core lease are not the caller's choice.
    let outer = [(ALLOCATED_ENV, "2"), ("RAYON_NUM_THREADS", "2")];
    assert_eq!(env(8, &outer), ["8", "8", "8", "8"]);
}

/// splitmix64
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (x ^ (x >> 31)) % n
    }
}

struct Job {
    ticket: TicketMeta,
    hosts: Vec<usize>,
    /// Held by another gate for long enough to give up its place.
    parked: bool,
    done: bool,
}

impl Job {
    fn waiting(&self) -> bool {
        !self.done && !self.parked && self.ticket.cpu_since.is_none()
    }

    fn running(&self) -> bool {
        !self.done && self.ticket.cpu_since.is_some()
    }

    /// Queue order restated independently: P2 counts as P1 after 30 minutes, then arrival.
    fn rank(&self, now: i64) -> (Priority, u64) {
        let aged = now - self.ticket.created_at as i64 >= 1_800;
        let p = match self.ticket.priority.unwrap() {
            Priority::P2 if aged => Priority::P1,
            p => p,
        };
        (p, self.ticket.seq)
    }
}

/// Schedulable cores of an 8-, a 20- and a 36-core host.
const CAPS: [u32; 3] = [6, 18, 32];

struct World {
    jobs: Vec<Job>,
    now: i64,
    rng: Rng,
    /// Proof that the run reached the interesting cases: held for order, gangs, aged.
    seen: [u32; 3],
}

impl World {
    fn used(&self, host: usize) -> u32 {
        self.jobs
            .iter()
            .filter(|j| j.running() && j.hosts.contains(&host))
            .map(|j| j.ticket.cpu.cores())
            .sum()
    }

    fn fits(&self, job: &Job) -> bool {
        job.hosts
            .iter()
            .all(|&h| self.used(h) + job.ticket.cpu.cores() <= CAPS[h])
    }

    fn arrive(&mut self) {
        let hosts = match self.rng.below(5) {
            0 => vec![0, 1],
            1 => vec![0, 1, 2],
            h => vec![h as usize - 2],
        };
        let cap = hosts.iter().map(|&h| CAPS[h]).min().unwrap();
        let cores = match self.rng.below(4) {
            0 => cap,
            _ => 1 + self.rng.below(cap.into()) as u32,
        };
        let n = self.jobs.len();
        let mut t = ticket(&format!("job-{n}"), cores, n as u64 + 1, None);
        t.priority = Some([Priority::P0, Priority::P1, Priority::P2][self.rng.below(3) as usize]);
        t.created_at = self.now as f64;
        self.jobs.push(Job {
            ticket: t,
            hosts,
            parked: false,
            done: false,
        });
    }

    /// One waiter polls. Every grant is checked against the model's own totals.
    fn poll(&mut self, i: usize) -> bool {
        if !self.jobs[i].waiting() {
            return false;
        }
        let id = self.jobs[i].ticket.lease_id.clone().unwrap();
        let hosts = self.jobs[i].hosts.clone();
        let granted = hosts.iter().all(|&h| {
            let mut queue: Vec<TicketMeta> = self
                .jobs
                .iter()
                .filter(|j| j.hosts.contains(&h) && (j.waiting() || j.running()))
                .map(|j| j.ticket.clone())
                .collect();
            // Directory order is arbitrary.
            for k in (1..queue.len()).rev() {
                queue.swap(k, self.rng.below(k as u64 + 1) as usize);
            }
            sort_queue(&mut queue, self.now);
            verify_cpu_budget(&pool(CAPS[h], None), &queue, &id, self.now).is_ok()
        });
        let me = &self.jobs[i];
        let want = me.ticket.cpu.cores();
        if !granted {
            self.seen[0] += u32::from(self.fits(me));
            return false;
        }
        for &h in &hosts {
            let ahead: u32 = self
                .jobs
                .iter()
                .filter(|j| {
                    j.waiting() && j.hosts.contains(&h) && j.rank(self.now) < me.rank(self.now)
                })
                .map(|j| j.ticket.cpu.cores())
                .sum();
            assert!(
                self.used(h) + want + ahead <= CAPS[h],
                "{id} overcommits host {h} or passes a job ahead of it"
            );
        }
        self.seen[1] += u32::from(hosts.len() > 1);
        self.seen[2] += u32::from(me.ticket.priority != Some(me.rank(self.now).0));
        self.jobs[i].ticket.cpu_since = Some(self.now);
        true
    }

    /// Poll until nobody can start. The first in line must then be running or truly not fit.
    fn settle(&mut self) {
        let n = self.jobs.len();
        loop {
            let first = self.rng.below(n.max(1) as u64) as usize;
            let mut changed = false;
            for k in 0..n {
                changed |= self.poll((first + k) % n);
            }
            if !changed {
                break;
            }
        }
        let waiting = self.jobs.iter().filter(|j| j.waiting());
        if let Some(head) = waiting.min_by_key(|j| j.rank(self.now)) {
            assert!(
                !self.fits(head),
                "{:?} is first and fits, but waits",
                head.ticket.lease_id
            );
        }
    }
}

/// Reproduce one failure with KEEL_CPU_SEED=<seed>.
#[test]
fn seeded_admission_never_overcommits_overtakes_or_stalls() {
    let only: Option<u64> = std::env::var("KEEL_CPU_SEED")
        .ok()
        .map(|s| s.parse().expect("KEEL_CPU_SEED must be a number"));
    let mut seen = [0; 3];
    for seed in only.map_or(0..400, |s| s..s + 1) {
        eprintln!("seed {seed}");
        let mut w = World {
            jobs: Vec::new(),
            now: NOW,
            rng: Rng(seed),
            seen,
        };
        for _ in 0..60 {
            w.now += w.rng.below(400) as i64;
            if w.rng.below(100) < 60 {
                w.arrive();
            }
            for i in 0..w.jobs.len() {
                match (w.jobs[i].running(), w.rng.below(100)) {
                    (true, 0..=14) | (false, 0..=2) => w.jobs[i].done = true,
                    (false, 3..=9) => w.jobs[i].parked = !w.jobs[i].parked,
                    _ => {}
                }
            }
            w.settle();
        }
        // No more arrivals: every job must run, one completion at a time.
        w.jobs.iter_mut().for_each(|j| j.parked = false);
        while w.jobs.iter().any(|j| !j.done) {
            w.settle();
            let running: Vec<usize> = (0..w.jobs.len()).filter(|&i| w.jobs[i].running()).collect();
            assert!(!running.is_empty(), "jobs wait on idle hosts");
            let i = running[w.rng.below(running.len() as u64) as usize];
            w.jobs[i].done = true;
            w.now += 1;
        }
        seen = w.seen;
    }
    assert!(
        only.is_some() || seen.iter().all(|n| *n > 0),
        "the generator no longer reaches the interesting cases: {seen:?}"
    );
}
