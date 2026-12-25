use clap::{Parser, Subcommand};
use keel::config::{KeelConfig, ListenerConfig, Priority};
use keel::cpu::CpuRequest;
use keel::gateway;
use keel::queue::{self, EnqueueOptions, GpuMode, RunOptions};
use keel::status;
use keel::telemetry;
use keel::web;
use std::collections::HashMap;
use std::path::PathBuf;
use std::process::ExitCode;
use std::str::FromStr;

#[derive(Parser)]
#[command(
    name = "keel",
    version,
    about = "Lean, device-agnostic and model-agnostic Rust GPU, RAM, and LLM concurrency governor"
)]
struct Cli {
    /// Optional TOML config file path
    #[arg(long, global = true)]
    config: Option<PathBuf>,
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Restricted guest adapter, forced SSH relay and independent host guard
    #[command(subcommand)]
    Guest(queue::guest::Command),
    /// Show live compute status (phone-friendly compact default; --wide for table; --json for agents)
    Status {
        #[arg(long)]
        json: bool,
        #[arg(long)]
        wide: bool,
        #[arg(long)]
        live: bool,
    },
    /// Run the read-only telemetry collector daemon
    Collect {
        #[arg(long, default_value_t = 15)]
        interval: u64,
        #[arg(long)]
        once: bool,
    },
    /// Generate the self-contained static HTML dashboard
    Dashboard {
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        live: bool,
    },
    /// Run the strictly read-only live web dashboard HTTP server
    Web {
        #[arg(long, default_value = "127.0.0.1:18910")]
        bind: String,
        #[arg(long)]
        allow_non_loopback: bool,
    },
    /// Run the priority-aware HTTP/1.1 + SSE streaming inference gateway (zero body logging)
    Gateway {
        #[arg(long)]
        listen: Option<String>,
        #[arg(long)]
        batch_listen: Option<String>,
        #[arg(long)]
        upstream: Option<String>,
        #[arg(long)]
        name: Option<String>,
        #[arg(long)]
        max_slots: Option<usize>,
        #[arg(long)]
        p0_reserved: Option<usize>,
        #[arg(long)]
        p1_max: Option<usize>,
        #[arg(long)]
        p2_day_max: Option<usize>,
        #[arg(long)]
        p2_night_max: Option<usize>,
    },
    /// Acquire a lease and run command
    Run {
        /// Target node(s); `auto` (or `any`) runs on the freest node that fits, exporting KEEL_SELECTED_NODE
        #[arg(long)]
        node: Option<String>,
        /// With `--node auto`: only consider nodes of this kind (`macos` or `linux-nvidia`)
        #[arg(long)]
        kind: Option<String>,
        /// Run on any one of the `--node` targets (set by detached `enqueue` waiters)
        #[arg(long, hide = true)]
        auto_place: bool,
        #[arg(long)]
        gang: Option<String>,
        #[arg(long, default_value_t = 0.0)]
        ram: f64,
        /// Cores to reserve per machine: a number, `auto` (a quarter of what leases may hold) or
        /// `all`. Exports KEEL_ALLOCATED_CPUS. For CPU-only work add `--gpu none`
        #[arg(
            long,
            value_name = "N|auto|all",
            default_value_t,
            allow_negative_numbers = true
        )]
        cpu: CpuRequest,
        #[arg(long, default_value = "exclusive")]
        gpu: String,
        #[arg(long, default_value = "p1")]
        prio: String,
        #[arg(long, default_value = "4h")]
        max: String,
        #[arg(long, default_value = "1h")]
        timeout: String,
        /// Grace window for cooperative P2 checkpoint/yield on SIGTERM
        #[arg(long, default_value = "30s")]
        yield_grace: String,
        #[arg(long)]
        owner: Option<String>,
        /// Refuse a duplicate queued or running job with this key (per account)
        #[arg(long)]
        job_key: Option<String>,
        /// Optional explicit lease ID (used internally by detached `enqueue` waiters)
        #[arg(long)]
        lease_id: Option<String>,
        /// Optional allowlisted notification target on lease start and completion
        #[arg(long)]
        notify: Option<String>,
        #[arg(long)]
        remote: bool,
        #[arg(long)]
        interruptible: bool,
        #[arg(long)]
        no_preflight: bool,
        #[arg(last = true, required = true)]
        cmd: Vec<String>,
    },
    /// Enqueue work non-blockingly in the unified queue with start/finish notifications
    Enqueue {
        /// Target node(s); `auto` (or `any`) runs on the freest node that fits, exporting KEEL_SELECTED_NODE
        #[arg(long)]
        node: Option<String>,
        /// With `--node auto`: only consider nodes of this kind (`macos` or `linux-nvidia`)
        #[arg(long)]
        kind: Option<String>,
        #[arg(long)]
        gang: Option<String>,
        #[arg(long, default_value_t = 0.0)]
        ram: f64,
        /// Cores to reserve per machine: a number, `auto` (a quarter of what leases may hold) or
        /// `all`. Exports KEEL_ALLOCATED_CPUS. For CPU-only work add `--gpu none`
        #[arg(
            long,
            value_name = "N|auto|all",
            default_value_t,
            allow_negative_numbers = true
        )]
        cpu: CpuRequest,
        #[arg(long, default_value = "exclusive")]
        gpu: String,
        #[arg(long, default_value = "p2")]
        prio: String,
        #[arg(long, default_value = "4h")]
        max: String,
        #[arg(long, default_value = "0s")]
        timeout: String,
        #[arg(long)]
        owner: Option<String>,
        /// Refuse a duplicate queued or running job with this key (per account)
        #[arg(long)]
        job_key: Option<String>,
        #[arg(long)]
        notify: Option<String>,
        #[arg(long)]
        remote: bool,
        #[arg(long)]
        interruptible: bool,
        #[arg(long)]
        no_preflight: bool,
        #[arg(last = true, required = true)]
        cmd: Vec<String>,
    },
    /// Show active and queued leases (`--history` adds recently finished queued jobs)
    Queue {
        #[arg(long)]
        json: bool,
        /// Also list queued jobs that finished, failed, expired, or were cancelled in the last 7 days
        #[arg(long)]
        history: bool,
    },
    /// Release a verified lease
    Release { lease_id: String },
    /// Explain why a lease is waiting or its current state
    Why { lease_id: String },
    /// Run the daemon: reap orphaned remote scopes, restart lost queue waiters, redeliver notices
    Daemon {
        #[arg(long, default_value_t = 5)]
        interval: u64,
        #[arg(long)]
        once: bool,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let mut cfg = match KeelConfig::load_or_default(cli.config.as_deref()) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("keel: {e}");
            return ExitCode::from(2);
        }
    };
    let rt = if matches!(cli.command, Commands::Collect { .. }) {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(3)
            .enable_all()
            .build()
    } else if matches!(cli.command, Commands::Gateway { .. }) {
        tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
    } else {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
    };
    let Ok(rt) = rt else {
        eprintln!("keel: runtime init failed");
        return ExitCode::FAILURE;
    };
    match rt.block_on(run_command(cli.command, &mut cfg, cli.config.as_deref())) {
        Ok(code) => ExitCode::from(code as u8),
        Err(e) => {
            eprintln!("keel: {e}");
            ExitCode::FAILURE
        }
    }
}

async fn run_command(
    cmd: Commands,
    cfg: &mut KeelConfig,
    config_path: Option<&std::path::Path>,
) -> Result<i32, String> {
    match cmd {
        Commands::Guest(command) => command.run(cfg).await.map(|_| 0),
        Commands::Status { json, wide, live } => {
            let st = telemetry::load_or_collect(cfg, 30, live).await?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&st).map_err(|e| e.to_string())?
                );
            } else if wide {
                print!("{}", status::format_status_wide(&st));
            } else {
                print!("{}", status::format_status_compact(&st));
            }
            Ok(0)
        }
        Commands::Collect { interval, once } => {
            telemetry::run_collector(cfg, interval, once).await?;
            Ok(0)
        }
        Commands::Dashboard { out, live } => {
            let st = telemetry::load_or_collect(cfg, 60, live).await?;
            let path = out.unwrap_or_else(|| cfg.dashboard_html_path());
            telemetry::atomic_write(&path, web::render_snapshot_html(cfg, &st).as_bytes(), 0o644)?;
            println!("Dashboard written to {}", path.display());
            Ok(0)
        }
        Commands::Web {
            bind,
            allow_non_loopback,
        } => {
            web::run_web_cli(cfg.clone(), &bind, allow_non_loopback).await?;
            Ok(0)
        }
        Commands::Gateway {
            listen,
            batch_listen,
            upstream,
            name,
            max_slots,
            p0_reserved,
            p1_max,
            p2_day_max,
            p2_night_max,
        } => {
            if let Some(u) = upstream {
                cfg.gateway.upstream = u;
            }
            if let Some(n) = name {
                cfg.gateway.name = n;
            }
            if let Some(m) = max_slots {
                cfg.gateway.max_in_flight = m;
            }
            if let Some(r) = p0_reserved {
                cfg.gateway.p0_reserved_lanes = r;
            }
            if let Some(v) = p1_max {
                cfg.gateway.p1_max_lanes = v;
            }
            if let Some(v) = p2_day_max {
                cfg.gateway.p2_day_max_lanes = v;
            }
            if let Some(v) = p2_night_max {
                cfg.gateway.p2_night_max_lanes = v;
            }
            if listen.is_some() || batch_listen.is_some() {
                let mut listeners = Vec::new();
                if let Some(bind) = listen {
                    listeners.push(ListenerConfig {
                        bind,
                        default_priority: Priority::P1,
                        ..ListenerConfig::default()
                    });
                }
                if let Some(bind) = batch_listen {
                    listeners.push(ListenerConfig {
                        bind,
                        default_priority: Priority::P2,
                        force_priority: Some(Priority::P2),
                        default_label: Some("batch".into()),
                        ip_rules: HashMap::new(),
                    });
                }
                cfg.gateway.listeners = listeners;
            }
            gateway::run_gateway_cli(cfg.gateway.clone()).await?;
            Ok(0)
        }
        Commands::Run {
            node,
            kind,
            auto_place,
            gang,
            ram,
            cpu,
            gpu,
            prio,
            max,
            timeout,
            yield_grace,
            owner,
            job_key,
            lease_id,
            notify,
            remote,
            interruptible,
            no_preflight,
            cmd,
        } => {
            let (targets, auto_place) = cfg.resolve_placement(
                node.as_deref(),
                gang.as_deref(),
                kind.as_deref(),
                remote,
                auto_place,
            )?;
            queue::run_lease(
                cfg,
                &RunOptions {
                    targets,
                    auto_place,
                    ram_gb: ram,
                    cpu,
                    gpu_mode: GpuMode::from_str(&gpu)?,
                    priority: Priority::from_str(&prio)?,
                    max_secs: queue::parse_duration_secs(&max)?,
                    timeout_secs: queue::parse_duration_secs(&timeout)?,
                    yield_grace_secs: queue::parse_duration_secs(&yield_grace)?,
                    owner: owner.unwrap_or_else(|| {
                        std::env::var("USER").unwrap_or_else(|_| "agent".into())
                    }),
                    job_key,
                    lease_id,
                    notify,
                    remote,
                    interruptible,
                    no_preflight,
                    cmd,
                },
            )
        }
        Commands::Enqueue {
            node,
            kind,
            gang,
            ram,
            cpu,
            gpu,
            prio,
            max,
            timeout,
            owner,
            job_key,
            notify,
            remote,
            interruptible,
            no_preflight,
            cmd,
        } => {
            let (targets, auto_place) = cfg.resolve_placement(
                node.as_deref(),
                gang.as_deref(),
                kind.as_deref(),
                remote,
                false,
            )?;
            let id = queue::enqueue_lease(
                cfg,
                &EnqueueOptions {
                    targets,
                    auto_place,
                    ram_gb: ram,
                    cpu,
                    gpu_mode: GpuMode::from_str(&gpu)?,
                    priority: Priority::from_str(&prio)?,
                    max_secs: queue::parse_duration_secs(&max)?,
                    timeout_secs: queue::parse_duration_secs(&timeout)?,
                    owner: owner.unwrap_or_else(|| {
                        std::env::var("USER").unwrap_or_else(|_| "agent".into())
                    }),
                    job_key,
                    notify,
                    remote,
                    interruptible,
                    no_preflight,
                    config_path: config_path.map(PathBuf::from),
                    keel_bin: std::env::current_exe().ok(),
                    cmd,
                },
            )?;
            println!("{id}");
            Ok(0)
        }
        Commands::Queue { json, history } => {
            let recs = queue::list_queue(cfg)?;
            let done = history.then(|| queue::list_job_history(cfg, 50));
            if json {
                let out = match &done {
                    Some(done) => serde_json::to_string_pretty(
                        &serde_json::json!({ "queue": recs, "history": done }),
                    ),
                    None => serde_json::to_string_pretty(&recs),
                };
                println!("{}", out.map_err(|e| e.to_string())?);
            } else {
                print!("{}", queue::format_queue_table(&recs));
                if let Some(done) = &done {
                    print!("\n{}", queue::format_job_history(done));
                }
            }
            Ok(0)
        }
        Commands::Release { lease_id } => {
            println!("{}", queue::release_lease(cfg, &lease_id)?);
            Ok(0)
        }
        Commands::Why { lease_id } => {
            println!("{}", queue::explain_lease(cfg, &lease_id)?);
            Ok(0)
        }
        Commands::Daemon { interval, once } => {
            queue::run_daemon(cfg, interval, once).await?;
            Ok(0)
        }
    }
}
