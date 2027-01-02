# Keel

**An idle GPU can still be full.** Keel queues GPU jobs and reserves host
RAM on Apple Silicon Macs and Linux NVIDIA machines.

> **Support independent open tools & local-AI R&D:** I build Keel and my other open tools and local-AI research out of pocket, with no lab or VC funding. If this saves you time or a crashed run, you can support future releases and GPU runs here: [ko-fi.com/plotarmordev](https://ko-fi.com/plotarmordev)

I built Keel because my model server can sit at 0% GPU while its weights still
occupy most of my Mac's unified memory. Starting a benchmark then can take down
both jobs. Now I tell Keel how much RAM the run needs and let it pick a machine.

![Where a 24 GB job fits with a 28 GB RAM floor](assets/placement.svg)

With 44 GB free, the job would leave just 20 GB. With 64 GB free, it leaves
40 GB. Only the second host clears the 28 GB floor in this example.

[Quickstart](#quickstart) · [Jobs](#run-or-queue-a-job) ·
[Memory](#memory-guard) · [CPU](#cpu-budget) · [Resident models](#resident-models) ·
[Gateway](#inference-gateway) · [Guests](#guest-jobs)

## Quickstart

One Rust binary. No account or config needed for local status. Use Rust 1.88+
with Cargo's bin directory on your `PATH`. On Linux, install the NVIDIA driver
and check that `nvidia-smi` works.

```sh
git clone \
  https://github.com/plotarmordev/keel
cd keel
cargo install --locked --path .
keel status --live
```

Without a config, Keel calls this machine `local`. For a checkout-only build,
use `cargo build --release --locked` and run `./target/release/keel status`.

| To see | Run |
| :--- | :--- |
| Free RAM and cores, GPU use, owners and the queue | `keel status` |
| A fresh probe instead of cached data | `keel status --live` |
| A desktop table or JSON for scripts | `keel status --wide` or `--json` |
| A static HTML snapshot | `keel dashboard --out keel.html` |
| The read-only console on `127.0.0.1:18910` | `keel web` |

**Before reserving RAM**, leave this running in its own terminal. It also
keeps the web console up to date. `keel collect --once` saves a snapshot but
doesn't start the memory sampler.

```sh
keel collect
```

## Run or queue a job

In a second terminal, try a small CPU job. Replace `hostname` with your own
command and set `--ram` to its peak **host RAM in decimal GB**, not GPU VRAM.

```sh
keel run --node local --ram 1 \
  --gpu none -- hostname
```

`run` waits for a lease and stays attached. `enqueue` prints a lease ID and
returns immediately. Here I run a benchmark first and queue an evaluation on
the same GPU from another terminal:

```sh
keel run --node local --ram 24 \
  --gpu exclusive --max 2h \
  -- ./bench.sh
```

```sh
id=$(keel enqueue --node local \
  --ram 16 --job-key eval \
  -- python3 eval.py)
keel why "$id"
keel queue --history
```

- `--gpu exclusive` is the default. Use `shared` for compatible GPU jobs or
  `none` for CPU work. `--timeout` limits the wait; `--max` limits the run.
- `--cpu` reserves cores for builds and test suites. See
  [CPU budget](#cpu-budget).
- `--job-key` blocks duplicate queued or running work for the same account
  and lock directory. Use `keel release "$id"` to cancel a queued job.
- Run `keel daemon` as the submitting user to restart lost waiters, clean up
  orphaned remote scopes and retry notifications. It doesn't replay jobs
  already marked running. See [the example config](examples/keel.example.toml)
  for `job_env_keep`, `notify_targets` and `notify_command`.

### Pick a machine over SSH

I use one controller for all submissions so the jobs share a lock directory.
Start with [the example fleet](examples/keel.example.toml). Keep only your
machines, groups and services, then restart the collector with the new config.

```sh
mkdir -p ~/.config/keel
cp -n examples/keel.example.toml \
  ~/.config/keel/keel.toml
```

The example names the Mac `mac-workstation` (alias `local`) and two SSH hosts
`gpu-node-1` and `gpu-node-2`. For remote execution, set `ssh_host` to a host
with noninteractive SSH and a working Linux `systemd --user` session. Put the
script on each candidate first. Keel doesn't copy your working directory.

```sh
keel run --node auto --ram 24 \
  --kind linux-nvidia --remote \
  -- ./bench.sh
```

`--node auto` tries the fewest active leases first, then the most free RAM.
If all eligible machines are busy, the job waits in each queue and runs once.
**Without `--remote`, the command runs on the controller**, even if the lease
is remote. Auto placement sets `KEEL_SELECTED_NODE` and, for SSH targets,
`KEEL_SELECTED_SSH_HOST`.

For multiple GPUs in one host, give each target its own `gpu_index`. To lock
both example servers together, use `--gang all-gpus` instead of `--node auto`.
The group lock is all or nothing. It doesn't launch a process per machine.

### Set up with a coding agent

If you use a coding agent, give it this prompt from the checkout:

> Read `README.md` and `examples/keel.example.toml`. Ask which machines, SSH
> aliases and model endpoints I want to monitor. Show me the proposed config
> before writing `~/.config/keel/keel.toml`. Keep it out of Git.
> Run `keel status --live` and explain which GPUs are busy and why.
> Don't start, stop or reconfigure any services or submit jobs.

## Memory guard

`--ram` is a reservation, **not a hard limit**. Omitting it reserves zero.
I budget for the peak because Keel can hold new work, but it can't stop an
ordinary job from allocating more than it declared.

| Signal | What happens to new RAM reservations |
| :--- | :--- |
| Less than 28% of host RAM left after reservations | Wait for headroom |
| Missing data or a sample older than 12 seconds | Wait for fresh data |
| OS memory pressure or a sharp drop in free RAM | Hold until recovery |

`keel collect` samples memory every 5 seconds. A drop of at least 12% of
**total** RAM within 15 seconds triggers a hold. After a pressure or drop
incident, Keel requires 60 healthy seconds by default. Check
`memory-incidents.jsonl` in the state directory for the process trees and
leases involved.

Set `min_free_ram_pct`, `min_free_ram_gb` (takes precedence) or
`memory_cooldown_secs` per node. GPUs on one host share the RAM budget.
The optional `[thermal]` rules in the example hold new GPU jobs on hot nodes.
Neither guard guarantees protection from an instantaneous allocation spike.

## CPU budget

Ten parallel builds that each start a worker per core make the whole machine
crawl. With `--cpu`, they queue for cores instead:

```sh
keel run --node local --gpu none \
  --cpu 8 -- cargo build
```

| `--cpu` | Cores reserved on each machine |
| :--- | :--- |
| `0` (default) | None. Nothing changes for the job |
| `8` | Eight |
| `auto` | A quarter of what leases may hold, so four such jobs fit |
| `all` | Everything leases may hold |

Keel detects the core count and keeps 10% of it free for your desktop, but at
least two cores: 2 of 8 or 20 cores, 4 of 36. Set `min_free_cpu_pct`,
`min_free_cpu_cores` (takes precedence) or `cpu_cores`, an upper limit, per
node.

- **Order is strict.** A small job never passes a larger one that is waiting
  for cores. A job held back by a GPU or RAM doesn't block the line. RAM itself
  has no queue, so a job that needs a lot of both can still wait for RAM.
- **Work started outside Keel counts too.** A job waits until the cores it wants
  are idle. If the machine stays busy, Keel still starts one job at a time
  after a minute. `--no-preflight` skips this check, never the budget.
- **`--node auto`** tries machines with enough free cores first.

`--cpu` is a reservation, **not a hard limit**. The job gets
`KEEL_ALLOCATED_CPUS`, plus `LEAN_NUM_THREADS`, `RAYON_NUM_THREADS` and
`CARGO_BUILD_JOBS`. A smaller value you set yourself is kept. `lake build` can
still use more, because every `lean` process has its own thread pool. Give
other tools their worker count yourself. A browser worker keeps about two cores
busy, so for Playwright I use half:

```sh
keel run --node local --gpu none --cpu 8 \
  -- npx playwright test --workers=4
```

Jobs with `--gpu none` also run at nice 10, unless they are `--prio p0`. That is
best effort. On macOS, for example, it doesn't reach WebKit's page processes.

Don't use `--cpu` again inside a job that already holds cores; Keel refuses it,
because the inner job would wait for the outer one. After upgrading, restart
`keel collect` and `keel daemon`: an older collector doesn't report remote
cores, and an older daemon drops `--cpu` when it restarts a waiter.

## Resident models

A model can own memory even when it isn't serving requests. Configure
`[[services]]` to monitor it. On NVIDIA, `resident_process_match` identifies
known server processes. An `external/manual` warning means Keel detected GPU
work it couldn't attribute. Check the host before starting another job.

**Monitoring doesn't pause or restore a server.** For a GPU that batch work
may borrow only while the model is offline, add these fields to the existing
`[[nodes]]` entry for `gpu-node-1`:

```toml
pause_window_ssh_host = "gpu-node-1"
pause_window_file = "/run/keel/window"
```

1. Have your service manager stop the model and verify the GPU is free.
2. Publish the window file atomically on that host. For example,
   `{"state":"open","until":1893456000}` uses Unix seconds. Replace the
   timestamp with your actual restore deadline.
3. Run the job. Keel needs at least 60 seconds left to start. It shortens the
   run to leave a 30-second buffer and stops the job if the window closes early.
4. Publish `{"state":"closed"}`, verify the worker has exited, then restore
   the model with your service manager.

## Inference gateway

I use the gateway when I want to keep chatting while a batch runs against the
same server. It queues HTTP requests separately from machine leases. It streams
HTTP/1.1 and SSE without logging prompts or response bodies.

With an OpenAI-compatible backend on `127.0.0.1:8080`, run this from the repo:

```sh
keel --config examples/gateway.toml \
  gateway
```

Point clients at the proxy instead of the backend. The
[gateway example](examples/gateway.toml) shares four slots across two ports:

| Traffic | Port | Example policy |
| :--- | :--- | :--- |
| P0 chat | `8888` | One slot reserved for trusted P0 callers |
| P1 agents | `8888` | Local default, at most two slots |
| P2 batch | `8889` | Forced P2, two slots by day, up to three at night |

P2 can also use its night allowance after 20 minutes of P0 inactivity. P1 and
P2 combined can never take the fourth slot in this config.

**Localhost isn't P0 by default.** Map your chat client's Bearer token hash to
`priority = "p0"` in `gateway.api_key_hashes` in a private copy. A priority
header alone can't promote the example's local caller. From another terminal:

```sh
curl -fsS \
  http://127.0.0.1:8888/keel/stats
```

## Guest jobs

`keel guest` is an experimental, single-tenant option for a dedicated Linux
NVIDIA host. It runs a disposable Docker container with a read-only root and
no network. GPU jobs use NVIDIA CDI device 0. Use a direct SSH target without
a pause window.

| Where | Command |
| :--- | :--- |
| Linux host, forced SSH command | `/usr/local/libexec/keel guest relay` |
| Linux host, independent service | `keel guest watchdog` |
| Controller, outbound SSH | `keel guest bridge --target gpu-node-2` |

On Linux, protect `/etc/keel-guest.toml` as root. Set `target` to the node
name, `mapped_uid` to the mapped host UID (at least 65536), and `image` to a
pinned local Docker image ID with no declared volumes. Guest commands and
output stay on the Linux host, off the controller's SSH connection.

**Emergency memory guard:** unlike normal RAM admission, the guest watchdog
checks once a second and attempts to remove the worker if `MemAvailable` falls
below 28% of `MemTotal` or the readings are invalid. Set `floor_kb` in the
guest policy for an absolute floor instead. A brief recovery doesn't cancel
a pending stop. Test isolation, cleanup and watchdog timing on your hardware
before granting access to the guest socket.

## Security and development

Keel is experimental. Keep the console and gateway on loopback unless you
trust the network. Keep config, job logs, command arguments and saved
environment values private. Report vulnerabilities through the
[security policy](SECURITY.md), not a public issue.

```sh
cargo test --lib
```

[All examples](examples/) · [Contributing](CONTRIBUTING.md) ·
[Apache-2.0 license](LICENSE)
