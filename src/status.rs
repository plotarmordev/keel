use crate::telemetry::{KeelState, NodeSnapshot};
use crate::thermal::ThermalLevel;
use std::collections::HashSet;

fn display_label(n: &NodeSnapshot) -> &str {
    n.short_name
        .as_deref()
        .filter(|s| !s.is_empty())
        .unwrap_or(&n.name)
}

/// Reachable nodes, counting a shared multi-GPU host only once.
fn hosts(nodes: &[NodeSnapshot]) -> impl Iterator<Item = &NodeSnapshot> {
    let mut seen_groups: HashSet<&str> = HashSet::new();
    nodes.iter().filter(move |n| {
        n.reachable
            && n.host_group
                .as_deref()
                .is_none_or(|group| seen_groups.insert(group))
    })
}

/// Free and total cores across hosts that report them.
fn sum_host_cores(nodes: &[NodeSnapshot]) -> Option<(u32, u32)> {
    hosts(nodes)
        .filter_map(|n| n.cpu.as_ref())
        .map(|c| (c.free, c.cores))
        .reduce(|a, b| (a.0.saturating_add(b.0), a.1.saturating_add(b.1)))
}

/// Sum host RAM across reachable nodes, counting shared multi-GPU hosts only once.
fn sum_host_ram(nodes: &[NodeSnapshot]) -> (f64, f64) {
    let (mut free_sum, mut total_sum) = (0.0, 0.0);
    for n in hosts(nodes) {
        if let Some(a) = n.ram_available_gb {
            free_sum += a;
        }
        if let Some(t) = n.ram_total_gb {
            total_sum += t;
        }
    }
    (free_sum, total_sum)
}

fn format_vram_pair(used_gb: Option<f64>, total_gb: Option<f64>) -> Option<String> {
    let (u, t) = (used_gb?, total_gb?);
    if !u.is_finite() || !t.is_finite() || t <= 0.0 {
        return None;
    }
    Some(format!("{u:.1}/{t:.1} GB"))
}

/// One `ALERT:` line per held node and one `WARN:` line per warm node, in node order.
fn thermal_lines(state: &KeelState) -> String {
    let mut out = String::new();
    for n in &state.nodes {
        if let Some(t) = state.thermal.get(&n.name) {
            let tag = match t.level {
                ThermalLevel::Hold => "ALERT",
                ThermalLevel::Warn => "WARN",
                ThermalLevel::Ok => continue,
            };
            out.push_str(&format!("{tag}: {}\n", t.detail));
        }
    }
    out
}

fn format_tokens(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.2}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}K", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

fn node_owner_label(n: &NodeSnapshot) -> String {
    if n.external_manual_busy {
        "external/manual".into()
    } else if let Some(l) = &n.active_lease {
        if l.waiting_tickets > 0 {
            format!("{} (+{} q)", l.owner, l.waiting_tickets)
        } else {
            l.owner.clone()
        }
    } else if n
        .compute_apps
        .iter()
        .any(|a| a.attribution == "resident/service")
    {
        "resident service".into()
    } else if !n.reachable {
        "offline".into()
    } else {
        "free".into()
    }
}

/// Default phone-friendly compact status output (decimal GB).
pub fn format_status_compact(state: &KeelState) -> String {
    let (free_sum, total_sum) = sum_host_ram(&state.nodes);
    let window_part = if state.pause_windows.is_empty() {
        String::new()
    } else {
        format!(" | Window: {}", state.primary_pause_window())
    };
    let cores_part = sum_host_cores(&state.nodes)
        .map(|(free, total)| format!(" | CPU: {free}/{total} cores free"))
        .unwrap_or_default();
    let mut out = format!(
        "Keel: {free_sum:.1}/{total_sum:.1} GB free{cores_part} | Queue: {}{window_part}\n",
        state.queue_total
    );
    if state.nodes.iter().any(|n| n.external_manual_busy) {
        out.push_str("ALERT: external/manual GPU activity active (automated jobs blocked)\n");
    }
    out.push_str(&thermal_lines(state));
    let any_vram = state
        .nodes
        .iter()
        .any(|n| format_vram_pair(n.gpu_vram_used_gb, n.gpu_vram_total_gb).is_some());
    for n in &state.nodes {
        let ram = match (n.ram_used_gb, n.ram_total_gb, n.ram_available_gb) {
            (Some(u), Some(t), Some(a)) => format!("{u:.0}/{t:.0} GB ({a:.0} free)"),
            _ => "offline".into(),
        };
        let gpu_base = if !n.reachable {
            "—".into()
        } else {
            match (n.gpu_util_pct, n.gpu_power_w, n.gpu_temp_c) {
                (Some(u), Some(w), Some(t)) => format!("{u:.0}% {w:.0}W {t:.0}°C"),
                (Some(u), _, _) => format!("{u:.0}% GPU"),
                _ => "—".into(),
            }
        };
        let gpu = if any_vram && n.reachable {
            match format_vram_pair(n.gpu_vram_used_gb, n.gpu_vram_total_gb) {
                Some(v) => format!("{gpu_base} · {v}"),
                None => gpu_base,
            }
        } else {
            gpu_base
        };
        let gpu_width = if any_vram { 30 } else { 16 };
        let cores = n.cpu.as_ref().map(|c| format!(" · {}", c.label()));
        out.push_str(&format!(
            "  {:<12} {:<22} {:<width$} {}{}\n",
            display_label(n),
            ram,
            gpu,
            node_owner_label(n),
            cores.unwrap_or_default(),
            width = gpu_width,
        ));
    }
    for s in &state.services {
        let label = s.model_id.as_deref().unwrap_or(&s.name);
        if !s.healthy {
            out.push_str(&format!("  svc {:<18} :{} down\n", label, s.port));
            continue;
        }
        let slots = if let Some(gw) = &s.gateway_stats {
            format!(
                "{}/{} (q {} · P0:{} P1:{} P2:{})",
                gw.active_total,
                gw.max_in_flight,
                gw.queued_total,
                gw.active_by_priority.p0,
                gw.active_by_priority.p1,
                gw.active_by_priority.p2
            )
        } else {
            format!(
                "{}/{} (q {})",
                s.running,
                s.max_batch_size.unwrap_or(1),
                s.waiting
            )
        };
        let cache = s
            .cache_hit_pct
            .map(|p| format!(" · cache {p:.0}%"))
            .unwrap_or_default();
        out.push_str(&format!("  svc {:<18} :{} {slots}{cache}\n", label, s.port));
    }
    let wi = &state.worth_it_24h;
    if !wi.by_node.is_empty() || wi.tokens_24h > 0 {
        let pcts: Vec<String> = wi
            .by_node
            .iter()
            .map(|w| {
                let lbl = state
                    .nodes
                    .iter()
                    .find(|n| n.name == w.node)
                    .map(display_label)
                    .unwrap_or(&w.node);
                format!("{lbl} {:.0}%", w.useful_pct_24h)
            })
            .collect();
        out.push_str(&format!(
            "24h ({:.1}h cov): {} | tok {} | idle {:.1} GB·h\n",
            wi.coverage_hours,
            pcts.join(" · "),
            format_tokens(wi.tokens_24h),
            wi.total_idle_ram_gb_hours_24h
        ));
    }
    out
}

/// Wide desktop table (`keel status --wide`, decimal GB).
pub fn format_status_wide(state: &KeelState) -> String {
    let (free_sum, total_sum) = sum_host_ram(&state.nodes);
    let window_part = if state.pause_windows.is_empty() {
        String::new()
    } else {
        format!("  |  Pause window: {}", state.primary_pause_window())
    };
    let cores_part = sum_host_cores(&state.nodes)
        .map(|(free, total)| format!("  |  Free CPU: {free} / {total} cores"))
        .unwrap_or_default();
    let mut out = format!(
        "Keel Status ({})  |  Free RAM: {free_sum:.1} / {total_sum:.1} GB{cores_part}  |  Queue: {}{window_part}\n\n",
        state.timestamp_utc, state.queue_total
    );
    let thermal = thermal_lines(state);
    if !thermal.is_empty() {
        out.push_str(&thermal);
        out.push('\n');
    }
    let show_vram = state
        .nodes
        .iter()
        .any(|n| format_vram_pair(n.gpu_vram_used_gb, n.gpu_vram_total_gb).is_some());
    if show_vram {
        out.push_str(&format!(
            "{:<14} {:<18} {:<18} {:<18} {:<26} {}\n{}\n",
            "NODE",
            "RAM (USED/TOTAL)",
            "VRAM (USED/TOTAL)",
            "GPU / POWER",
            "OWNER / LEASE",
            "STATUS",
            "-".repeat(113)
        ));
    } else {
        out.push_str(&format!(
            "{:<14} {:<18} {:<18} {:<26} {}\n{}\n",
            "NODE",
            "RAM (USED/TOTAL)",
            "GPU / POWER",
            "OWNER / LEASE",
            "STATUS",
            "-".repeat(94)
        ));
    }
    for n in &state.nodes {
        let ram = match (n.ram_used_gb, n.ram_total_gb) {
            (Some(u), Some(t)) => format!("{u:.1}/{t:.1} GB"),
            _ => "offline".into(),
        };
        let gpu = if !n.reachable {
            "—".into()
        } else {
            match (n.gpu_util_pct, n.gpu_power_w, n.gpu_temp_c) {
                (Some(u), Some(w), Some(t)) => format!("{u:.0}% · {w:.0}W · {t:.0}°C"),
                (Some(u), _, _) => format!("{u:.0}% GPU"),
                _ => "unknown".into(),
            }
        };
        let status = if !n.reachable {
            n.notes.first().cloned().unwrap_or_else(|| "offline".into())
        } else if let Some(r) = &n.external_manual_reason {
            r.clone()
        } else {
            let cores = n.cpu.as_ref().map(|c| format!(", {}", c.label()));
            n.ram_available_gb
                .map(|a| format!("{a:.1} GB free{}", cores.unwrap_or_default()))
                .unwrap_or_else(|| "unknown".into())
        };
        if show_vram {
            let vram = if !n.reachable {
                "—".into()
            } else {
                format_vram_pair(n.gpu_vram_used_gb, n.gpu_vram_total_gb)
                    .unwrap_or_else(|| "—".into())
            };
            out.push_str(&format!(
                "{:<14} {:<18} {:<18} {:<18} {:<26} {}\n",
                n.name,
                ram,
                vram,
                gpu,
                node_owner_label(n),
                status
            ));
        } else {
            out.push_str(&format!(
                "{:<14} {:<18} {:<18} {:<26} {}\n",
                n.name,
                ram,
                gpu,
                node_owner_label(n),
                status
            ));
        }
    }
    if !state.services.is_empty() {
        out.push_str(&format!(
            "\n{:<22} {:<8} {:<12} {:<14} {:<12} {}\n{}\n",
            "SERVICE / MODEL",
            "PORT",
            "SLOTS",
            "DECODE",
            "CACHE HIT",
            "ACTIVE CALLERS",
            "-".repeat(94)
        ));
        for s in &state.services {
            let label = s.model_id.as_deref().unwrap_or(&s.name);
            let slots = if !s.healthy {
                "down".into()
            } else if let Some(gw) = &s.gateway_stats {
                format!(
                    "{}/{} (q {})",
                    gw.active_total, gw.max_in_flight, gw.queued_total
                )
            } else {
                format!(
                    "{}/{} (q {})",
                    s.running,
                    s.max_batch_size.unwrap_or(1),
                    s.waiting
                )
            };
            let decode = if s.decode_tok_s > 0.0 {
                format!("{:.1} tok/s", s.decode_tok_s)
            } else if s.healthy {
                "idle".into()
            } else {
                "—".into()
            };
            let cache = s
                .cache_hit_pct
                .map(|p| format!("{p:.1}%"))
                .unwrap_or_else(|| "—".into());
            let callers = if let Some(gw) = &s.gateway_stats {
                if gw.active_callers.is_empty() {
                    format!(
                        "P0:{} P1:{} P2:{} (ttft p95 {:.0}ms)",
                        gw.active_by_priority.p0,
                        gw.active_by_priority.p1,
                        gw.active_by_priority.p2,
                        gw.ttft_ms.p95
                    )
                } else {
                    gw.active_callers
                        .iter()
                        .take(3)
                        .map(|c| format!("{}({})", c.caller, c.priority))
                        .collect::<Vec<_>>()
                        .join(", ")
                }
            } else if s.running > 0 {
                "direct".into()
            } else {
                "none".into()
            };
            out.push_str(&format!(
                "{:<22} {:<8} {:<12} {:<14} {:<12} {}\n",
                label,
                format!(":{}", s.port),
                slots,
                decode,
                cache,
                callers
            ));
        }
    }
    out
}

/// Self-contained static Fleet Console from a state snapshot alone (no queue or history).
pub fn render_dashboard_html(state: &KeelState) -> String {
    crate::web::render_static_dashboard_html(state)
}
