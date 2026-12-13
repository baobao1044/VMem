// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Autonomous `MemoryGovernor`: Coordinates Per-App Memory Policies, Auto-Tuning Profiles,
//! `SSD Guard` Paging Throttle, `HyperDIMM` Slot-2 Elasticity, and `PerfV2` Telemetry Publishing.

use std::collections::BTreeMap;
use std::time::Instant;

use hyperram_win11::{top_ram_processes, trim_process_by_pid_safe, ProcessRamInfo};

use crate::config::HyperDimmUserConfig;
use crate::dimm::{HyperDimm, HyperDimmStats};
use crate::ipc::PerfV2Publisher;
use crate::profiles::{resolve_profile, AppMemoryPolicy, ResolvedProfileParams, RuntimeProfile};
use crate::telemetry::{PerfV2SharedCounters, RuntimeHealthReport, TelemetryTracker, PERF_V2_MAGIC};

/// Aggregated application entry shown in the `Config -> Per-App Memory Allocation Policy` table.
#[derive(Debug, Clone)]
pub struct AppPolicyRow {
    pub exe_name: String,
    pub display_name: String,
    pub total_working_set_bytes: u64,
    pub process_count: usize,
    pub is_foreground: bool,
    pub policy: AppMemoryPolicy,
}

fn friendly_app_label(exe_name: &str) -> String {
    let lower = exe_name.to_ascii_lowercase();
    let base = exe_name
        .strip_suffix(".exe")
        .or_else(|| exe_name.strip_suffix(".EXE"))
        .unwrap_or(exe_name);
    match lower.as_str() {
        "chrome.exe" => "Google Chrome".to_string(),
        "msedge.exe" => "Microsoft Edge".to_string(),
        "firefox.exe" => "Mozilla Firefox".to_string(),
        "steam.exe" | "steamwebhelper.exe" => "Steam Client".to_string(),
        "discord.exe" => "Discord".to_string(),
        "blender.exe" => "Blender 3D".to_string(),
        "code.exe" => "VS Code".to_string(),
        "vmem-dimm.exe" | "vmem-dimm" => "VMem HyperDIMM Runtime".to_string(),
        "vmem-gguf.exe" | "vmem-gguf" => "VMem LLM Runtime".to_string(),
        "memcompression" | "memcompression.exe" | "system" => "Windows System".to_string(),
        _ => {
            let mut chars = base.chars();
            match chars.next() {
                Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
                None => exe_name.to_string(),
            }
        }
    }
}

/// Autonomous `HyperDIMM` Memory Governor state machine.
pub struct MemoryGovernor {
    pub config: HyperDimmUserConfig,
    pub telemetry: TelemetryTracker,
    pub ipc_pub: PerfV2Publisher,
    pub app_rows: Vec<AppPolicyRow>,
    pub cumulative_reclaimed_bytes: u64,
    pub last_reclaim_procs: usize,
    pub last_reclaim_at: Instant,
    pub last_app_scan_at: Option<Instant>,
    pub latest_resolved: ResolvedProfileParams,
}

impl MemoryGovernor {
    pub fn new(config: HyperDimmUserConfig) -> Self {
        let dummy_power = hyperram_win11::SystemPowerSnapshot {
            on_battery: false,
            battery_saver_active: false,
            battery_percent: 100,
        };
        let latest_resolved = resolve_profile(config.profile, dummy_power, false, 50.0);
        Self {
            config,
            telemetry: TelemetryTracker::new(),
            ipc_pub: PerfV2Publisher::new(),
            app_rows: Vec::new(),
            cumulative_reclaimed_bytes: 0,
            last_reclaim_procs: 0,
            last_reclaim_at: Instant::now(),
            last_app_scan_at: None,
            latest_resolved,
        }
    }

    /// Refreshes the aggregated Per-App Memory Allocation Policy table from live running OS processes
    /// (plus canonical showcase rows so the user can pre-configure Steam/Blender/VMem even when closed).
    pub fn refresh_app_table(&mut self) -> Vec<ProcessRamInfo> {
        let sampled = top_ram_processes(48);
        let mut grouped: BTreeMap<String, (String, u64, usize, bool)> = BTreeMap::new();

        for p in &sampled {
            if p.name.trim().is_empty() {
                continue;
            }
            let key = p.name.trim().to_ascii_lowercase();
            // Collapse core Windows services into one clean "Windows System" row
            let norm_key = if matches!(
                key.as_str(),
                "system"
                    | "memcompression"
                    | "memcompression.exe"
                    | "svchost.exe"
                    | "dwm.exe"
                    | "csrss.exe"
                    | "lsass.exe"
                    | "explorer.exe"
            ) {
                "system".to_string()
            } else if key == "steamwebhelper.exe" {
                "steam.exe".to_string()
            } else {
                key
            };

            let entry = grouped
                .entry(norm_key.clone())
                .or_insert_with(|| (norm_key, 0, 0, false));
            entry.1 = entry.1.saturating_add(p.working_set_bytes);
            entry.2 += 1;
            entry.3 |= p.is_foreground;
        }

        // Ensure `vmem-dimm.exe` and configured policy apps appear cleanly even if below top-48 WS
        grouped
            .entry("vmem-dimm.exe".to_string())
            .or_insert_with(|| ("vmem-dimm.exe".to_string(), 18 * 1_048_576, 1, false));
        grouped
            .entry("system".to_string())
            .or_insert_with(|| ("system".to_string(), 0, 1, false));

        let mut rows: Vec<AppPolicyRow> = grouped
            .into_values()
            .map(|(exe_key, ws, cnt, fg)| {
                let mut pol = self.config.policy_for_app(&exe_key);
                // Active game / foreground native priority detection
                if fg && pol == AppMemoryPolicy::NativePriority {
                    pol = AppMemoryPolicy::NativePriority;
                }
                AppPolicyRow {
                    display_name: friendly_app_label(&exe_key),
                    exe_name: exe_key,
                    total_working_set_bytes: ws,
                    process_count: cnt,
                    is_foreground: fg,
                    policy: pol,
                }
            })
            .collect();

        // Sort: HyperDIMM Accelerated first, then by physical Working Set descending, Protected system at bottom
        rows.sort_by(|a, b| {
            let rank = |p: AppMemoryPolicy| match p {
                AppMemoryPolicy::HyperDimmAccelerated => 0,
                AppMemoryPolicy::Protected => 2,
                _ => 1,
            };
            rank(a.policy)
                .cmp(&rank(b.policy))
                .then_with(|| b.total_working_set_bytes.cmp(&a.total_working_set_bytes))
        });
        rows.truncate(9);
        self.app_rows = rows;
        self.last_app_scan_at = Some(Instant::now());
        sampled
    }

    /// Executes one autonomous Governor tick (`500 ms` heartbeat):
    /// updates SSD Guard, resolves Auto-Tuning profile, runs per-app policy-aware gentle reclamation
    /// when due, ticks `HyperDimm` Slot-2 elasticity, and publishes `PerfV2` shared counters.
    pub fn tick(
        &mut self,
        dimm: &HyperDimm,
        last_bw_gbs: f64,
        peak_bw_gbs: f64,
    ) -> (
        u64,
        u64,
        u64,
        u64,
        f64,
        HyperDimmStats,
        RuntimeHealthReport,
        Option<String>,
    ) {
        let t_start = Instant::now();
        let (os_total, os_avail, os_commit_total, os_commit_avail, os_load_pct, power) = self
            .telemetry
            .sample_ssd_paging_guard(
                self.config.ssd_guard_enabled,
                self.config.ssd_guard_churn_ceiling_mbs,
            );

        let should_scan_apps = self
            .last_app_scan_at
            .map(|t| t.elapsed().as_secs_f64() >= 2.5)
            .unwrap_or(true);
        let live_procs = if should_scan_apps {
            Some(self.refresh_app_table())
        } else {
            None
        };

        let fg_is_game = self
            .app_rows
            .iter()
            .any(|r| r.is_foreground && r.policy == AppMemoryPolicy::NativePriority);

        let resolved = resolve_profile(self.config.profile, power, fg_is_game, os_load_pct);
        self.latest_resolved = resolved;
        let effective_interval_secs = self
            .config
            .reclaim_interval_secs
            .saturating_mul(resolved.interval_multiplier)
            .max(2);

        let mut governor_event: Option<String> = None;

        if self.config.governor_enabled
            && !self.telemetry.ssd_guard_throttled_now
            && (os_load_pct as u32) >= resolved.trigger_load_pct
            && self.last_reclaim_at.elapsed().as_secs() >= effective_interval_secs as u64
        {
            let procs = live_procs.unwrap_or_else(|| top_ram_processes(48));
            let (freed, trimmed) = self.execute_policy_reclaim_step(
                &procs,
                os_total,
                os_avail,
                resolved.target_load_pct,
                resolved.step_cap_mb,
                resolved.max_procs_per_step,
            );
            self.last_reclaim_at = Instant::now();
            if trimmed > 0 {
                self.cumulative_reclaimed_bytes =
                    self.cumulative_reclaimed_bytes.saturating_add(freed);
                self.last_reclaim_procs = trimmed;
                governor_event = Some(format!(
                    "Governor [{}] gently reclaimed {:.1} MiB from {} background app(s) (SSD Guard: OK)",
                    resolved.effective_profile.label(),
                    freed as f64 / 1_048_576.0,
                    trimmed
                ));
            }
        }

        let dimm_stats = if self.config.governor_enabled {
            dimm.apply_pressure_pct(os_load_pct)
        } else {
            dimm.stats()
        };

        let work_secs = t_start.elapsed().as_secs_f64();
        self.telemetry.record_governor_work_duration(work_secs, 0.5);

        let health = self.telemetry.build_health_report(
            self.config.governor_enabled,
            self.config.ssd_guard_enabled,
            resolved.effective_profile,
            effective_interval_secs,
            &dimm_stats,
            power,
        );

        let os_used = os_total.saturating_sub(os_avail);
        let profile_id = match resolved.effective_profile {
            RuntimeProfile::AutoTuning => 0,
            RuntimeProfile::Balanced => 1,
            RuntimeProfile::GamingMode => 2,
            RuntimeProfile::BatteryMode => 3,
            RuntimeProfile::CapacityPriority => 4,
        };
        self.ipc_pub.publish(PerfV2SharedCounters {
            magic: PERF_V2_MAGIC,
            version: 2,
            governor_active: u32::from(self.config.governor_enabled),
            os_total_bytes: os_total,
            os_used_bytes: os_used,
            os_avail_bytes: os_avail,
            slot2_logical_bytes: dimm_stats.allocated_logical_bytes as u64,
            slot2_physical_bytes: dimm_stats.total_physical_bytes as u64,
            live_amplification_x100: (dimm_stats.effective_compression_ratio * 100.0) as u64,
            logical_bandwidth_mbs: (last_bw_gbs * 1000.0) as u64,
            peak_bandwidth_mbs: (peak_bw_gbs * 1000.0) as u64,
            total_reclaimed_bytes: self.cumulative_reclaimed_bytes,
            commit_churn_mbs: self.telemetry.latest_commit_churn_mbs as u64,
            ssd_guard_throttles: self.telemetry.ssd_guard_throttle_count,
            page_faults_total: health.hardware_faults_total,
            cpu_overhead_permille: (health.governor_cpu_overhead_pct * 10.0) as u32,
            effective_profile_id: profile_id,
        });

        (
            os_total,
            os_avail,
            os_commit_total,
            os_commit_avail,
            os_load_pct,
            dimm_stats,
            health,
            governor_event,
        )
    }

    /// Executes a policy-ordered gentle reclaim step (`BackgroundReclaim` apps first, then `Balanced`;
    /// strictly skips `Protected`, `NativePriority`, `CapacityPriority`, `Excluded`, `HyperDimmAccelerated`,
    /// and any foreground PID).
    pub fn execute_policy_reclaim_step(
        &self,
        procs: &[ProcessRamInfo],
        os_total_bytes: u64,
        os_avail_bytes: u64,
        target_load_pct: u32,
        max_step_mb: u64,
        max_procs: usize,
    ) -> (u64, usize) {
        let step_cap_bytes = max_step_mb.max(32) * 1_048_576;
        let used_before = os_total_bytes.saturating_sub(os_avail_bytes);
        let budget_bytes = if target_load_pct == 0 || os_total_bytes == 0 {
            step_cap_bytes
        } else {
            let target_used =
                ((os_total_bytes as u128) * (target_load_pct.min(99) as u128) / 100) as u64;
            if used_before <= target_used {
                return (0, 0);
            }
            used_before.saturating_sub(target_used).min(step_cap_bytes)
        };

        // Priority tier 0 = `BackgroundReclaim` (Steam, Discord, idle helpers), tier 1 = `Balanced`
        let mut eligible: Vec<(u8, u64, u32)> = Vec::new();
        for p in procs {
            if p.is_foreground || p.working_set_bytes < 32 * 1_048_576 {
                continue;
            }
            let key = if p.name.eq_ignore_ascii_case("steamwebhelper.exe") {
                "steam.exe"
            } else {
                p.name.as_str()
            };
            let pol = self.config.policy_for_app(key);
            let tier = match pol {
                AppMemoryPolicy::BackgroundReclaim => 0u8,
                AppMemoryPolicy::Balanced => 1u8,
                AppMemoryPolicy::Protected
                | AppMemoryPolicy::NativePriority
                | AppMemoryPolicy::Excluded
                | AppMemoryPolicy::CapacityPriority
                | AppMemoryPolicy::HyperDimmAccelerated => continue,
            };
            eligible.push((tier, p.working_set_bytes, p.pid));
        }

        // Sort by tier ascending (`BackgroundReclaim` first), then largest working set descending
        eligible.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));

        let mut freed_total = 0u64;
        let mut trimmed_cnt = 0usize;
        for (_, _, pid) in eligible {
            if trimmed_cnt >= max_procs.max(1) || freed_total >= budget_bytes {
                break;
            }
            if let Some(freed) = trim_process_by_pid_safe(pid, 32) {
                trimmed_cnt += 1;
                freed_total = freed_total.saturating_add(freed);
            }
        }
        (freed_total, trimmed_cnt)
    }
}
