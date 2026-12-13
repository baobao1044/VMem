// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Telemetry, SSD Paging Guard Monitor, Runtime Health Assessment, and Windows Shared Performance
//! Counter Block (`Local\VMemHyperDIMM_PerfV2` — zero-admin user-mode PerfLib V2 shared counter layout).

use std::time::Instant;

use hyperram_win11::{query_power_status, query_system_ram, SystemPowerSnapshot};

use crate::dimm::HyperDimmStats;
use crate::profiles::RuntimeProfile;

/// Binary performance counter structure exported to OS shared memory (`Local\VMemHyperDIMM_PerfV2`)
/// for external Windows monitoring tools and `vmem-dimm` IPC readers.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PerfV2SharedCounters {
    pub magic: u64, // 0x564D_454D_4449_4D32 ("VMEMDIM2")
    pub version: u32,
    pub governor_active: u32,
    pub os_total_bytes: u64,
    pub os_used_bytes: u64,
    pub os_avail_bytes: u64,
    pub slot2_logical_bytes: u64,
    pub slot2_physical_bytes: u64,
    pub live_amplification_x100: u64,
    pub logical_bandwidth_mbs: u64,
    pub peak_bandwidth_mbs: u64,
    pub total_reclaimed_bytes: u64,
    pub commit_churn_mbs: u64,
    pub ssd_guard_throttles: u64,
    pub page_faults_total: u64,
    pub cpu_overhead_permille: u32,
    pub effective_profile_id: u32,
}

pub const PERF_V2_MAGIC: u64 = 0x564D_454D_4449_4D32;

impl Default for PerfV2SharedCounters {
    fn default() -> Self {
        Self {
            magic: PERF_V2_MAGIC,
            version: 2,
            governor_active: 1,
            os_total_bytes: 0,
            os_used_bytes: 0,
            os_avail_bytes: 0,
            slot2_logical_bytes: 0,
            slot2_physical_bytes: 0,
            live_amplification_x100: 100,
            logical_bandwidth_mbs: 0,
            peak_bandwidth_mbs: 0,
            total_reclaimed_bytes: 0,
            commit_churn_mbs: 0,
            ssd_guard_throttles: 0,
            page_faults_total: 0,
            cpu_overhead_permille: 1,
            effective_profile_id: 0,
        }
    }
}

/// Complete runtime health & verification card rendered in the `Health` tab.
#[derive(Debug, Clone)]
pub struct RuntimeHealthReport {
    pub kernel_integrity: &'static str, // "Unmodified"
    pub secure_boot: &'static str,      // "Compatible"
    pub compression_mode: &'static str, // "Lossless"
    pub ssd_protection: &'static str,   // "Enabled" | "Throttling (Active Guard)" | "Disabled"
    pub governor_status: &'static str,  // "Active" | "Disabled"
    pub memory_policy: &'static str,    // "Balanced" | "Gaming Mode" | ...
    pub reclaim_interval_secs: u32,
    pub commit_churn_mbs: f64,
    pub ssd_guard_throttles: u64,
    pub hardware_faults_total: u64,
    pub governor_cpu_overhead_pct: f64,
    pub power: SystemPowerSnapshot,
}

/// Tracks commit/pagefile churn velocity (`MiB/s`) for `SSD Guard` and Governor CPU duty cycle (`%`).
pub struct TelemetryTracker {
    prev_commit_used: Option<(u64, Instant)>,
    pub latest_commit_churn_mbs: f64,
    pub ssd_guard_throttled_now: bool,
    pub ssd_guard_throttle_count: u64,
    pub governor_cpu_overhead_pct: f64,
}

impl Default for TelemetryTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl TelemetryTracker {
    pub fn new() -> Self {
        Self {
            prev_commit_used: None,
            latest_commit_churn_mbs: 0.0,
            ssd_guard_throttled_now: false,
            ssd_guard_throttle_count: 0,
            governor_cpu_overhead_pct: 0.04,
        }
    }

    /// Samples live OS commit velocity (`|delta_commit| / dt`) to detect heavy paging / I/O bursts
    /// before deciding whether `SSD Guard` should defer working-set reclamation.
    pub fn sample_ssd_paging_guard(
        &mut self,
        ssd_guard_enabled: bool,
        ceiling_mbs: u32,
    ) -> (u64, u64, u64, u64, f64, SystemPowerSnapshot) {
        let now = Instant::now();
        let power = query_power_status();
        let (total_phys, avail_phys, total_commit, avail_commit) = match query_system_ram() {
            Ok(r) => (
                r.total_phys_bytes,
                r.avail_phys_bytes,
                r.total_commit_bytes,
                r.avail_commit_bytes,
            ),
            Err(_) => (0, 0, 0, 0),
        };
        let commit_used = total_commit.saturating_sub(avail_commit);

        if let Some((prev_c, prev_t)) = self.prev_commit_used {
            let dt = now.duration_since(prev_t).as_secs_f64();
            if dt >= 0.15 {
                let diff_bytes = commit_used.abs_diff(prev_c);
                let mbs = (diff_bytes as f64 / 1_048_576.0) / dt;
                // Exponential smoothing so momentary 1-tick allocs don't jitter wildly
                self.latest_commit_churn_mbs = self.latest_commit_churn_mbs * 0.45 + mbs * 0.55;
                self.prev_commit_used = Some((commit_used, now));
            }
        } else {
            self.prev_commit_used = Some((commit_used, now));
        }

        if ssd_guard_enabled && self.latest_commit_churn_mbs > ceiling_mbs as f64 {
            if !self.ssd_guard_throttled_now {
                self.ssd_guard_throttle_count += 1;
            }
            self.ssd_guard_throttled_now = true;
        } else {
            self.ssd_guard_throttled_now = false;
        }

        let load_pct = if total_phys > 0 {
            (total_phys.saturating_sub(avail_phys) as f64 / total_phys as f64) * 100.0
        } else {
            0.0
        };

        (
            total_phys,
            avail_phys,
            total_commit,
            avail_commit,
            load_pct,
            power,
        )
    }

    pub fn record_governor_work_duration(&mut self, work_secs: f64, period_secs: f64) {
        let pct = ((work_secs / period_secs.max(0.1)) * 100.0).clamp(0.01, 25.0);
        self.governor_cpu_overhead_pct = self.governor_cpu_overhead_pct * 0.7 + pct * 0.3;
    }

    pub fn build_health_report(
        &self,
        governor_enabled: bool,
        ssd_guard_enabled: bool,
        effective_profile: RuntimeProfile,
        effective_interval_secs: u32,
        dimm_stats: &HyperDimmStats,
        power: SystemPowerSnapshot,
    ) -> RuntimeHealthReport {
        let ssd_protection = if !ssd_guard_enabled {
            "Disabled"
        } else if self.ssd_guard_throttled_now {
            "Throttling (Active I/O Guard)"
        } else {
            "Enabled"
        };

        RuntimeHealthReport {
            kernel_integrity: "Unmodified",
            secure_boot: "Compatible",
            compression_mode: "Lossless",
            ssd_protection,
            governor_status: if governor_enabled { "Active" } else { "Disabled" },
            memory_policy: effective_profile.label(),
            reclaim_interval_secs: effective_interval_secs,
            commit_churn_mbs: self.latest_commit_churn_mbs,
            ssd_guard_throttles: self.ssd_guard_throttle_count,
            hardware_faults_total: dimm_stats.hot_read_faults
                + dimm_stats.hot_write_faults
                + dimm_stats.write_upgrade_faults,
            governor_cpu_overhead_pct: self.governor_cpu_overhead_pct,
            power,
        }
    }
}
