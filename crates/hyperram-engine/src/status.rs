// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! `status` command: Live Windows 11 RAM, Flex-Mode & CPU Cache X-Ray.

use hyperram_win11::{
    query_cpu_caches, query_system_ram, top_ram_processes, CpuCacheTopology, ProcessRamInfo,
    SystemRamSnapshot,
};

const GIB: f64 = (1024 * 1024 * 1024) as f64;
const MIB: f64 = (1024 * 1024) as f64;
const FLEX_DUAL_CHANNEL_BOUNDARY_BYTES: u64 = 8 * 1024 * 1024 * 1024;

const CRITICAL_SYSTEM_NAMES: &[&str] = &[
    "smss.exe",
    "csrss.exe",
    "wininit.exe",
    "services.exe",
    "lsass.exe",
    "winlogon.exe",
    "dwm.exe",
    "svchost.exe",
    "MemCompression",
    "MemCompression.exe",
    "System",
    "Registry",
    "Secure System",
];

/// Complete live telemetry snapshot gathered for `status`.
#[derive(Debug, Clone)]
pub struct LiveStatusReport {
    pub ram: SystemRamSnapshot,
    pub caches: CpuCacheTopology,
    pub avx2_supported: bool,
    pub foreground_process: Option<ProcessRamInfo>,
    pub top_processes: Vec<ProcessRamInfo>,
}

#[inline]
pub fn detect_avx2() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

#[inline]
pub fn is_critical_system_name(name: &str) -> bool {
    CRITICAL_SYSTEM_NAMES
        .iter()
        .any(|c| name.eq_ignore_ascii_case(c))
}

/// Collects live Windows 11 RAM, Virtual Commit, CPU Cache topology, and Top `top_limit` processes.
pub fn collect_live_status(top_limit: usize) -> Result<LiveStatusReport, String> {
    let ram = query_system_ram()?;
    let caches = query_cpu_caches()?;
    let scan_limit = top_limit.max(256);
    let mut all_sampled = top_ram_processes(scan_limit);
    let foreground_process = all_sampled.iter().find(|p| p.is_foreground).cloned();
    all_sampled.truncate(top_limit);
    Ok(LiveStatusReport {
        ram,
        caches,
        avx2_supported: detect_avx2(),
        foreground_process,
        top_processes: all_sampled,
    })
}

/// Formats a [`LiveStatusReport`] into a clear human-readable X-Ray table.
pub fn render_status_report(rep: &LiveStatusReport) -> String {
    let mut out = String::with_capacity(4096);
    let used_phys = rep
        .ram
        .total_phys_bytes
        .saturating_sub(rep.ram.avail_phys_bytes);
    let used_commit = rep
        .ram
        .total_commit_bytes
        .saturating_sub(rep.ram.avail_commit_bytes);

    out.push_str("========================================================================================\n");
    out.push_str("HyperRAM Engine — Windows 11 Live RAM, Flex-Mode & CPU Cache X-Ray\n");
    out.push_str("========================================================================================\n");

    out.push_str(&format!(
        "Physical RAM       : Total {:>6.2} GiB | Used {:>6.2} GiB ({:>2}%) | Free {:>6.2} GiB ({:.0} MiB)\n",
        rep.ram.total_phys_bytes as f64 / GIB,
        used_phys as f64 / GIB,
        rep.ram.memory_load_pct,
        rep.ram.avail_phys_bytes as f64 / GIB,
        rep.ram.avail_phys_bytes as f64 / MIB,
    ));
    out.push_str(&format!(
        "Virtual Commit     : Total {:>6.2} GiB | Used {:>6.2} GiB       | Free {:>6.2} GiB ({:.0} MiB)\n",
        rep.ram.total_commit_bytes as f64 / GIB,
        used_commit as f64 / GIB,
        rep.ram.avail_commit_bytes as f64 / GIB,
        rep.ram.avail_commit_bytes as f64 / MIB,
    ));

    let spill_over_8g = used_phys.saturating_sub(FLEX_DUAL_CHANNEL_BOUNDARY_BYTES);
    let headroom_8g = FLEX_DUAL_CHANNEL_BOUNDARY_BYTES.saturating_sub(used_phys);
    let risk_banner = if rep.ram.flex_mode_single_channel_risk {
        if spill_over_8g > 0 {
            format!(
                "ACTIVE RISK (Spilled {:.2} GiB past 8.00 GiB Dual-Channel boundary into 19.2 GB/s Single-Channel ChB!)",
                spill_over_8g as f64 / GIB
            )
        } else {
            format!(
                "ACTIVE RISK (Low Free Virtual Commit {:.2} GiB < 4.00 GiB guard; {:.2} GiB Dual-Channel headroom left)",
                rep.ram.avail_commit_bytes as f64 / GIB,
                headroom_8g as f64 / GIB
            )
        }
    } else {
        format!(
            "SAFE (100% within [0, 8.00 GiB) 38.4 GB/s Dual-Channel Zone; {:.2} GiB headroom)",
            headroom_8g as f64 / GIB
        )
    };
    out.push_str(&format!("Flex-Mode 4+8 GiB  : {risk_banner}\n"));

    let l1d_per_core = if rep.caches.physical_cores > 0 {
        rep.caches.l1d_total_kb / rep.caches.physical_cores
    } else {
        rep.caches.l1d_total_kb
    };
    let l2_per_core = if rep.caches.physical_cores > 0 {
        rep.caches.l2_total_kb / rep.caches.physical_cores
    } else {
        rep.caches.l2_total_kb
    };
    out.push_str(&format!(
        "CPU & Cache X-Ray  : {}C/{}T | AVX2={} | L1d={} KiB ({} KiB/core) | L2={} KiB ({} KiB/core) | L3={} KiB ({:.1} MiB)\n",
        rep.caches.physical_cores,
        rep.caches.logical_cpus,
        if rep.avx2_supported { "YES (16x 256-bit YMM)" } else { "NO (Scalar Fallback)" },
        rep.caches.l1d_total_kb,
        l1d_per_core,
        rep.caches.l2_total_kb,
        l2_per_core,
        rep.caches.l3_total_kb,
        rep.caches.l3_total_kb as f64 / 1024.0,
    ));
    if let Some(ref fg) = rep.foreground_process {
        out.push_str(&format!(
            "Foreground Window  : PID {} ({}, WS {:.2} MiB) -> [FG-PROTECTED] (immune to working-set trim)\n",
            fg.pid,
            fg.name,
            fg.working_set_bytes as f64 / MIB,
        ));
    } else {
        out.push_str("Foreground Window  : None / Headless Desktop Session ([FG-PROTECTED] guard active)\n");
    }

    out.push_str("----------------------------------------------------------------------------------------\n");
    out.push_str(&format!(
        "Top {} RAM-Hungry Windows 11 Processes (Sorted by Physical Working Set):\n",
        rep.top_processes.len()
    ));
    out.push_str("Rank  PID      Process Name                  Working Set    Peak WS     Priv Commit  Status\n");
    out.push_str("----  -------  ----------------------------  -----------  -----------  -----------  ----------------\n");

    let self_pid = std::process::id();
    for (idx, p) in rep.top_processes.iter().enumerate() {
        let tag = if p.is_foreground {
            "[FG-PROTECTED]"
        } else if p.pid == 0 || p.pid == 4 || p.pid == self_pid || is_critical_system_name(&p.name)
        {
            "[SYS-PROTECTED]"
        } else {
            "[IDLE-ELIGIBLE]"
        };
        let display_name = if p.name.chars().count() > 28 {
            let truncated: String = p.name.chars().take(25).collect();
            format!("{truncated}...")
        } else {
            p.name.clone()
        };
        out.push_str(&format!(
            "#{:<3}  {:<7}  {:<28}  {:>7.2} MiB  {:>7.2} MiB  {:>7.2} MiB  {}\n",
            idx + 1,
            p.pid,
            display_name,
            p.working_set_bytes as f64 / MIB,
            p.peak_working_set_bytes as f64 / MIB,
            p.private_commit_bytes as f64 / MIB,
            tag,
        ));
    }
    out.push_str("========================================================================================\n");
    out
}

/// Executes the `status` CLI command and prints the live X-Ray report.
pub fn run_status_command() -> Result<LiveStatusReport, String> {
    let report = collect_live_status(15)?;
    print!("{}", render_status_report(&report));
    Ok(report)
}
