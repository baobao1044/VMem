// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! `optimize [--apply] [--min-mb <N>]` command: Safe Windows 11 Working-Set Optimizer.

use hyperram_win11::{query_system_ram, reclaim_idle_working_sets, ReclaimReport, SystemRamSnapshot};

const GIB: f64 = (1024 * 1024 * 1024) as f64;
const MIB: f64 = (1024 * 1024) as f64;

/// Default minimum physical working-set threshold (MiB) for candidate background processes.
pub const DEFAULT_MIN_WORKING_SET_MB: u64 = 32;

/// Configuration for the safe Windows 11 working-set optimizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OptimizeConfig {
    pub apply: bool,
    pub min_working_set_mb: u64,
}

impl Default for OptimizeConfig {
    fn default() -> Self {
        Self {
            apply: false,
            min_working_set_mb: DEFAULT_MIN_WORKING_SET_MB,
        }
    }
}

/// Complete telemetry before and after running `optimize`.
#[derive(Debug, Clone)]
pub struct OptimizeExecution {
    pub config: OptimizeConfig,
    pub ram_before: SystemRamSnapshot,
    pub ram_after: SystemRamSnapshot,
    pub report: ReclaimReport,
}

/// Runs the safe Windows 11 Working-Set Optimizer (`dry_run = !config.apply`).
pub fn execute_optimize(config: OptimizeConfig) -> Result<OptimizeExecution, String> {
    let ram_before = query_system_ram()?;
    let dry_run = !config.apply;
    let report = reclaim_idle_working_sets(config.min_working_set_mb, dry_run);
    let ram_after = if dry_run {
        ram_before.clone()
    } else {
        query_system_ram().unwrap_or_else(|_| ram_before.clone())
    };
    Ok(OptimizeExecution {
        config,
        ram_before,
        ram_after,
        report,
    })
}

/// Formats an [`OptimizeExecution`] summary report.
pub fn render_optimize_report(exec: &OptimizeExecution) -> String {
    let mut out = String::with_capacity(2048);
    out.push_str("========================================================================================\n");
    if exec.report.dry_run {
        out.push_str("HyperRAM Safe Windows 11 Working-Set Optimizer — DRY-RUN MODE (Zero Processes Modified)\n");
    } else {
        out.push_str("HyperRAM Safe Windows 11 Working-Set Optimizer — LIVE APPLY MODE (Foreground Protected)\n");
    }
    out.push_str("========================================================================================\n");

    out.push_str(&format!(
        "Threshold & Safety : min_working_set >= {} MiB | Skips Foreground Window + Critical Win11 PIDs\n",
        exec.config.min_working_set_mb
    ));
    out.push_str(&format!(
        "Process Audit      : Inspected={} | Eligible Background={} | Trimmed={}\n",
        exec.report.inspected_processes,
        exec.report.eligible_processes,
        exec.report.trimmed_processes,
    ));

    let before_avail = exec.report.avail_phys_before;
    let after_avail = exec.report.avail_phys_after;
    let used_before = exec
        .ram_before
        .total_phys_bytes
        .saturating_sub(before_avail);
    let used_after = exec
        .ram_after
        .total_phys_bytes
        .saturating_sub(after_avail);

    if exec.report.dry_run {
        out.push_str(&format!(
            "Eligible WS Bloat  : {:.2} MiB ({:.2} GiB) across {} idle background processes\n",
            exec.report.estimated_or_freed_bytes as f64 / MIB,
            exec.report.estimated_or_freed_bytes as f64 / GIB,
            exec.report.eligible_processes,
        ));
        out.push_str(&format!(
            "Current Free RAM   : {:.2} MiB ({:.2} GiB free / {:.2} GiB used, load {}%)\n",
            before_avail as f64 / MIB,
            before_avail as f64 / GIB,
            used_before as f64 / GIB,
            exec.ram_before.memory_load_pct,
        ));
        out.push_str("Next Step          : Re-run with `--apply` to safely trim idle background working sets.\n");
    } else {
        let net_avail_delta = (after_avail as i128) - (before_avail as i128);
        out.push_str(&format!(
            "Per-Process Freed  : {:+.2} MiB ({:+.2} GiB) working-set pages released to Standby/Free lists\n",
            exec.report.estimated_or_freed_bytes as f64 / MIB,
            exec.report.estimated_or_freed_bytes as f64 / GIB,
        ));
        out.push_str(&format!(
            "Free Physical RAM  : Before {:>7.2} MiB ({:.2} GiB) -> After {:>7.2} MiB ({:.2} GiB) | Net {:+.2} MiB\n",
            before_avail as f64 / MIB,
            before_avail as f64 / GIB,
            after_avail as f64 / MIB,
            after_avail as f64 / GIB,
            net_avail_delta as f64 / MIB,
        ));
        out.push_str(&format!(
            "Used Physical RAM  : Before {:>6.2} GiB ({:>2}%) -> After {:>6.2} GiB ({:>2}%) | Flex-Mode Risk: {} -> {}\n",
            used_before as f64 / GIB,
            exec.ram_before.memory_load_pct,
            used_after as f64 / GIB,
            exec.ram_after.memory_load_pct,
            exec.ram_before.flex_mode_single_channel_risk,
            exec.ram_after.flex_mode_single_channel_risk,
        ));
    }

    out.push_str("========================================================================================\n");
    out
}

/// Executes the `optimize` CLI command and prints the summary.
pub fn run_optimize_command(config: OptimizeConfig) -> Result<OptimizeExecution, String> {
    let exec = execute_optimize(config)?;
    print!("{}", render_optimize_report(&exec));
    Ok(exec)
}
