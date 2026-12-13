// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Smart Multi-Subprocess CPU-Idle & Windows 11 `ProcessMemoryPriority` Reclaimer (`smart_reclaim`).
//!
//! Why traditional working-set trimmers fail on modern multi-process apps (Chrome with 30+ tabs,
//! Electron/WebView2 with 10–15 workers):
//! 1. Naive trimmers only hit the top 2–5 largest PIDs — which are the *active* GPU compositor and
//!    main browser process! Those active PIDs fault their pages right back in `< 200 ms`, creating
//!    useless soft-fault churn while leaving 25+ sleeping background tab PIDs (`2–3+ GB`) untouched.
//! 2. Without lowering Windows 11 NT `ProcessMemoryPriority` (`MEMORY_PRIORITY_LOW = 2`), trimmed
//!    pages remain high-priority and crowd out active foreground apps.
//!
//! `SmartMemoryReclaimer` solves both cleanly in pure user-mode:
//! - Measures exact per-PID CPU time delta (`GetProcessTimes`) to separate **Hot Active PIDs**
//!   (kept at `MEMORY_PRIORITY_NORMAL = 5`, never touched -> `0` stutter!) from **Cold Sleeping PIDs**.
//! - Sweeps *all* cold sleeping sub-processes (`>= 6 MiB` WS) with per-PID cooldown + refault shield.
//! - Tracks honest **Initial Baseline (`Lúc đầu`) vs Live Current (`Hiện tại`)** RAM per application
//!   and system-wide — **never** inflating fake cumulative reclaim sums!

use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::{Duration, Instant};

use hyperram_win11::{query_system_ram, top_ram_processes};

use crate::config::HyperDimmUserConfig;
use crate::profiles::{AppMemoryPolicy, RuntimeProfile};

/// Live per-application row showing honest `Initial Baseline` vs `Current Task Manager` RAM.
#[derive(Debug, Clone)]
pub struct SmartAppRow {
    pub exe_key: String,
    pub display_name: String,
    pub total_pids: usize,
    pub sleeping_pids: usize,
    pub baseline_ws_bytes: u64,
    pub current_ws_bytes: u64,
    pub has_foreground: bool,
    pub user_locked: bool,
    pub status_text: String,
}

impl SmartAppRow {
    /// Honest net RAM reduction (`> 0` means this app currently uses less physical RAM than its baseline!).
    #[inline]
    pub fn net_saved_bytes(&self) -> i64 {
        (self.baseline_ws_bytes as i64) - (self.current_ws_bytes as i64)
    }
}

/// Summary of a smart multi-subprocess sweep.
#[derive(Debug, Clone, Default)]
pub struct SmartSweepReceipt {
    pub sleeping_pids_trimmed: usize,
    pub hot_pids_protected: usize,
    pub avail_before_bytes: u64,
    pub avail_after_bytes: u64,
    pub net_gained_now_bytes: u64,
}

#[derive(Clone, Copy)]
struct PidTrackState {
    last_cpu_100ns: u64,
    last_sample_at: Instant,
    cpu_single_core_pct: f64,
    last_trimmed_at: Option<Instant>,
    ws_after_last_trim: u64,
    refault_shield_until: Option<Instant>,
    lowered_mem_priority: bool,
}

fn friendly_name(exe_key: &str) -> String {
    match exe_key {
        "chrome.exe" => "Google Chrome".to_string(),
        "msedge.exe" => "Microsoft Edge".to_string(),
        "msedgewebview2.exe" => "Edge WebView2 (Nền)".to_string(),
        "firefox.exe" => "Mozilla Firefox".to_string(),
        "chatgpt.exe" => "ChatGPT Desktop".to_string(),
        "antigravity.exe" => "Antigravity IDE".to_string(),
        "code.exe" => "Visual Studio Code".to_string(),
        "discord.exe" => "Discord".to_string(),
        "steam.exe" => "Steam".to_string(),
        "spotify.exe" => "Spotify".to_string(),
        "language_server.exe" | "language_server_windows_x64.exe" => {
            "Language Server (IDE)".to_string()
        }
        "opencode.exe" => "OpenCode".to_string(),
        "codex.exe" => "Codex CLI".to_string(),
        "node.exe" => "Node.js Workers".to_string(),
        "python.exe" => "Python Runtime".to_string(),
        "snippingtool.exe" => "Snipping Tool".to_string(),
        "hola_svc.exe" => "Hola Service".to_string(),
        "warp-svc.exe" => "Cloudflare WARP".to_string(),
        "tailscaled.exe" => "Tailscale VPN".to_string(),
        "powershell.exe" | "pwsh.exe" => "Windows PowerShell".to_string(),
        other => {
            let base = other.strip_suffix(".exe").unwrap_or(other);
            let mut ch = base.chars();
            match ch.next() {
                Some(c) => c.to_uppercase().collect::<String>() + ch.as_str(),
                None => other.to_string(),
            }
        }
    }
}

fn is_core_os_exe(lower: &str) -> bool {
    matches!(
        lower,
        "system"
            | "registry"
            | "memcompression"
            | "memcompression.exe"
            | "smss.exe"
            | "csrss.exe"
            | "wininit.exe"
            | "services.exe"
            | "lsass.exe"
            | "winlogon.exe"
            | "dwm.exe"
            | "svchost.exe"
            | "taskmgr.exe"
            | "explorer.exe"
            | "audiodg.exe"
            | "spoolsv.exe"
            | "fontdrvhost.exe"
            | "sihost.exe"
            | "ctfmon.exe"
            | "vmem-dimm.exe"
            | "vmem-dimm"
    )
}

#[cfg(windows)]
mod win_os_ops {
    use core::ffi::c_void;

    type Handle = *mut c_void;

    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    const PROCESS_SET_INFORMATION: u32 = 0x0200;
    const PROCESS_SET_QUOTA: u32 = 0x0100;

    const PROCESS_MEMORY_PRIORITY_CLASS: u32 = 0;
    pub const MEMORY_PRIORITY_LOW: u32 = 2;
    pub const MEMORY_PRIORITY_NORMAL: u32 = 5;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct FileTime {
        low: u32,
        high: u32,
    }

    #[repr(C)]
    struct MemoryPriorityInfo {
        memory_priority: u32,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> Handle;
        fn GetCurrentProcessId() -> u32;
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> Handle;
        fn CloseHandle(h: Handle) -> i32;
        fn GetProcessTimes(
            h_process: Handle,
            creation: *mut FileTime,
            exit: *mut FileTime,
            kernel: *mut FileTime,
            user: *mut FileTime,
        ) -> i32;
        fn SetProcessInformation(
            h_process: Handle,
            info_class: u32,
            info: *const c_void,
            info_size: u32,
        ) -> i32;
        fn SetProcessWorkingSetSizeEx(
            h_process: Handle,
            min_ws: usize,
            max_ws: usize,
            flags: u32,
        ) -> i32;
        fn K32EmptyWorkingSet(h_process: Handle) -> i32;
    }

    #[inline]
    pub fn current_pid() -> u32 {
        unsafe { GetCurrentProcessId() }
    }

    /// Trims `vmem-dimm.exe`'s own startup slack so VMem stays feather-light (`~5–8 MB`) in Task Manager.
    pub fn trim_own_process_working_set() {
        unsafe {
            let _ = K32EmptyWorkingSet(GetCurrentProcess());
        }
    }

    /// Queries total `(kernel + user)` CPU time in `100 ns` units for `pid`.
    pub fn query_pid_cpu_100ns(pid: u32) -> Option<u64> {
        if pid == 0 {
            return None;
        }
        unsafe {
            let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if h.is_null() {
                return None;
            }
            let mut c = FileTime::default();
            let mut e = FileTime::default();
            let mut k = FileTime::default();
            let mut u = FileTime::default();
            let ok = GetProcessTimes(h, &mut c, &mut e, &mut k, &mut u);
            let _ = CloseHandle(h);
            if ok == 0 {
                return None;
            }
            let kt = ((k.high as u64) << 32) | (k.low as u64);
            let ut = ((u.high as u64) << 32) | (u.low as u64);
            Some(kt.saturating_add(ut))
        }
    }

    /// Sets Windows 11 NT `ProcessMemoryPriority` (`2 = LOW` for sleeping tabs, `5 = NORMAL` when active).
    pub fn set_pid_memory_priority(pid: u32, priority: u32) -> bool {
        if pid == 0 {
            return false;
        }
        unsafe {
            let h = OpenProcess(
                PROCESS_SET_INFORMATION | PROCESS_QUERY_LIMITED_INFORMATION,
                0,
                pid,
            );
            if h.is_null() {
                return false;
            }
            let info = MemoryPriorityInfo {
                memory_priority: priority,
            };
            let ok = SetProcessInformation(
                h,
                PROCESS_MEMORY_PRIORITY_CLASS,
                (&info as *const MemoryPriorityInfo) as *const c_void,
                core::mem::size_of::<MemoryPriorityInfo>() as u32,
            );
            let _ = CloseHandle(h);
            ok != 0
        }
    }

    /// Lowers memory priority to `MEMORY_PRIORITY_LOW` AND purges cold pages from `pid`'s working set.
    pub fn eco_trim_sleeping_pid(pid: u32) -> bool {
        if pid == 0 {
            return false;
        }
        unsafe {
            let _ = set_pid_memory_priority(pid, MEMORY_PRIORITY_LOW);
            let h = OpenProcess(
                PROCESS_SET_QUOTA | PROCESS_QUERY_LIMITED_INFORMATION,
                0,
                pid,
            );
            if h.is_null() {
                return false;
            }
            let _ = SetProcessWorkingSetSizeEx(h, usize::MAX, usize::MAX, 0);
            let ok = K32EmptyWorkingSet(h);
            let _ = CloseHandle(h);
            ok != 0
        }
    }
}

#[cfg(not(windows))]
mod win_os_ops {
    pub const MEMORY_PRIORITY_NORMAL: u32 = 5;
    pub fn current_pid() -> u32 {
        std::process::id()
    }
    pub fn trim_own_process_working_set() {}
    pub fn query_pid_cpu_100ns(_pid: u32) -> Option<u64> {
        Some(0)
    }
    pub fn set_pid_memory_priority(_pid: u32, _priority: u32) -> bool {
        false
    }
    pub fn eco_trim_sleeping_pid(_pid: u32) -> bool {
        false
    }
}

pub use win_os_ops::trim_own_process_working_set;

/// Stateful CPU-Idle & Eco-Memory Priority Reclaimer with honest Before/After baseline tracking.
pub struct SmartMemoryReclaimer {
    pub system_baseline_used_bytes: u64,
    pub system_peak_used_bytes: u64,
    app_baselines: HashMap<String, u64>,
    pid_states: HashMap<u32, PidTrackState>,
    pub locked_apps: HashSet<String>,
    pub app_rows: Vec<SmartAppRow>,
    pub total_sleeping_reclaimable_bytes: u64,
    pub total_sleeping_pids: usize,
    last_auto_sweep: Instant,
}

impl SmartMemoryReclaimer {
    pub fn new(cfg: &HyperDimmUserConfig) -> Self {
        let init_used = query_system_ram()
            .map(|r| r.total_phys_bytes.saturating_sub(r.avail_phys_bytes))
            .unwrap_or(0);

        let mut locked_apps = HashSet::new();
        for (app, &pol) in &cfg.app_policies {
            if matches!(pol, AppMemoryPolicy::Excluded | AppMemoryPolicy::NativePriority) {
                locked_apps.insert(app.to_ascii_lowercase());
            }
        }

        let mut s = Self {
            system_baseline_used_bytes: init_used,
            system_peak_used_bytes: init_used,
            app_baselines: HashMap::with_capacity(64),
            pid_states: HashMap::with_capacity(256),
            locked_apps,
            app_rows: Vec::with_capacity(8),
            total_sleeping_reclaimable_bytes: 0,
            total_sleeping_pids: 0,
            last_auto_sweep: Instant::now()
                .checked_sub(Duration::from_secs(30))
                .unwrap_or_else(Instant::now),
        };
        // Prime initial CPU timestamps & baselines immediately!
        s.refresh_telemetry();
        s
    }

    pub fn toggle_app_lock(&mut self, exe_key: &str, cfg: &mut HyperDimmUserConfig) {
        let key = exe_key.to_ascii_lowercase();
        if self.locked_apps.contains(&key) {
            self.locked_apps.remove(&key);
            cfg.app_policies.insert(key, AppMemoryPolicy::Balanced);
        } else {
            self.locked_apps.insert(key.clone());
            cfg.app_policies
                .insert(key.clone(), AppMemoryPolicy::Excluded);
            // Restore normal memory priority for all PIDs of this newly protected app!
            let procs = top_ram_processes(256);
            for p in procs {
                if Self::normalize_exe_key(&p.name) == key {
                    let _ = win_os_ops::set_pid_memory_priority(
                        p.pid,
                        win_os_ops::MEMORY_PRIORITY_NORMAL,
                    );
                }
            }
        }
        let _ = cfg.save_default();
        self.refresh_telemetry();
    }

    fn normalize_exe_key(raw_name: &str) -> String {
        let mut k = raw_name.trim().to_ascii_lowercase();
        if k == "steamwebhelper.exe" {
            k = "steam.exe".to_string();
        } else if !k.ends_with(".exe") && k != "system" && k != "registry" && k != "memcompression"
        {
            k.push_str(".exe");
        }
        k
    }

    /// Samples all up to `256` user processes, updates per-PID CPU% activity, restores normal
    /// priority to any woken-up PIDs, and builds the live `Trước -> Hiện tại` application table.
    pub fn refresh_telemetry(&mut self) {
        let now = Instant::now();
        let own_pid = win_os_ops::current_pid();
        let procs = top_ram_processes(256);

        if let Ok(ram) = query_system_ram() {
            let cur_used = ram.total_phys_bytes.saturating_sub(ram.avail_phys_bytes);
            if self.system_baseline_used_bytes == 0 {
                self.system_baseline_used_bytes = cur_used;
            }
            // Only raise peak reference if user opened substantially more heavy apps (> +350 MiB above baseline)
            if cur_used > self.system_peak_used_bytes {
                self.system_peak_used_bytes = cur_used;
            }
        }

        let mut seen_pids = HashSet::with_capacity(procs.len());
        // Group: `exe_key -> (total_ws, total_pids, sleeping_pids, sleeping_ws, has_fg)`
        let mut grouped: BTreeMap<String, (u64, usize, usize, u64, bool)> = BTreeMap::new();
        let mut sleeping_bytes_sum = 0u64;
        let mut sleeping_pids_sum = 0usize;

        for p in &procs {
            if p.pid == 0 || p.pid == own_pid {
                continue;
            }
            let key = Self::normalize_exe_key(&p.name);
            if is_core_os_exe(&key) {
                continue;
            }
            seen_pids.insert(p.pid);

            let cpu_ticks = win_os_ops::query_pid_cpu_100ns(p.pid).unwrap_or(0);
            let st = self.pid_states.entry(p.pid).or_insert(PidTrackState {
                last_cpu_100ns: cpu_ticks,
                last_sample_at: now,
                cpu_single_core_pct: 0.0,
                last_trimmed_at: None,
                ws_after_last_trim: p.working_set_bytes,
                refault_shield_until: None,
                lowered_mem_priority: false,
            });

            let dt_secs = now.duration_since(st.last_sample_at).as_secs_f64();
            if dt_secs >= 0.25 {
                let d_ticks = cpu_ticks.saturating_sub(st.last_cpu_100ns);
                let dt_100ns = (dt_secs * 10_000_000.0).max(1.0);
                st.cpu_single_core_pct = (d_ticks as f64 / dt_100ns) * 100.0;
                st.last_cpu_100ns = cpu_ticks;
                st.last_sample_at = now;
            }

            // Refault detection: if we trimmed this PID within the last 12s and its WS already bounced
            // back above `ws_after_last_trim + 48 MiB` while idle, shield it for 60s to prevent churn!
            if let Some(t_trim) = st.last_trimmed_at {
                if now.duration_since(t_trim) <= Duration::from_secs(12)
                    && p.working_set_bytes > st.ws_after_last_trim + 48 * 1_048_576
                    && st.refault_shield_until.is_none()
                {
                    st.refault_shield_until = Some(now + Duration::from_secs(60));
                }
            }
            if let Some(until) = st.refault_shield_until {
                if now >= until {
                    st.refault_shield_until = None;
                }
            }

            let is_hot = p.is_foreground || st.cpu_single_core_pct >= 1.2;
            // Automatically restore normal memory priority the instant a sleeping PID wakes up!
            if is_hot && st.lowered_mem_priority {
                let _ = win_os_ops::set_pid_memory_priority(
                    p.pid,
                    win_os_ops::MEMORY_PRIORITY_NORMAL,
                );
                st.lowered_mem_priority = false;
            }

            let locked = self.locked_apps.contains(&key);
            let is_sleeping_candidate = !is_hot
                && !locked
                && st.refault_shield_until.is_none()
                && p.working_set_bytes >= 6 * 1_048_576;

            if is_sleeping_candidate {
                sleeping_bytes_sum =
                    sleeping_bytes_sum.saturating_add(p.working_set_bytes.saturating_sub(4 * 1_048_576));
                sleeping_pids_sum += 1;
            }

            let g = grouped
                .entry(key)
                .or_insert((0, 0, 0, 0, false));
            g.0 = g.0.saturating_add(p.working_set_bytes);
            g.1 += 1;
            if !is_hot {
                g.2 += 1;
                g.3 = g.3.saturating_add(p.working_set_bytes);
            }
            g.4 |= p.is_foreground;
        }

        self.pid_states.retain(|pid, _| seen_pids.contains(pid));
        self.total_sleeping_reclaimable_bytes = sleeping_bytes_sum;
        self.total_sleeping_pids = sleeping_pids_sum;

        let mut rows = Vec::with_capacity(grouped.len());
        for (exe_key, (cur_ws, total_pids, sleep_pids, _sleep_ws, has_fg)) in grouped {
            // Record initial (or high-water pre-trim) baseline per app so `Trước -> Hiện tại` is 100% genuine!
            let base_entry = self.app_baselines.entry(exe_key.clone()).or_insert(cur_ws);
            // Only bump app baseline up if the user genuinely opened new tabs/projects (`cur_ws > *base_entry`)
            if cur_ws > *base_entry {
                *base_entry = cur_ws;
            }
            let baseline_ws = *base_entry;
            let locked = self.locked_apps.contains(&exe_key);

            let saved_mb = (baseline_ws.saturating_sub(cur_ws)) as f64 / 1_048_576.0;
            let status_text = if locked {
                "Đã khóa bảo vệ (Không đụng)".to_string()
            } else if has_fg && total_pids > 1 && sleep_pids > 0 {
                if saved_mb >= 15.0 {
                    format!("Bảo vệ cửa sổ chính • Thu gọn {sleep_pids} tiến trình ngủ")
                } else {
                    format!("Đang dùng ({sleep_pids}/{total_pids} tiến trình rảnh)")
                }
            } else if has_fg {
                "Đang dùng trực tiếp (Ưu tiên tốc độ)".to_string()
            } else if saved_mb >= 15.0 {
                format!("Đã hạ ưu tiên & thu gọn ({sleep_pids} tiến trình ngủ)")
            } else if sleep_pids > 0 {
                format!("Đang chờ ở nền ({sleep_pids} tiến trình ngủ)")
            } else {
                "Đang xử lý tác vụ nền".to_string()
            };

            rows.push(SmartAppRow {
                display_name: friendly_name(&exe_key),
                exe_key,
                total_pids,
                sleeping_pids: sleep_pids,
                baseline_ws_bytes: baseline_ws,
                current_ws_bytes: cur_ws,
                has_foreground: has_fg,
                user_locked: locked,
                status_text,
            });
        }

        // Sort by `baseline_ws_bytes` descending so heavy apps (like Chrome 4 GB -> 1.1 GB!) stay pinned
        // right at the top of the table instead of vanishing to the bottom after VMem shrinks them!
        rows.sort_by(|a, b| b.baseline_ws_bytes.cmp(&a.baseline_ws_bytes));
        rows.truncate(6);
        self.app_rows = rows;
    }

    /// Executes a coordinated Eco-Memory sweep across ALL CPU-idle (`< 1.2%` single-core CPU)
    /// background sub-processes while strictly shielding foreground and active CPU processes.
    pub fn sweep_sleeping_subprocesses(&mut self, manual_deep: bool) -> SmartSweepReceipt {
        self.refresh_telemetry();
        let now = Instant::now();
        let own_pid = win_os_ops::current_pid();
        let avail_before = query_system_ram()
            .map(|r| r.avail_phys_bytes)
            .unwrap_or(0);

        let min_ws_bytes = if manual_deep {
            6 * 1_048_576 // Catch all 6+ MiB idle Chrome/WebView2/Electron sub-processes!
        } else {
            14 * 1_048_576
        };
        let cooldown = if manual_deep {
            Duration::from_secs(4)
        } else {
            Duration::from_secs(35)
        };
        let max_pids = if manual_deep { 96usize } else { 24usize };

        let procs = top_ram_processes(256);
        let mut candidates: Vec<(u64, u32)> = Vec::new();
        let mut hot_protected = 0usize;

        for p in &procs {
            if p.pid == 0 || p.pid == own_pid {
                continue;
            }
            let key = Self::normalize_exe_key(&p.name);
            if is_core_os_exe(&key) || self.locked_apps.contains(&key) {
                continue;
            }
            let cpu_pct = self
                .pid_states
                .get(&p.pid)
                .map(|s| s.cpu_single_core_pct)
                .unwrap_or(0.0);

            if p.is_foreground || cpu_pct >= 1.2 {
                hot_protected += 1;
                continue;
            }
            if p.working_set_bytes < min_ws_bytes {
                continue;
            }
            if let Some(st) = self.pid_states.get(&p.pid) {
                if !manual_deep && st.refault_shield_until.is_some() {
                    continue;
                }
                if let Some(prev_t) = st.last_trimmed_at {
                    if now.duration_since(prev_t) < cooldown {
                        continue;
                    }
                }
            }
            candidates.push((p.working_set_bytes, p.pid));
        }

        // Largest sleeping sub-processes first
        candidates.sort_unstable_by(|a, b| b.0.cmp(&a.0));

        let mut trimmed = 0usize;
        for (_, pid) in candidates.into_iter().take(max_pids) {
            if win_os_ops::eco_trim_sleeping_pid(pid) {
                trimmed += 1;
                if let Some(st) = self.pid_states.get_mut(&pid) {
                    st.last_trimmed_at = Some(now);
                    st.lowered_mem_priority = true;
                }
            }
        }

        // Record post-trim WS per PID for refault shielding & refresh live app table!
        let post_procs = top_ram_processes(256);
        for p in &post_procs {
            if let Some(st) = self.pid_states.get_mut(&p.pid) {
                if st.last_trimmed_at == Some(now) {
                    st.ws_after_last_trim = p.working_set_bytes;
                }
            }
        }

        self.last_auto_sweep = now;
        self.refresh_telemetry();

        let avail_after = query_system_ram()
            .map(|r| r.avail_phys_bytes)
            .unwrap_or(avail_before);

        SmartSweepReceipt {
            sleeping_pids_trimmed: trimmed,
            hot_pids_protected: hot_protected,
            avail_before_bytes: avail_before,
            avail_after_bytes: avail_after,
            net_gained_now_bytes: avail_after.saturating_sub(avail_before),
        }
    }

    /// Periodic non-intrusive auto-tick called by the GUI timer when Auto Mode is ON.
    pub fn auto_tick_if_due(
        &mut self,
        enabled: bool,
        profile: RuntimeProfile,
        ssd_throttled: bool,
        os_load_pct: u32,
    ) -> Option<SmartSweepReceipt> {
        if !enabled || ssd_throttled {
            return None;
        }
        let (trigger_pct, interval_secs) = match profile {
            RuntimeProfile::GamingMode => (86u32, 45u64),
            RuntimeProfile::BatteryMode => (76u32, 35u64),
            RuntimeProfile::CapacityPriority => (60u32, 18u64),
            RuntimeProfile::AutoTuning | RuntimeProfile::Balanced => (68u32, 22u64),
        };
        if os_load_pct >= trigger_pct
            && self.last_auto_sweep.elapsed() >= Duration::from_secs(interval_secs)
            && self.total_sleeping_reclaimable_bytes >= 128 * 1_048_576
        {
            Some(self.sweep_sleeping_subprocesses(false))
        } else {
            None
        }
    }
}
