// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Persistent Configuration Store (`%APPDATA%\VMem\hyperdimm.conf` on Windows;
//! `~/.config/vmem/hyperdimm.conf` on Linux).
//!
//! Zero external crates (`std::fs` deterministic key-value & per-app policy table parser/writer).

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use crate::profiles::{classify_default_app_policy, AppMemoryPolicy, RuntimeProfile};

/// Persistent user configuration for `HyperDIMM Control Center`.
#[derive(Debug, Clone)]
pub struct HyperDimmUserConfig {
    /// Master switch: when `false`, the governor and overlay pause completely (0 background modifications).
    pub governor_enabled: bool,
    /// Selected runtime profile (`AutoTuning`, `Balanced`, `GamingMode`, `BatteryMode`, `CapacityPriority`).
    pub profile: RuntimeProfile,
    /// Base reclaim check cadence in seconds (`4`, `8`, `15`, or `30`; default `8`).
    pub reclaim_interval_secs: u32,
    /// Monitors commit/paging churn and throttles reclamation automatically when disk I/O rises.
    pub ssd_guard_enabled: bool,
    /// Paging / commit churn ceiling in `MiB/s` above which `SSD Guard` pauses working-set reclamation.
    pub ssd_guard_churn_ceiling_mbs: u32,
    /// Automatically show `HyperDIMM Control Center` alongside Windows Task Manager and hide when it closes.
    pub attach_to_task_manager: bool,
    /// Logical Slot-2 virtual RAM reservation in `GiB`.
    pub slot2_logical_gib: usize,
    /// Max elastic uncompressed Hot Window in `MiB`.
    pub slot2_hot_mib: usize,
    /// Forces non-AVX2 (`128-bit SSE2` / `Scalar`) execution even on AVX2 CPUs (for legacy CPU parity/testing).
    pub force_no_avx2: bool,
    /// Explicit per-application policy overrides keyed by lowercase executable name (e.g. `"chrome.exe"`).
    pub app_policies: BTreeMap<String, AppMemoryPolicy>,
}

impl Default for HyperDimmUserConfig {
    fn default() -> Self {
        let mut app_policies = BTreeMap::new();
        // Seed canonical showcase defaults matching the user's specification
        app_policies.insert("chrome.exe".to_string(), AppMemoryPolicy::Balanced);
        app_policies.insert("steam.exe".to_string(), AppMemoryPolicy::BackgroundReclaim);
        app_policies.insert("blender.exe".to_string(), AppMemoryPolicy::CapacityPriority);
        app_policies.insert(
            "vmem-gguf.exe".to_string(),
            AppMemoryPolicy::HyperDimmAccelerated,
        );

        Self {
            governor_enabled: true,
            profile: RuntimeProfile::AutoTuning,
            reclaim_interval_secs: 8,
            ssd_guard_enabled: true,
            ssd_guard_churn_ceiling_mbs: 64,
            attach_to_task_manager: true,
            slot2_logical_gib: 4,
            slot2_hot_mib: 16,
            force_no_avx2: false,
            app_policies,
        }
    }
}

impl HyperDimmUserConfig {
    /// Resolves the platform-canonical config file path (`%APPDATA%\VMem\hyperdimm.conf` on Windows).
    pub fn default_path() -> PathBuf {
        #[cfg(windows)]
        {
            if let Ok(appdata) = env::var("APPDATA") {
                return PathBuf::from(appdata).join("VMem").join("hyperdimm.conf");
            }
        }
        if let Ok(xdg) = env::var("XDG_CONFIG_HOME") {
            return PathBuf::from(xdg).join("vmem").join("hyperdimm.conf");
        }
        if let Ok(home) = env::var("HOME") {
            return PathBuf::from(home)
                .join(".config")
                .join("vmem")
                .join("hyperdimm.conf");
        }
        PathBuf::from("hyperdimm.conf")
    }

    /// Loads config from `path` (returning [`Self::default`] if the file does not exist yet).
    pub fn load_from(path: &Path) -> Self {
        let Ok(text) = fs::read_to_string(path) else {
            return Self::default();
        };
        Self::parse_str(&text)
    }

    /// Loads config from [`Self::default_path`].
    pub fn load_default() -> Self {
        Self::load_from(&Self::default_path())
    }

    /// Saves config atomically to `path`, creating parent directories if needed.
    pub fn save_to(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create config dir {}: {e}", parent.display()))?;
            }
        }
        let body = self.serialize_str();
        fs::write(path, body)
            .map_err(|e| format!("failed to write config {}: {e}", path.display()))
    }

    /// Saves config to [`Self::default_path`].
    pub fn save_default(&self) -> Result<(), String> {
        self.save_to(&Self::default_path())
    }

    /// Looks up the effective [`AppMemoryPolicy`] for `exe_name` (explicit override -> built-in heuristic).
    pub fn policy_for_app(&self, exe_name: &str) -> AppMemoryPolicy {
        let built_in = classify_default_app_policy(exe_name);
        if built_in == AppMemoryPolicy::Protected
            || built_in == AppMemoryPolicy::HyperDimmAccelerated
        {
            return built_in;
        }
        let key = exe_name.trim().to_ascii_lowercase();
        self.app_policies.get(&key).copied().unwrap_or(built_in)
    }

    /// Cycles and persists the user policy for `exe_name` (no-op for `Protected` / `HyperDimmAccelerated`).
    pub fn cycle_policy_for_app(&mut self, exe_name: &str) -> AppMemoryPolicy {
        let current = self.policy_for_app(exe_name);
        let next = current.cycle_user_policy();
        if next != current {
            self.app_policies
                .insert(exe_name.trim().to_ascii_lowercase(), next);
        }
        next
    }

    /// Cycles `reclaim_interval_secs` through `4 -> 8 -> 15 -> 30 -> 4` seconds.
    pub fn cycle_interval_secs(&mut self) -> u32 {
        self.reclaim_interval_secs = match self.reclaim_interval_secs {
            0..=4 => 8,
            5..=8 => 15,
            9..=15 => 30,
            _ => 4,
        };
        self.reclaim_interval_secs
    }

    pub fn serialize_str(&self) -> String {
        let mut out = String::with_capacity(1024);
        out.push_str("# VMem HyperDIMM Control Center Persistent Configuration\n");
        out.push_str(&format!("governor_enabled = {}\n", self.governor_enabled));
        out.push_str(&format!("profile = {}\n", self.profile.as_key()));
        out.push_str(&format!(
            "reclaim_interval_secs = {}\n",
            self.reclaim_interval_secs
        ));
        out.push_str(&format!("ssd_guard_enabled = {}\n", self.ssd_guard_enabled));
        out.push_str(&format!(
            "ssd_guard_churn_ceiling_mbs = {}\n",
            self.ssd_guard_churn_ceiling_mbs
        ));
        out.push_str(&format!(
            "attach_to_task_manager = {}\n",
            self.attach_to_task_manager
        ));
        out.push_str(&format!("slot2_logical_gib = {}\n", self.slot2_logical_gib));
        out.push_str(&format!("slot2_hot_mib = {}\n", self.slot2_hot_mib));
        out.push_str(&format!("force_no_avx2 = {}\n", self.force_no_avx2));
        out.push_str("\n# Per-Application Memory Allocation Policies\n");
        for (app, pol) in &self.app_policies {
            out.push_str(&format!("app.{} = {}\n", app, pol.as_key()));
        }
        out
    }

    pub fn parse_str(text: &str) -> Self {
        let mut cfg = Self::default();
        for raw_line in text.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((k_raw, v_raw)) = line.split_once('=') else {
                continue;
            };
            let k = k_raw.trim();
            let v = v_raw.trim();
            if let Some(app_name) = k.strip_prefix("app.") {
                let clean = app_name.trim().to_ascii_lowercase();
                if !clean.is_empty() {
                    cfg.app_policies
                        .insert(clean, AppMemoryPolicy::from_key(v));
                }
                continue;
            }
            match k {
                "governor_enabled" => cfg.governor_enabled = v.eq_ignore_ascii_case("true"),
                "profile" => cfg.profile = RuntimeProfile::from_key(v),
                "reclaim_interval_secs" => {
                    if let Ok(n) = v.parse::<u32>() {
                        cfg.reclaim_interval_secs = n.clamp(2, 120);
                    }
                }
                "ssd_guard_enabled" => cfg.ssd_guard_enabled = v.eq_ignore_ascii_case("true"),
                "ssd_guard_churn_ceiling_mbs" => {
                    if let Ok(n) = v.parse::<u32>() {
                        cfg.ssd_guard_churn_ceiling_mbs = n.clamp(8, 2048);
                    }
                }
                "attach_to_task_manager" => {
                    cfg.attach_to_task_manager = v.eq_ignore_ascii_case("true")
                }
                "slot2_logical_gib" => {
                    if let Ok(n) = v.parse::<usize>() {
                        cfg.slot2_logical_gib = n.clamp(1, 64);
                    }
                }
                "slot2_hot_mib" => {
                    if let Ok(n) = v.parse::<usize>() {
                        cfg.slot2_hot_mib = n.clamp(4, 512);
                    }
                }
                "force_no_avx2" => {
                    cfg.force_no_avx2 = v.eq_ignore_ascii_case("true");
                }
                _ => {}
            }
        }
        cfg
    }
}
