// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! System Workload Profiles (`AutoTuning`, `Balanced`, `GamingMode`, `BatteryMode`, `CapacityPriority`)
//! & Per-Application Memory Allocation Policies (`AppMemoryPolicy`).

use hyperram_win11::SystemPowerSnapshot;

/// Global runtime governor profile selected by the user or by [`RuntimeProfile::AutoTuning`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuntimeProfile {
    AutoTuning,
    Balanced,
    GamingMode,
    BatteryMode,
    CapacityPriority,
}

impl RuntimeProfile {
    pub const ALL: [Self; 5] = [
        Self::AutoTuning,
        Self::Balanced,
        Self::GamingMode,
        Self::BatteryMode,
        Self::CapacityPriority,
    ];

    pub fn as_key(self) -> &'static str {
        match self {
            Self::AutoTuning => "auto",
            Self::Balanced => "balanced",
            Self::GamingMode => "gaming",
            Self::BatteryMode => "battery",
            Self::CapacityPriority => "capacity",
        }
    }

    pub fn from_key(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" | "autotuning" => Self::AutoTuning,
            "gaming" | "gamingmode" => Self::GamingMode,
            "battery" | "batterymode" => Self::BatteryMode,
            "capacity" | "capacitypriority" => Self::CapacityPriority,
            _ => Self::Balanced,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::AutoTuning => "Auto-Tuning",
            Self::Balanced => "Balanced",
            Self::GamingMode => "Gaming Mode",
            Self::BatteryMode => "Battery Mode",
            Self::CapacityPriority => "Capacity Priority",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::AutoTuning => Self::Balanced,
            Self::Balanced => Self::GamingMode,
            Self::GamingMode => Self::BatteryMode,
            Self::BatteryMode => Self::CapacityPriority,
            Self::CapacityPriority => Self::AutoTuning,
        }
    }
}

/// Concrete governor tuning parameters resolved from [`RuntimeProfile`] + live hardware state.
#[derive(Debug, Clone, Copy)]
pub struct ResolvedProfileParams {
    pub effective_profile: RuntimeProfile,
    pub trigger_load_pct: u32,
    pub target_load_pct: u32,
    pub step_cap_mb: u64,
    pub max_procs_per_step: usize,
    pub interval_multiplier: u32,
    pub allow_tier3_compression: bool,
}

/// Resolves concrete governor parameters, applying live hardware auto-tuning when `profile == AutoTuning`.
pub fn resolve_profile(
    profile: RuntimeProfile,
    power: SystemPowerSnapshot,
    foreground_is_native_game: bool,
    os_load_pct: f64,
) -> ResolvedProfileParams {
    let effective = match profile {
        RuntimeProfile::AutoTuning => {
            if power.on_battery || power.battery_saver_active {
                RuntimeProfile::BatteryMode
            } else if foreground_is_native_game {
                RuntimeProfile::GamingMode
            } else if os_load_pct >= 85.0 {
                RuntimeProfile::CapacityPriority
            } else {
                RuntimeProfile::Balanced
            }
        }
        explicit => explicit,
    };

    match effective {
        RuntimeProfile::GamingMode => ResolvedProfileParams {
            effective_profile: RuntimeProfile::GamingMode,
            // Prioritizes ultra-low latency: only steps in at >=86% and trims at most 1 background app
            trigger_load_pct: 86,
            target_load_pct: 76,
            step_cap_mb: 192,
            max_procs_per_step: 1,
            interval_multiplier: 2,
            allow_tier3_compression: false,
        },
        RuntimeProfile::BatteryMode => ResolvedProfileParams {
            effective_profile: RuntimeProfile::BatteryMode,
            // Limits CPU cycles spent on compression & stretches reclaim cadence 2x
            trigger_load_pct: 78,
            target_load_pct: 68,
            step_cap_mb: 256,
            max_procs_per_step: 1,
            interval_multiplier: 2,
            allow_tier3_compression: false,
        },
        RuntimeProfile::CapacityPriority => ResolvedProfileParams {
            effective_profile: RuntimeProfile::CapacityPriority,
            // Keeps Dual-Channel headroom wide open for heavy creative/3D/data workloads
            trigger_load_pct: 68,
            target_load_pct: 58,
            step_cap_mb: 384,
            max_procs_per_step: 3,
            interval_multiplier: 1,
            allow_tier3_compression: true,
        },
        RuntimeProfile::Balanced | RuntimeProfile::AutoTuning => ResolvedProfileParams {
            effective_profile: RuntimeProfile::Balanced,
            trigger_load_pct: 74,
            target_load_pct: 65,
            step_cap_mb: 320,
            max_procs_per_step: 2,
            interval_multiplier: 1,
            allow_tier3_compression: true,
        },
    }
}

/// Per-application Memory Allocation Policy displayed and configured in the `Config` tab.
///
/// Note: `HyperDimmAccelerated` applies directly to runtimes linked with the `HyperDIMM` allocator/C-ABI;
/// standard Win32 applications are governed safely via Windows Working-Set policy within OS boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AppMemoryPolicy {
    /// Critical OS / system process — locked, never modified.
    Protected,
    /// Latency-sensitive foreground / game — excluded from working-set reclaim.
    NativePriority,
    /// User-excluded application — skipped by Auto-Guard.
    Excluded,
    /// Standard adaptive working-set management under memory pressure.
    Balanced,
    /// Aggressive background working-set reclamation candidate (launchers, idle helpers).
    BackgroundReclaim,
    /// Heavy creator/compute app — protected while background apps yield capacity to it.
    CapacityPriority,
    /// Native VMem / HyperDIMM allocator-integrated runtime (Slot-2 direct DMA & compressed SIMD).
    HyperDimmAccelerated,
}

impl AppMemoryPolicy {
    pub fn as_key(self) -> &'static str {
        match self {
            Self::Protected => "protected",
            Self::NativePriority => "native_priority",
            Self::Excluded => "excluded",
            Self::Balanced => "balanced",
            Self::BackgroundReclaim => "background_reclaim",
            Self::CapacityPriority => "capacity_priority",
            Self::HyperDimmAccelerated => "hyperdimm_accelerated",
        }
    }

    pub fn from_key(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "protected" => Self::Protected,
            "native_priority" | "native" => Self::NativePriority,
            "excluded" => Self::Excluded,
            "background_reclaim" | "background" => Self::BackgroundReclaim,
            "capacity_priority" | "capacity" => Self::CapacityPriority,
            "hyperdimm_accelerated" | "hyperdimm" => Self::HyperDimmAccelerated,
            _ => Self::Balanced,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Protected => "Protected",
            Self::NativePriority => "Native priority",
            Self::Excluded => "Excluded",
            Self::Balanced => "Balanced",
            Self::BackgroundReclaim => "Background reclaim",
            Self::CapacityPriority => "Capacity priority",
            Self::HyperDimmAccelerated => "HyperDIMM accelerated",
        }
    }

    /// Cycles user-editable policies when clicked in the `Config` tab (`Protected` & `HyperDimmAccelerated` stay locked).
    pub fn cycle_user_policy(self) -> Self {
        match self {
            Self::Protected => Self::Protected,
            Self::HyperDimmAccelerated => Self::HyperDimmAccelerated,
            Self::Balanced => Self::BackgroundReclaim,
            Self::BackgroundReclaim => Self::NativePriority,
            Self::NativePriority => Self::CapacityPriority,
            Self::CapacityPriority => Self::Excluded,
            Self::Excluded => Self::Balanced,
        }
    }
}

/// Classifies an executable basename into its default [`AppMemoryPolicy`] heuristic when not
/// explicitly overridden by the user in `hyperdimm.conf`.
pub fn classify_default_app_policy(exe_name: &str) -> AppMemoryPolicy {
    let lower = exe_name.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return AppMemoryPolicy::Protected;
    }

    // 1. Native VMem / HyperDIMM allocator-integrated binaries
    if lower.starts_with("vmem-")
        || lower.starts_with("hyperram-")
        || lower.starts_with("flashstream-")
        || lower.contains("vmem_dimm")
    {
        return AppMemoryPolicy::HyperDimmAccelerated;
    }

    // 2. Windows System & shell critical processes
    const PROTECTED_EXACT: &[&str] = &[
        "system",
        "registry",
        "memcompression",
        "memcompression.exe",
        "smss.exe",
        "csrss.exe",
        "wininit.exe",
        "services.exe",
        "lsass.exe",
        "winlogon.exe",
        "dwm.exe",
        "svchost.exe",
        "taskmgr.exe",
        "explorer.exe",
        "audiodg.exe",
        "spoolsv.exe",
    ];
    if PROTECTED_EXACT.iter().any(|&p| lower == p) {
        return AppMemoryPolicy::Protected;
    }

    // 3. Background launchers & idle helpers -> reclaim first!
    const BG_RECLAIM: &[&str] = &[
        "steam.exe",
        "steamwebhelper.exe",
        "epicgameslauncher.exe",
        "riotclientservices.exe",
        "battle.net.exe",
        "discord.exe",
        "teams.exe",
        "ms-teams.exe",
        "spotify.exe",
        "onedrive.exe",
        "searchhost.exe",
        "widgets.exe",
    ];
    if BG_RECLAIM.iter().any(|&p| lower == p) {
        return AppMemoryPolicy::BackgroundReclaim;
    }

    // 4. Heavy 3D / Video / Content Creation suites -> Capacity priority
    const CAPACITY_APPS: &[&str] = &[
        "blender.exe",
        "unrealengine.exe",
        "ue4editor.exe",
        "unrealeditor.exe",
        "unity.exe",
        "afterfx.exe",
        "premiere.exe",
        "resolve.exe",
        "maya.exe",
        "3dsmax.exe",
    ];
    if CAPACITY_APPS.iter().any(|&p| lower == p) {
        return AppMemoryPolicy::CapacityPriority;
    }

    // 5. Known game engines / competitive titles -> Native low-latency priority
    const NATIVE_GAMES: &[&str] = &[
        "valorant-win64-shipping.exe",
        "cs2.exe",
        "dota2.exe",
        "league of legends.exe",
        "eldenring.exe",
        "cyberpunk2077.exe",
        "genshinimpact.exe",
        "robloxplayerbeta.exe",
        "javaw.exe",
    ];
    if NATIVE_GAMES.iter().any(|&p| lower == p) {
        return AppMemoryPolicy::NativePriority;
    }

    // 6. Browsers, IDEs, general desktop apps (Chrome, Edge, VS Code, etc.) -> Balanced
    AppMemoryPolicy::Balanced
}
