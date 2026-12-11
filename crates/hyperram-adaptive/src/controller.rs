// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! 2-Competitive Online Ski-Rental Adaptive Format Controller with Hysteresis & Decay.
//!
//! For each candidate codec $c$, [`AdaptiveBlockController`] tracks accumulated net execution
//! regret relative to the currently active codec $c_{\text{cur}}$:
//!
//! $$\text{regret}_{t}[c] = \max\!\Big(0,\; \big(\text{regret}_{t-1}[c] + (T_{\text{exec}}(c_{\text{cur}}) - T_{\text{exec}}(c))\big) \cdot \text{decay}\Big)$$
//!
//! Format migration $c_{\text{cur}} \to c^{\star}$ triggers **if and only if**:
//!
//! $$\text{regret}_{t}[c^{\star}] \ge (1 + \gamma) \cdot T_{\text{migration}}(c_{\text{cur}} \to c^{\star})$$
//!
//! (unless emergency RAM pressure `ram_pressure_ratio > 0.90` forces immediate eviction to
//! [`CodecKind::FlashStreamCold`]).
//!
//! - When `decay = 1.0` and `hysteresis_gamma = 0.0`, the threshold `1.0 * T_migration` recovers the
//!   classic deterministic **2-competitive Ski-Rental** algorithm (total cost $\le 2 \cdot \text{OPT}$).
//! - With `hysteresis_gamma > 0.0` (e.g. `0.25`) and `decay in (0.80, 0.98)` (e.g. `0.90`), transient
//!   and adversarial alternating workloads (`1 scan / 1 write / 1 scan / 1 write`) decay below the
//!   migration barrier with **0 ping-pong migrations**, while genuine sustained regime shifts cross
//!   the barrier smoothly once cumulative execution savings amortize conversion cost.

use crate::calibrate::HardwareCostParams;
use crate::cost_model::{
    candidate_codecs_for_profile, estimate_codec_cost, estimate_migration_cost_ns,
    estimate_physical_bytes, CodecKind, DataProfile, WorkloadWindow,
};

/// Emergency RAM pressure threshold above which blocks immediately spill to [`CodecKind::FlashStreamCold`].
pub const EMERGENCY_RAM_PRESSURE_THRESHOLD: f32 = 0.90;

/// Per-epoch telemetry emitted by [`AdaptiveBlockController::observe_epoch`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EpochDecision {
    pub epoch: usize,
    pub previous_codec: CodecKind,
    pub active_codec: CodecKind,
    pub migrated: bool,
    pub emergency_eviction: bool,
    /// Steady-state execution cost incurred during this epoch (`T_exec(previous_codec)`).
    pub t_exec_ns: f64,
    /// Migration cost paid at the end of this epoch (`0.0` if `!migrated`).
    pub t_migration_paid_ns: f64,
    /// Total cost incurred in this epoch (`t_exec_ns + t_migration_paid_ns`).
    pub epoch_total_ns: f64,
    /// Highest accumulated regret observed before migration reset.
    pub peak_candidate_regret_ns: f64,
    /// Required Ski-Rental migration threshold `(1 + gamma) * T_migration` for the top candidate.
    pub required_threshold_ns: f64,
}

/// Online 2-competitive Ski-Rental hysteresis controller governing a single data block / segment.
#[derive(Debug, Clone)]
pub struct AdaptiveBlockController {
    hw: HardwareCostParams,
    profile: DataProfile,
    current_codec: CodecKind,
    hysteresis_gamma: f64,
    decay: f64,
    candidates: Vec<CodecKind>,
    accumulated_regret_ns: Vec<f64>,
    epochs_observed: usize,
    migrations_count: usize,
    emergency_evictions: usize,
    cumulative_runtime_ns: f64,
    cumulative_migration_ns: f64,
}

impl AdaptiveBlockController {
    /// Creates an [`AdaptiveBlockController`] with explicit `hysteresis_gamma` (`>= 0.0`)
    /// and exponential regret `decay` (`(0.0, 1.0]`).
    pub fn new(
        hw: HardwareCostParams,
        profile: DataProfile,
        initial_codec: CodecKind,
        hysteresis_gamma: f64,
        decay: f64,
    ) -> Self {
        assert!(
            hysteresis_gamma >= 0.0,
            "hysteresis_gamma must be non-negative"
        );
        assert!(
            decay > 0.0 && decay <= 1.0,
            "decay must lie in (0.0, 1.0]"
        );
        let mut candidates = candidate_codecs_for_profile(&profile);
        if !candidates.contains(&initial_codec) {
            candidates.push(initial_codec);
        }
        let accumulated_regret_ns = vec![0.0; candidates.len()];
        Self {
            hw,
            profile,
            current_codec: initial_codec,
            hysteresis_gamma,
            decay,
            candidates,
            accumulated_regret_ns,
            epochs_observed: 0,
            migrations_count: 0,
            emergency_evictions: 0,
            cumulative_runtime_ns: 0.0,
            cumulative_migration_ns: 0.0,
        }
    }

    /// Creates a controller with tuned Ski-Rental hysteresis defaults (`hysteresis_gamma = 0.35`, `decay = 0.85`).
    pub fn with_defaults(
        hw: HardwareCostParams,
        profile: DataProfile,
        initial_codec: CodecKind,
    ) -> Self {
        Self::new(hw, profile, initial_codec, 0.35, 0.85)
    }

    /// Currently active [`CodecKind`] of the managed block.
    #[inline]
    pub fn current_codec(&self) -> CodecKind {
        self.current_codec
    }

    /// Current physical RAM bytes occupied by the block under `current_codec()`.
    #[inline]
    pub fn current_physical_bytes(&self) -> usize {
        estimate_physical_bytes(self.current_codec, &self.profile)
    }

    /// Total number of epochs processed so far.
    #[inline]
    pub fn epochs_observed(&self) -> usize {
        self.epochs_observed
    }

    /// Total number of codec migrations triggered so far (including emergency evictions).
    #[inline]
    pub fn migrations_count(&self) -> usize {
        self.migrations_count
    }

    /// Total emergency RAM-pressure evictions (`ram_pressure_ratio > 0.90`) triggered so far.
    #[inline]
    pub fn emergency_evictions(&self) -> usize {
        self.emergency_evictions
    }

    /// Cumulative total runtime (`sum(t_exec + t_migration_paid)`) in nanoseconds across all observed epochs.
    #[inline]
    pub fn cumulative_runtime_ns(&self) -> f64 {
        self.cumulative_runtime_ns
    }

    /// Cumulative nanoseconds spent on codec migrations across all observed epochs.
    #[inline]
    pub fn cumulative_migration_ns(&self) -> f64 {
        self.cumulative_migration_ns
    }

    /// Returns the current accumulated regret (in nanoseconds) for `codec`, if tracked.
    pub fn regret_for(&self, codec: CodecKind) -> f64 {
        self.candidates
            .iter()
            .position(|&c| c == codec)
            .map(|idx| self.accumulated_regret_ns[idx])
            .unwrap_or(0.0)
    }

    /// Snapshot of `(CodecKind, accumulated_regret_ns)` for all tracked candidate formats.
    pub fn candidate_regrets(&self) -> Vec<(CodecKind, f64)> {
        self.candidates
            .iter()
            .copied()
            .zip(self.accumulated_regret_ns.iter().copied())
            .collect()
    }

    /// Processes one workload observation epoch, updates candidate regrets, and triggers
    /// migration if and only if the Ski-Rental hysteresis condition (or emergency RAM eviction) holds.
    pub fn observe_epoch(&mut self, workload: &WorkloadWindow) -> EpochDecision {
        let epoch = self.epochs_observed;
        self.epochs_observed += 1;

        let prev_codec = self.current_codec;
        let cur_est = estimate_codec_cost(
            &self.hw,
            &self.profile,
            workload,
            prev_codec,
            prev_codec,
        );
        let cur_exec_ns = cur_est.t_exec_ns();

        // 1. Emergency OOM / RAM-pressure valve: force immediate cold eviction when > 0.90
        if workload.ram_pressure_ratio > EMERGENCY_RAM_PRESSURE_THRESHOLD
            && prev_codec != CodecKind::FlashStreamCold
        {
            let mig_ns = estimate_migration_cost_ns(
                &self.hw,
                &self.profile,
                prev_codec,
                CodecKind::FlashStreamCold,
            );
            self.current_codec = CodecKind::FlashStreamCold;
            self.migrations_count += 1;
            self.emergency_evictions += 1;
            self.accumulated_regret_ns.fill(0.0);

            let total_ns = cur_exec_ns + mig_ns;
            self.cumulative_migration_ns += mig_ns;
            self.cumulative_runtime_ns += total_ns;

            return EpochDecision {
                epoch,
                previous_codec: prev_codec,
                active_codec: self.current_codec,
                migrated: true,
                emergency_eviction: true,
                t_exec_ns: cur_exec_ns,
                t_migration_paid_ns: mig_ns,
                epoch_total_ns: total_ns,
                peak_candidate_regret_ns: 0.0,
                required_threshold_ns: 0.0,
            };
        }

        // 2. Update accumulated net regret for each candidate codec relative to `prev_codec`
        let mut best_qualifying: Option<(CodecKind, f64, f64, f64, f64)> = None; // (codec, surplus, regret, mig_ns, threshold)
        let mut top_regret_seen = 0.0f64;
        let mut top_regret_threshold = 0.0f64;

        for (idx, &cand) in self.candidates.iter().enumerate() {
            if cand == prev_codec {
                self.accumulated_regret_ns[idx] = 0.0;
                continue;
            }
            // Do not voluntarily migrate into cold storage via normal regret when RAM pressure <= 0.90
            if cand == CodecKind::FlashStreamCold
                && workload.ram_pressure_ratio <= EMERGENCY_RAM_PRESSURE_THRESHOLD
            {
                self.accumulated_regret_ns[idx] = 0.0;
                continue;
            }

            let cand_est =
                estimate_codec_cost(&self.hw, &self.profile, workload, prev_codec, cand);
            let delta = cur_exec_ns - cand_est.t_exec_ns();
            let updated_regret = ((self.accumulated_regret_ns[idx] + delta) * self.decay).max(0.0);
            self.accumulated_regret_ns[idx] = updated_regret;

            let mig_ns = cand_est.t_migration_ns;
            let threshold_ns = (1.0 + self.hysteresis_gamma) * mig_ns;

            if updated_regret > top_regret_seen {
                top_regret_seen = updated_regret;
                top_regret_threshold = threshold_ns;
            }

            if mig_ns > 0.0 && updated_regret >= threshold_ns {
                let surplus = updated_regret - threshold_ns;
                match best_qualifying {
                    None => {
                        best_qualifying = Some((cand, surplus, updated_regret, mig_ns, threshold_ns));
                    }
                    Some((_, best_surplus, _, _, _)) if surplus > best_surplus => {
                        best_qualifying = Some((cand, surplus, updated_regret, mig_ns, threshold_ns));
                    }
                    _ => {}
                }
            }
        }

        // 3. Trigger migration ONLY if a candidate cleared the Ski-Rental hysteresis barrier
        if let Some((winner, _surplus, win_regret, mig_ns, threshold_ns)) = best_qualifying {
            self.current_codec = winner;
            self.migrations_count += 1;
            self.accumulated_regret_ns.fill(0.0);

            let total_ns = cur_exec_ns + mig_ns;
            self.cumulative_migration_ns += mig_ns;
            self.cumulative_runtime_ns += total_ns;

            EpochDecision {
                epoch,
                previous_codec: prev_codec,
                active_codec: winner,
                migrated: true,
                emergency_eviction: false,
                t_exec_ns: cur_exec_ns,
                t_migration_paid_ns: mig_ns,
                epoch_total_ns: total_ns,
                peak_candidate_regret_ns: win_regret,
                required_threshold_ns: threshold_ns,
            }
        } else {
            self.cumulative_runtime_ns += cur_exec_ns;
            EpochDecision {
                epoch,
                previous_codec: prev_codec,
                active_codec: prev_codec,
                migrated: false,
                emergency_eviction: false,
                t_exec_ns: cur_exec_ns,
                t_migration_paid_ns: 0.0,
                epoch_total_ns: cur_exec_ns,
                peak_candidate_regret_ns: top_regret_seen,
                required_threshold_ns: top_regret_threshold,
            }
        }
    }
}
