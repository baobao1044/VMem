// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! HyperRAM v2 Self-Optimizing Adaptive Cost-Model Engine (`hyperram_adaptive`).
//!
//! Combines:
//! 1. **Live Micro-Calibration ([`HardwareCostParams::calibrate`])**: Fast (`<= 15 ms`) empirical
//!    host hardware probe measuring DRAM & L3 streaming bandwidth, AVX2 bit-unpacking cost,
//!    AVX2 homomorphic byte-plane algebra cost (`vpsadbw`), dependent BDI 4 KB random-read latency,
//!    and 4 KB FlashStream cold-tier spill throughput.
//! 2. **Explicit 4-Term Analytical Cost Model ([`estimate_codec_cost`])**:
//!    $$T_{\text{total}}(c) = T_{\text{memory}}(c) + T_{\text{compute}}(c) + T_{\text{metadata}}(c) + T_{\text{migration}}(c_{\text{cur}} \to c)$$
//! 3. **2-Competitive Ski-Rental Hysteresis ([`AdaptiveBlockController`])**:
//!    Accumulates decaying net execution regret per candidate codec and only triggers format
//!    migration once $\text{regret}[c] \ge (1 + \gamma) \cdot T_{\text{migration}}(c_{\text{cur}} \to c)$
//!    (or immediately evicts to [`CodecKind::FlashStreamCold`] under emergency `ram_pressure_ratio > 0.90`),
//!    provably preventing adversarial oscillation thrashing while adapting smoothly to sustained regime shifts.

pub mod calibrate;
pub mod controller;
pub mod cost_model;

pub use calibrate::{HardwareCostParams, HardwareCostParamsV5};
pub use controller::{
    AdaptiveBlockController, EpochDecision, HeteroBlockController, HeteroBlockDecision,
    EMERGENCY_RAM_PRESSURE_THRESHOLD,
};
pub use cost_model::{
    candidate_codecs_for_profile, candidate_codecs_for_profile_v5, estimate_codec_cost,
    estimate_codec_cost_v5, estimate_hetero_cost, estimate_migration_cost_ns,
    estimate_physical_bytes, estimate_physical_bytes_v5, is_codec_lossless, rank_codecs,
    rank_codecs_v5, rank_hetero_pareto, CodecKind, CostEstimate, DataProfile, DataProfileV5,
    HeteroCostEstimate, HeteroDevice, HeteroObjective, WorkloadWindow,
};

#[cfg(test)]
mod tests;
