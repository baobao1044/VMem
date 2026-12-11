// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Bandwidth-Limited USB Pipe Simulator modeling CPU/wire pipeline overlap and per-IO latency.

/// Resulting transfer metrics from [`UsbTransferSim::simulate`].
#[derive(Debug, Clone)]
pub struct TransferMetrics {
    pub wire_bytes: u64,
    pub wall_time_sec: f64,
    pub effective_throughput_mb_s: f64,
}

/// Simulates a bandwidth-limited USB pipe with per-IO protocol/metadata latency
/// and overlapped CPU reduction pipeline execution.
#[derive(Debug, Clone)]
pub struct UsbTransferSim {
    pub bandwidth_mb_s: f64,
    pub per_io_latency_us: f64,
}

impl UsbTransferSim {
    /// Simulates transferring `logical_bytes` compressed/deduped down to `wire_bytes`
    /// across `discrete_io_ops` USB commands, overlapped with `cpu_pipeline_sec`.
    ///
    /// `wall_time_sec = max(cpu_pipeline_sec, wire_time) + discrete_io_ops * per_io_latency_us * 1e-6`
    pub fn simulate(
        &self,
        logical_bytes: u64,
        wire_bytes: u64,
        discrete_io_ops: u64,
        cpu_pipeline_sec: f64,
    ) -> TransferMetrics {
        let wire_time = if self.bandwidth_mb_s > 0.0 {
            (wire_bytes as f64) / (self.bandwidth_mb_s * 1_000_000.0)
        } else {
            0.0
        };
        let io_metadata_penalty = (discrete_io_ops as f64) * (self.per_io_latency_us * 1e-6);
        let wall_time_sec = cpu_pipeline_sec.max(wire_time) + io_metadata_penalty;
        let effective_throughput_mb_s = if wall_time_sec > 0.0 {
            (logical_bytes as f64 / 1_000_000.0) / wall_time_sec
        } else {
            0.0
        };

        TransferMetrics {
            wire_bytes,
            wall_time_sec,
            effective_throughput_mb_s,
        }
    }
}
