// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

pub mod bench;
pub mod engine;

pub use bench::{
    export_validation_tensors, run_all_benchmarks, run_tensor_shuffle_benchmark,
    TensorDatasetBenchRow, TensorShuffleBenchReport,
};
pub use engine::{
    hash_directory_sha256, pack_dir, sync_dir, unpack_container, PackReport, SyncReport,
    UnpackReport, DEFAULT_ENTROPY_THRESHOLD,
};
