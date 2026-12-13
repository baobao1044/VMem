# VMem v5.0.0 — Independent Competitive Validation

This directory provides a standalone, reproducible validation harness that compares **VMem (`HyperRAM`, `HyperVRAM`, `FlashStream`, `vmem-gguf`)** directly against **unmodified upstream SOTA software** installed from PyPI (`duckdb`, `pyarrow`, `faiss-cpu`, `zstandard`, `lz4`, `blosc2`, and `torch` CUDA when a GPU is present).

## How Parity & Fairness Are Enforced

1. **Exact Binary Datasets (`SHA-256` Verified):** VMem's `export-validation` commands write raw little-endian binary files (`alp_f64_4m.bin`, `fsst_urls_2m.tsv`, `cb_*.u32/u8/i8`, `faiss_vectors.f32`, `faiss_queries.f32`, `kv_cache_bf16.bin`, `master_fp32.bin`, `embeddings_telemetry.bin`) plus ground-truth JSONs.
2. **Strict Output Assertions:** Every upstream engine's query output is asserted against VMem's exported ground truth (`f64` relative error `< 1e-7`, exact `COUNT`/`SUM`/`GROUP BY` integer parity, `faiss.IndexFlatL2`/`IP` `Recall@10 >= 0.999`, and `SHA-256` byte-for-byte codec round-trip).
3. **Native Upstream Codecs Confirmed:** DuckDB is benchmarked both In-Memory and On-Disk (`.duckdb` after `CHECKPOINT`, logging `PRAGMA storage_info` to confirm native `ALP`, `FSST`, `DICTIONARY`, and `BITPACKING` engagement).

## One-Command Reproduction

```bash
cargo build --release -p hyperram-v3 -p flashstream-engine -p vmem-gguf
pip install duckdb pyarrow faiss-cpu zstandard lz4 blosc2 numpy
python3 validation/run_independent_validation.py --md-out validation_report.md --json-out validation_report.json
```

For headless CPU-only machines (such as GitHub Actions `ubuntu-latest`), pass `--skip-gpu`.
See [`RESULTS_REPORT.md`](RESULTS_REPORT.md) for the recorded Colab `Tesla T4` and GitHub Actions `ubuntu-latest` results.
