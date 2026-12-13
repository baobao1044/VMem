// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

use std::env;
use std::path::{Path, PathBuf};
use std::process;

use flashstream_engine::{
    export_validation_tensors, pack_dir, run_all_benchmarks, run_tensor_shuffle_benchmark,
    sync_dir, unpack_container,
};

fn print_usage() {
    eprintln!("FlashStream Engine CLI v0.1.0");
    eprintln!("Usage:");
    eprintln!("  flashstream-engine pack <src_dir> <dest_container.fls>");
    eprintln!("  flashstream-engine unpack <src_container.fls> <out_dir>");
    eprintln!("  flashstream-engine sync <src_dir> <existing_container.fls> <updated_container.fls>");
    eprintln!("  flashstream-engine benchmark-all");
    eprintln!("  flashstream-engine benchmark-tensors");
    eprintln!("  flashstream-engine export-validation <out_dir>");
}

fn find_workspace_root() -> PathBuf {
    let cwd = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    if cwd.join("crates").is_dir() {
        return cwd;
    }
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .map(Path::to_path_buf)
        .unwrap_or(cwd)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        process::exit(1);
    }

    match args[1].as_str() {
        "pack" => {
            if args.len() != 4 {
                print_usage();
                process::exit(1);
            }
            let src = Path::new(&args[2]);
            let dest = Path::new(&args[3]);
            match pack_dir(src, dest) {
                Ok(rep) => {
                    println!(
                        "Packed {} files ({:.2} MB) -> {} ({:.2} MB) in {:.3}s | chunks: {} total, {} unique | dedup saved: {:.2} MB | SBs: {} | LearnedIdx: {} B (raw {} B)",
                        rep.files_packed,
                        rep.total_logical_bytes as f64 / 1_000_000.0,
                        dest.display(),
                        rep.container_bytes as f64 / 1_000_000.0,
                        rep.elapsed_sec,
                        rep.total_chunks,
                        rep.unique_chunks,
                        rep.dedup_saved_bytes as f64 / 1_000_000.0,
                        rep.store_stats.superblocks_written,
                        rep.store_stats.learned_index_bytes,
                        rep.store_stats.raw_index_bytes
                    );
                }
                Err(e) => {
                    eprintln!("Error: {e}");
                    process::exit(1);
                }
            }
        }
        "unpack" => {
            if args.len() != 4 {
                print_usage();
                process::exit(1);
            }
            let src = Path::new(&args[2]);
            let out = Path::new(&args[3]);
            match unpack_container(src, out) {
                Ok(rep) => {
                    println!(
                        "Unpacked {} files ({:.2} MB) to {} in {:.3}s | {} chunks SHA-256 verified",
                        rep.files_restored,
                        rep.total_bytes_restored as f64 / 1_000_000.0,
                        out.display(),
                        rep.elapsed_sec,
                        rep.chunks_verified
                    );
                }
                Err(e) => {
                    eprintln!("Error: {e}");
                    process::exit(1);
                }
            }
        }
        "sync" => {
            if args.len() != 5 {
                print_usage();
                process::exit(1);
            }
            let src = Path::new(&args[2]);
            let existing = Path::new(&args[3]);
            let updated = Path::new(&args[4]);
            match sync_dir(src, existing, updated) {
                Ok(rep) => {
                    println!(
                        "Synced {} files ({:.2} MB) -> {} ({:.2} MB) in {:.3}s | reused {}/{} chunks ({:.2} MB) | new/changed: {} ({} deltas) | wire bytes: {:.2} MB",
                        rep.files_synced,
                        rep.total_logical_bytes as f64 / 1_000_000.0,
                        updated.display(),
                        rep.updated_container_bytes as f64 / 1_000_000.0,
                        rep.elapsed_sec,
                        rep.reused_chunks,
                        rep.total_chunks,
                        rep.reused_bytes as f64 / 1_000_000.0,
                        rep.new_or_changed_chunks,
                        rep.delta_encoded_chunks,
                        rep.wire_bytes_transferred as f64 / 1_000_000.0
                    );
                }
                Err(e) => {
                    eprintln!("Error: {e}");
                    process::exit(1);
                }
            }
        }
        "benchmark-all" => {
            let root = find_workspace_root();
            if let Err(e) = run_all_benchmarks(&root) {
                eprintln!("Benchmark failed: {e}");
                process::exit(1);
            }
        }
        "benchmark-tensors" => {
            let root = find_workspace_root();
            if let Err(e) = run_tensor_shuffle_benchmark(&root) {
                eprintln!("Tensor shuffle benchmark failed: {e}");
                process::exit(1);
            }
        }
        "export-validation" => {
            let out_dir = args.get(2).map(|s| s.as_str()).unwrap_or("validation_out");
            if let Err(e) = export_validation_tensors(Path::new(out_dir)) {
                eprintln!("export-validation failed: {e}");
                process::exit(1);
            }
        }
        _ => {
            print_usage();
            process::exit(1);
        }
    }
}
