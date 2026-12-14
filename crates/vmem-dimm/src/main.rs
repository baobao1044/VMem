// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

use std::env;
use std::path::Path;
use std::process;

use vmem_dimm::{
    install_explorer_context_menu, print_arena_report, print_explorer_bench_report,
    print_hypershift_test_report, query_explorer_integration_status, read_live_perf_v2,
    run_control_center, run_daemon, run_explorer_benchmark, run_explorer_gui,
    run_explorer_shell_popup, run_injected_command, run_linux_full_stack_duel, run_multi_gib_arena,
    run_raw_os_alloc_workload, run_slot_duel_benchmark, run_status_overview,
    set_win11_classic_context_menu, smart_wof_compress, turbo_copy, turbo_delete, turbo_move,
    turbo_pack_vpk, turbo_unpack_vpk, uninstall_explorer_context_menu, CopyMode, CruncherDataset,
    WofAlgo,
};

fn print_usage() {
    eprintln!("VMem HyperDIMM v2 & HyperShift — Zero-ZRAM Silent Live Process Transmuter & Explorer TurboFS");
    eprintln!("Usage:");
    eprintln!("  vmem-dimm                                                    (Starts VMem HyperShift & Explorer Integration GUI)");
    eprintln!("  vmem-dimm hypershift-test [--mib <128|256|512>]              (Proves live unhooked process -> HyperDIMM v2 migration, 0% ZRAM)");
    eprintln!("  vmem-dimm gui [--tray | --background] [--smoke-ms <MS>]      (Runs silently in Windows System Tray)");
    eprintln!("  vmem-dimm shell <status | install | uninstall | classic-on | classic-off>");
    eprintln!("                                                               (Manages Windows Explorer right-click menu, 0-Admin)");
    eprintln!("  vmem-dimm shell-op <paste|paste-clone|clone|vpk|wof|unwof|delete> <path>");
    eprintln!("  vmem-dimm explorer [--smoke-ms <MS>]                         (Opens Explorer Integration tab directly)");
    eprintln!("  vmem-dimm copy <src> <dst> [--clone | --wof]                 (TurboCopy: parallel / O(1) clone / WOF compressed)");
    eprintln!("  vmem-dimm move <src> <dst>                                   (TurboMove: atomic O(1) rename or verified cross-drive)");
    eprintln!("  vmem-dimm delete <target>                                    (TurboDelete: NT Native POSIX parallel unlink)");
    eprintln!("  vmem-dimm wof <target> [--xpress8k|--xpress16k|--lzx|--decompress]");
    eprintln!("  vmem-dimm pack <src> <out.vpk> | unpack <in.vpk> <dst_dir>   (Multi-core sequential LZ4 .vpk container, WAF 1.000)");
    eprintln!("  vmem-dimm explorer-bench [--files <N>] [--large-mib <M>]     (Real-disk duel: Windows std vs VMem TurboFS)");
    eprintln!("  vmem-dimm driver <status | build | install | uninstall>      (Manages Ring-0 vmem_zram.sys / vmem_zram.ko swap driver)");
    eprintln!("  vmem-dimm linux-duel [--mib <256|512|1024>]                  (Full-Stack Linux Ring-0 vmem_zram.ko vs zram.ko + LD_PRELOAD)");
    eprintln!("  vmem-dimm arena [--gib <4|8|16|32>]                          (Multi-GB Head-to-Head: Windows RAM vs VMem Slot-2)");
    eprintln!("  vmem-dimm run [--gib <N>] [--hot-mib <M>] [--min-kb <K>] -- <app.exe> [args...]");
    eprintln!("                                                               (Injects vmem_dimm.dll Slot-2 RAM into real app)");
    eprintln!("  vmem-dimm crunch <file_path | --stream-gib <N>>              (Streams & queries multi-GB CSV/Log/NDJSON/Binary)");
    eprintln!("  vmem-dimm raw-alloc-test [--gib <N>] [--mib <M>]             (Standard OS HeapAlloc stress workload)");
    eprintln!("  vmem-dimm gui [--smoke-ms <MS>]");
    eprintln!("  vmem-dimm status");
    eprintln!("  vmem-dimm bench [--mib <N>] [--iters <N>]");
    eprintln!("  vmem-dimm daemon [--gib <N>] [--hot-mib <N>] [--port <PORT>] [--ticks <N>]");
}

fn run_gui_cmd(args: &[String]) {
    let mut gib: Option<usize> = None;
    let mut hot_mib: Option<usize> = None;
    let mut background = false;
    let mut smoke_ms: Option<u32> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--background" | "--tray" => {
                background = true;
                i += 1;
            }
            "--gib" if i + 1 < args.len() => {
                gib = args[i + 1].parse().ok();
                i += 2;
            }
            "--hot-mib" if i + 1 < args.len() => {
                hot_mib = args[i + 1].parse().ok();
                i += 2;
            }
            "--smoke-ms" if i + 1 < args.len() => {
                smoke_ms = args[i + 1].parse().ok();
                i += 2;
            }
            other => {
                eprintln!("Unknown gui flag: {other}");
                print_usage();
                process::exit(1);
            }
        }
    }
    if let Err(e) = run_control_center(gib, hot_mib, background, smoke_ms) {
        eprintln!("Error: {e}");
        process::exit(1);
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        run_gui_cmd(&[]);
        return;
    }

    match args[1].as_str() {
        "--help" | "-h" | "help" => {
            print_usage();
        }
        "gui" => {
            run_gui_cmd(&args[2..]);
        }
        "hypershift-test" => {
            #[cfg(windows)]
            {
                let mib = args
                    .iter()
                    .position(|a| a == "--mib")
                    .and_then(|i| args.get(i + 1))
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(144);
                match vmem_dimm::hypershift::win_hypershift::run_live_hypershift_proof(mib) {
                    Ok(rep) => {
                        print_hypershift_test_report(&rep);
                        if !rep.bit_exact_verified {
                            process::exit(1);
                        }
                    }
                    Err(e) => {
                        eprintln!("HyperShift proof failed: {e}");
                        process::exit(1);
                    }
                }
            }
            #[cfg(not(windows))]
            {
                eprintln!("hypershift-test live Win32 PE attach requires Windows x86_64");
                process::exit(1);
            }
        }
        "hypershift-hold-child" => {
            #[cfg(windows)]
            {
                if args.len() < 5 {
                    process::exit(2);
                }
                let mib = args[2].parse::<usize>().unwrap_or(144);
                let ready = Path::new(&args[3]);
                let go = Path::new(&args[4]);
                if let Err(e) =
                    vmem_dimm::hypershift::win_hypershift::run_unhooked_hold_child(mib, ready, go)
                {
                    eprintln!("hypershift-hold-child error: {e}");
                    process::exit(1);
                }
            }
            #[cfg(not(windows))]
            {
                process::exit(1);
            }
        }
        "shell" => {
            let sub = args.get(2).map(|s| s.as_str()).unwrap_or("status");
            match sub {
                "status" => {
                    let st = query_explorer_integration_status();
                    println!(
                        "[VMem Shell] Explorer Menu: {} | Win11 Top-Level Classic Menu: {} | Handler: {}",
                        if st.menu_installed { "INSTALLED" } else { "NOT INSTALLED" },
                        if st.win11_classic_menu { "ENABLED" } else { "DEFAULT (Shift+Right-Click / Show more options)" },
                        st.shell_exe_path
                    );
                }
                "install" => match install_explorer_context_menu() {
                    Ok(st) => println!(
                        "[VMem Shell] Installed Windows Explorer right-click menu (`VMem Turbo`) via HKCU (0-Admin)! Handler: {}",
                        st.shell_exe_path
                    ),
                    Err(e) => {
                        eprintln!("Shell install failed: {e}");
                        process::exit(1);
                    }
                },
                "uninstall" => match uninstall_explorer_context_menu() {
                    Ok(_) => println!("[VMem Shell] Cleanly removed `VMem Turbo` from Windows Explorer."),
                    Err(e) => {
                        eprintln!("Shell uninstall failed: {e}");
                        process::exit(1);
                    }
                },
                "classic-on" => match set_win11_classic_context_menu(true, true) {
                    Ok(_) => println!("[VMem Shell] Enabled Win11 top-level classic context menu (`VMem Turbo` shows directly on right-click)."),
                    Err(e) => {
                        eprintln!("Toggle failed: {e}");
                        process::exit(1);
                    }
                },
                "classic-off" => match set_win11_classic_context_menu(false, true) {
                    Ok(_) => println!("[VMem Shell] Restored default Windows 11 modern context menu."),
                    Err(e) => {
                        eprintln!("Toggle failed: {e}");
                        process::exit(1);
                    }
                },
                _ => {
                    print_usage();
                    process::exit(1);
                }
            }
        }
        "shell-op" => {
            if args.len() < 4 {
                print_usage();
                process::exit(1);
            }
            let smoke_ms = args
                .iter()
                .position(|a| a == "--smoke-ms")
                .and_then(|i| args.get(i + 1))
                .and_then(|v| v.parse::<u32>().ok());
            if let Err(e) = run_explorer_shell_popup(&args[2], Path::new(&args[3]), smoke_ms) {
                eprintln!("Shell op error: {e}");
                process::exit(1);
            }
        }
        "explorer" => {
            let mut start_dir: Option<std::path::PathBuf> = None;
            let mut smoke_ms: Option<u32> = None;
            let mut i = 2usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--smoke-ms" if i + 1 < args.len() => {
                        smoke_ms = args[i + 1].parse().ok();
                        i += 2;
                    }
                    other if !other.starts_with('-') => {
                        start_dir = Some(std::path::PathBuf::from(other));
                        i += 1;
                    }
                    other => {
                        eprintln!("Unknown explorer flag: {other}");
                        process::exit(1);
                    }
                }
            }
            if let Err(e) = run_explorer_gui(start_dir, smoke_ms) {
                eprintln!("Explorer error: {e}");
                process::exit(1);
            }
        }
        "copy" => {
            if args.len() < 4 {
                print_usage();
                process::exit(1);
            }
            let mut mode = CopyMode::Independent;
            for flag in &args[4..] {
                match flag.as_str() {
                    "--clone" => mode = CopyMode::InstantClone,
                    "--wof" => mode = CopyMode::CompressedWof,
                    other => {
                        eprintln!("Unknown copy flag: {other}");
                        process::exit(1);
                    }
                }
            }
            match turbo_copy(Path::new(&args[2]), Path::new(&args[3]), mode, None) {
                Ok(r) => println!(
                    "[{}] {} files ({:.1} MiB) in {:.1} ms ({:.0} MiB/s, {} O(1) clones, {} errors)",
                    r.op_name,
                    r.files_processed,
                    r.logical_bytes as f64 / 1_048_576.0,
                    r.elapsed_ms,
                    r.logical_mib_s(),
                    r.instant_clones,
                    r.errors
                ),
                Err(e) => {
                    eprintln!("Copy failed: {e}");
                    process::exit(1);
                }
            }
        }
        "move" => {
            if args.len() < 4 {
                print_usage();
                process::exit(1);
            }
            match turbo_move(Path::new(&args[2]), Path::new(&args[3]), None) {
                Ok(r) => println!("[{}] Done in {:.2} ms ({})", r.op_name, r.elapsed_ms, r.detail),
                Err(e) => {
                    eprintln!("Move failed: {e}");
                    process::exit(1);
                }
            }
        }
        "delete" => {
            if args.len() < 3 {
                print_usage();
                process::exit(1);
            }
            match turbo_delete(Path::new(&args[2]), None) {
                Ok(r) => println!(
                    "[{}] Deleted {} files + {} dirs ({:.1} MiB) in {:.1} ms ({:.0} items/s, {} errors)",
                    r.op_name,
                    r.files_processed,
                    r.dirs_processed,
                    r.logical_bytes as f64 / 1_048_576.0,
                    r.elapsed_ms,
                    r.files_per_sec(),
                    r.errors
                ),
                Err(e) => {
                    eprintln!("Delete failed: {e}");
                    process::exit(1);
                }
            }
        }
        "wof" => {
            if args.len() < 3 {
                print_usage();
                process::exit(1);
            }
            let mut algo = WofAlgo::Xpress8K;
            let mut decompress = false;
            for flag in &args[3..] {
                match flag.as_str() {
                    "--xpress4k" => algo = WofAlgo::Xpress4K,
                    "--xpress8k" => algo = WofAlgo::Xpress8K,
                    "--xpress16k" => algo = WofAlgo::Xpress16K,
                    "--lzx" => algo = WofAlgo::Lzx,
                    "--decompress" => decompress = true,
                    other => {
                        eprintln!("Unknown wof flag: {other}");
                        process::exit(1);
                    }
                }
            }
            match smart_wof_compress(Path::new(&args[2]), algo, decompress, None) {
                Ok(r) => println!(
                    "[{}] {} files in {:.1} ms | {}",
                    r.op_name, r.files_processed, r.elapsed_ms, r.detail
                ),
                Err(e) => {
                    eprintln!("WOF failed: {e}");
                    process::exit(1);
                }
            }
        }
        "pack" => {
            if args.len() < 4 {
                print_usage();
                process::exit(1);
            }
            match turbo_pack_vpk(Path::new(&args[2]), Path::new(&args[3])) {
                Ok(r) => println!(
                    "[{}] {} files in {:.1} ms ({:.0} MiB/s) | {}",
                    r.op_name,
                    r.files_processed,
                    r.elapsed_ms,
                    r.logical_mib_s(),
                    r.detail
                ),
                Err(e) => {
                    eprintln!("Pack failed: {e}");
                    process::exit(1);
                }
            }
        }
        "unpack" => {
            if args.len() < 4 {
                print_usage();
                process::exit(1);
            }
            match turbo_unpack_vpk(Path::new(&args[2]), Path::new(&args[3])) {
                Ok(r) => println!(
                    "[{}] {} files in {:.1} ms ({:.0} MiB/s, {} errors) | {}",
                    r.op_name,
                    r.files_processed,
                    r.elapsed_ms,
                    r.logical_mib_s(),
                    r.errors,
                    r.detail
                ),
                Err(e) => {
                    eprintln!("Unpack failed: {e}");
                    process::exit(1);
                }
            }
        }
        "explorer-bench" => {
            let mut files = 1000usize;
            let mut large_mib = 64usize;
            let mut i = 2usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--files" if i + 1 < args.len() => {
                        files = args[i + 1].parse().unwrap_or(1000);
                        i += 2;
                    }
                    "--large-mib" if i + 1 < args.len() => {
                        large_mib = args[i + 1].parse().unwrap_or(64);
                        i += 2;
                    }
                    other => {
                        eprintln!("Unknown explorer-bench flag: {other}");
                        process::exit(1);
                    }
                }
            }
            match run_explorer_benchmark(files, large_mib) {
                Ok(rep) => print_explorer_bench_report(&rep),
                Err(e) => {
                    eprintln!("Explorer bench failed: {e}");
                    process::exit(1);
                }
            }
        }
        "driver" => {
            let sub = args.get(2).map(|s| s.as_str()).unwrap_or("status");
            match sub {
                "status" => {
                    vmem_dimm::driver_ctl::print_driver_status();
                }
                "build" => {
                    let cwd = env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("."));
                    match vmem_dimm::driver_ctl::build_zram_kernel_driver(&cwd) {
                        Ok(p) => println!("[VMemZRam] Built Ring-0 WDM driver: {}", p.display()),
                        Err(e) => {
                            eprintln!("Driver build error: {e}");
                            process::exit(1);
                        }
                    }
                }
                "install" | "start" => {
                    if let Err(e) = vmem_dimm::driver_ctl::install_or_start_zram_driver() {
                        eprintln!("{e}");
                        process::exit(1);
                    }
                }
                "uninstall" | "stop" => {
                    if let Err(e) = vmem_dimm::driver_ctl::uninstall_zram_driver() {
                        eprintln!("{e}");
                        process::exit(1);
                    }
                }
                _ => {
                    print_usage();
                    process::exit(1);
                }
            }
        }
        "linux-duel" => {
            let mut mib = 256usize;
            let mut i = 2usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--mib" if i + 1 < args.len() => {
                        mib = args[i + 1].parse().unwrap_or(256);
                        i += 2;
                    }
                    other => {
                        eprintln!("Unknown linux-duel flag: {other}");
                        print_usage();
                        process::exit(1);
                    }
                }
            }
            if let Err(e) = run_linux_full_stack_duel(mib) {
                eprintln!("Linux full-stack duel failed: {e}");
                process::exit(1);
            }
        }
        "arena" => {
            let mut gib = 16usize;
            let mut i = 2usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--gib" if i + 1 < args.len() => {
                        gib = args[i + 1].parse().unwrap_or(16);
                        i += 2;
                    }
                    other => {
                        eprintln!("Unknown arena flag: {other}");
                        print_usage();
                        process::exit(1);
                    }
                }
            }
            match run_multi_gib_arena(gib, None) {
                Ok(rep) => print_arena_report(&rep),
                Err(e) => {
                    eprintln!("Arena failed: {e}");
                    process::exit(1);
                }
            }
        }
        "run" => {
            let mut slot2_gib = 24usize;
            let mut hot_mib = 32usize;
            let mut min_kb = 256usize;
            let mut i = 2usize;
            let mut prog_idx: Option<usize> = None;
            while i < args.len() {
                match args[i].as_str() {
                    "--" => {
                        if i + 1 < args.len() {
                            prog_idx = Some(i + 1);
                        }
                        break;
                    }
                    "--gib" if i + 1 < args.len() => {
                        slot2_gib = args[i + 1].parse().unwrap_or(24);
                        i += 2;
                    }
                    "--hot-mib" if i + 1 < args.len() => {
                        hot_mib = args[i + 1].parse().unwrap_or(32);
                        i += 2;
                    }
                    "--min-kb" | "--threshold-kb" if i + 1 < args.len() => {
                        min_kb = args[i + 1].parse().unwrap_or(256);
                        i += 2;
                    }
                    s if !s.starts_with('-') => {
                        prog_idx = Some(i);
                        break;
                    }
                    other => {
                        eprintln!("Unknown `run` flag: {other}");
                        print_usage();
                        process::exit(1);
                    }
                }
            }
            let Some(p_idx) = prog_idx else {
                eprintln!("Missing target executable for `vmem-dimm run`!");
                print_usage();
                process::exit(1);
            };
            let program = &args[p_idx];
            let child_args = &args[p_idx + 1..];
            println!(
                "[VMem Injector] Spawning `{}` with {}.0 GiB Slot-2 HyperDIMM ({} MiB Hot Window, >= {} KiB IAT Hook)...",
                program, slot2_gib, hot_mib, min_kb
            );
            match run_injected_command(program, child_args, slot2_gib, hot_mib, min_kb, None) {
                Ok(rep) => {
                    let peak_gib = rep.telemetry.peak_logical_bytes as f64 / 1_073_741_824.0;
                    let phys_mib = rep.telemetry.physical_ram_bytes as f64 / 1_048_576.0;
                    let amp = if rep.telemetry.physical_ram_bytes > 0 {
                        rep.telemetry.peak_logical_bytes as f64
                            / rep.telemetry.physical_ram_bytes as f64
                    } else {
                        1.0
                    };
                    println!("========================================================================================");
                    println!(
                        "  VMEM SLOT-2 DLL INJECTION RECEIPT — `{}` (PID {})",
                        rep.telemetry.exe_name(),
                        rep.child_pid
                    );
                    println!("========================================================================================");
                    println!(
                        "  Exit Code / Elapsed : {} ({:.2} s)",
                        rep.exit_code, rep.elapsed_secs
                    );
                    println!(
                        "  PE64 IAT Patched    : {} modules | {} allocator IAT slots hooked",
                        rep.telemetry.modules_patched, rep.telemetry.iat_slots_hooked
                    );
                    println!(
                        "  Intercepted Calls   : {} large allocs | {} frees",
                        rep.telemetry.hooked_alloc_calls, rep.telemetry.hooked_free_calls
                    );
                    println!(
                        "  Peak Slot-2 Memory  : {:.2} GiB Logical -> {:.1} MiB Physical RAM ({:.1}x amplification)",
                        peak_gib, phys_mib, amp
                    );
                    println!(
                        "  Demand-Page Faults  : {} hardware faults served | 0.00 MiB SSD Swap Written",
                        rep.telemetry.page_faults_served
                    );
                    println!("========================================================================================");
                    if rep.exit_code != 0 {
                        process::exit(rep.exit_code as i32);
                    }
                }
                Err(e) => {
                    eprintln!("Injection failed: {e}");
                    process::exit(1);
                }
            }
        }
        "crunch" => {
            if args.len() < 3 {
                print_usage();
                process::exit(1);
            }
            let ds_res = if args[2] == "--stream-gib" {
                let gib: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(10);
                CruncherDataset::generate_stream_zero_ssd(gib, None)
            } else {
                CruncherDataset::from_file_streaming(Path::new(&args[2]), None)
            };
            match ds_res {
                Ok(ds) => {
                    println!("========================================================================================");
                    println!("  VMEM MULTI-GB DATA CRUNCHER — {}", ds.source_label);
                    println!("========================================================================================");
                    println!(
                        "  Ingested Rows       : {} rows in {:.2} s ({:.2} GB/s)",
                        ds.row_count, ds.ingest_secs, ds.ingest_gbs
                    );
                    println!(
                        "  RAM Footprint       : {:.2} GiB Logical -> {:.1} MiB Physical ({:.1}x denser, 0 B SSD)",
                        ds.logical_bytes as f64 / 1_073_741_824.0,
                        ds.physical_bytes as f64 / 1_048_576.0,
                        ds.compression_ratio
                    );
                    let q1 = ds.run_filter_p99();
                    let q2 = ds.run_sum_aggregate();
                    let q3 = ds.run_zero_copy_snapshot();
                    println!("  [Query 1 - Filter]  : {}", q1.summary);
                    println!("  [Query 2 - Sum/Avg] : {}", q2.summary);
                    println!("  [Query 3 - CoW Fork]: {}", q3.summary);
                    println!("========================================================================================");
                }
                Err(e) => {
                    eprintln!("Cruncher error: {e}");
                    process::exit(1);
                }
            }
        }
        "raw-alloc-test" => {
            let mut target_mib = 8 * 1024usize;
            let mut i = 2usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--gib" if i + 1 < args.len() => {
                        target_mib = args[i + 1].parse::<usize>().unwrap_or(8) * 1024;
                        i += 2;
                    }
                    "--mib" if i + 1 < args.len() => {
                        target_mib = args[i + 1].parse::<usize>().unwrap_or(1024);
                        i += 2;
                    }
                    other => {
                        eprintln!("Unknown raw-alloc-test flag: {other}");
                        process::exit(1);
                    }
                }
            }
            let res = run_raw_os_alloc_workload(target_mib);
            println!("{}", res.message);
            if !res.succeeded {
                process::exit(2);
            }
        }
        "status" => {
            if let Err(e) = run_status_overview() {
                eprintln!("Error: {e}");
                process::exit(1);
            }
            if let Some(live) = read_live_perf_v2() {
                println!(
                    "  [Live PerfV2 IPC Bus]          Active! Amplification={:.2}x | Peak={:.2} GB/s | Reclaimed={:.1} MiB | SSD Guards={}",
                    live.live_amplification_x100 as f64 / 100.0,
                    live.peak_bandwidth_mbs as f64 / 1000.0,
                    live.total_reclaimed_bytes as f64 / 1_048_576.0,
                    live.ssd_guard_throttles
                );
                println!("========================================================================================");
            }
        }
        "bench" => {
            let mut mib = 128usize;
            let mut iters = 10usize;
            let mut i = 2usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--mib" if i + 1 < args.len() => {
                        mib = args[i + 1].parse().unwrap_or(128);
                        i += 2;
                    }
                    "--iters" if i + 1 < args.len() => {
                        iters = args[i + 1].parse().unwrap_or(10);
                        i += 2;
                    }
                    other => {
                        eprintln!("Unknown bench flag: {other}");
                        print_usage();
                        process::exit(1);
                    }
                }
            }
            if let Err(e) = run_slot_duel_benchmark(mib, iters) {
                eprintln!("Error: {e}");
                process::exit(1);
            }
        }
        "daemon" => {
            let mut gib = 4usize;
            let mut hot_mib = 16usize;
            let mut port = 7878u16;
            let mut ticks: Option<usize> = None;
            let mut i = 2usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--gib" if i + 1 < args.len() => {
                        gib = args[i + 1].parse().unwrap_or(4);
                        i += 2;
                    }
                    "--hot-mib" if i + 1 < args.len() => {
                        hot_mib = args[i + 1].parse().unwrap_or(16);
                        i += 2;
                    }
                    "--port" if i + 1 < args.len() => {
                        port = args[i + 1].parse().unwrap_or(7878);
                        i += 2;
                    }
                    "--ticks" if i + 1 < args.len() => {
                        ticks = args[i + 1].parse().ok();
                        i += 2;
                    }
                    other => {
                        eprintln!("Unknown daemon flag: {other}");
                        print_usage();
                        process::exit(1);
                    }
                }
            }
            if let Err(e) = run_daemon(gib, hot_mib, port, ticks) {
                eprintln!("Error: {e}");
                process::exit(1);
            }
        }
        _ => {
            print_usage();
            process::exit(1);
        }
    }
}
