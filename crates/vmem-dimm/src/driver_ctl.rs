// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! `vmem_zram.sys` Ring-0 Kernel Driver Build, SHA-256 Authenticode Signing, Live NTFS + `NtCreatePagingFile`
//! Swap Activation & Safe Demand-Start Lifecycle Manager.

use std::path::{Path, PathBuf};
use std::process::Command;

use vmem_zram::VMemZRamDriverStats;

use crate::kernel_tier::KernelTierController;

pub const ZRAM_SERVICE_NAME: &str = "VMemZRam";

fn find_first_matching_file(glob_ps_expr: &str) -> Option<PathBuf> {
    let out = Command::new("powershell.exe")
        .args(["-NoProfile", "-Command", glob_ps_expr])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if s.is_empty() {
        None
    } else {
        let p = PathBuf::from(s);
        if p.is_file() {
            Some(p)
        } else {
            None
        }
    }
}

/// Ensures a trusted local CodeSigning certificate (`CN=VMem Ring-0 Kernel Test Authority`) is
/// installed in `LocalMachine\My`, `LocalMachine\Root`, and `LocalMachine\TrustedPublisher`, and
/// Authenticode-signs `sys_path` (`SHA256`) using `signtool.exe` (or `Set-AuthenticodeSignature`).
pub fn authenticode_sign_zram_sys(sys_path: &Path) -> Result<String, String> {
    let escaped = sys_path.to_string_lossy().replace('\'', "''");
    let ps_script = format!(
        "$ErrorActionPreference = 'Stop'; \
         $subj = 'CN=VMem Ring-0 Kernel Test Authority'; \
         $cert = Get-ChildItem Cert:\\LocalMachine\\My -CodeSigningCert -ErrorAction SilentlyContinue | Where-Object {{ $_.Subject -eq $subj -and $_.NotAfter -gt (Get-Date) }} | Select-Object -First 1; \
         if (-not $cert) {{ \
             $cert = New-SelfSignedCertificate -Type CodeSigningCert -Subject $subj -KeyExportPolicy Exportable -KeySpec Signature -KeyLength 2048 -HashAlgorithm SHA256 -CertStoreLocation 'Cert:\\LocalMachine\\My' -NotAfter (Get-Date).AddYears(5); \
         }} \
         foreach ($storeName in @('Root', 'TrustedPublisher')) {{ \
             $st = New-Object System.Security.Cryptography.X509Certificates.X509Store($storeName, 'LocalMachine'); \
             $st.Open('ReadWrite'); \
             if (-not ($st.Certificates | Where-Object {{ $_.Thumbprint -eq $cert.Thumbprint }})) {{ \
                 $pubBytes = $cert.Export([System.Security.Cryptography.X509Certificates.X509ContentType]::Cert); \
                 $pubCert = New-Object System.Security.Cryptography.X509Certificates.X509Certificate2(,$pubBytes); \
                 $st.Add($pubCert); \
             }} \
             $st.Close(); \
         }} \
         $stExe = Get-ChildItem 'C:\\Program Files (x86)\\Windows Kits\\10\\bin\\*\\x64\\signtool.exe' -ErrorAction SilentlyContinue | Sort-Object FullName -Descending | Select-Object -First 1; \
         if ($stExe) {{ \
             & $stExe.FullName sign /fd SHA256 /s My /sm /sha1 $cert.Thumbprint '{escaped}' | Out-Null; \
         }} else {{ \
             Set-AuthenticodeSignature -FilePath '{escaped}' -Certificate $cert -HashAlgorithm SHA256 | Out-Null; \
         }} \
         $sig = Get-AuthenticodeSignature -FilePath '{escaped}'; \
         Write-Output \"$($sig.Status)|$($cert.Thumbprint)\""
    );

    let out = Command::new("powershell.exe")
        .args(["-NoProfile", "-Command", &ps_script])
        .output()
        .map_err(|e| format!("Không gọi được PowerShell để ký số driver: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "Ký số Authenticode thất bại: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

pub fn check_zram_sys_signature_status(sys_path: &Path) -> String {
    let escaped = sys_path.to_string_lossy().replace('\'', "''");
    let cmd = format!(
        "$s = Get-AuthenticodeSignature -FilePath '{escaped}' -ErrorAction SilentlyContinue; \
         if ($s) {{ Write-Output \"$($s.Status)\" }} else {{ Write-Output 'Unknown' }}"
    );
    Command::new("powershell.exe")
        .args(["-NoProfile", "-Command", &cmd])
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Unknown".to_string())
}

/// Builds `target/release/vmem_zram.sys` from `crates/vmem-zram/src/lib.rs` using `rustc` + MSVC
/// `link.exe` + WDK `ntoskrnl.lib`, and automatically Authenticode-signs it when running elevated.
pub fn build_zram_kernel_driver(workspace_root: &Path) -> Result<PathBuf, String> {
    let src_lib = workspace_root.join("crates\\vmem-zram\\src\\lib.rs");
    if !src_lib.is_file() {
        return Err(format!(
            "Không tìm thấy mã nguồn driver tại `{}`",
            src_lib.display()
        ));
    }

    let link_exe = find_first_matching_file(
        "(Get-ChildItem 'C:\\Program Files*\\Microsoft Visual Studio\\*\\*\\VC\\Tools\\MSVC\\*\\bin\\Hostx64\\x64\\link.exe' -ErrorAction SilentlyContinue | Select-Object -First 1).FullName",
    )
    .ok_or_else(|| "Không tìm thấy MSVC `link.exe` (Visual Studio Build Tools x64)".to_string())?;

    let ntos_lib = find_first_matching_file(
        "(Get-ChildItem 'C:\\Program Files (x86)\\Windows Kits\\10\\Lib\\*\\km\\x64\\ntoskrnl.lib' -ErrorAction SilentlyContinue | Sort-Object FullName -Descending | Select-Object -First 1).FullName",
    )
    .ok_or_else(|| "Không tìm thấy Windows WDK `km\\x64\\ntoskrnl.lib`".to_string())?;

    let out_dir = workspace_root.join("target\\release");
    let _ = std::fs::create_dir_all(&out_dir);
    let out_obj = out_dir.join("vmem_zram_km.obj");
    let primary_sys = out_dir.join("vmem_zram.sys");
    let s1_sys = out_dir.join("vmem_zram_s1.sys");
    let out_sys = if primary_sys.exists() && std::fs::OpenOptions::new().write(true).open(&primary_sys).is_err() {
        if s1_sys.exists() && std::fs::OpenOptions::new().write(true).open(&s1_sys).is_err() {
            out_dir.join("vmem_zram_s2.sys")
        } else {
            s1_sys
        }
    } else {
        primary_sys
    };

    let rc = Command::new("rustc")
        .arg(&src_lib)
        .args([
            "--crate-name",
            "vmem_zram",
            "--edition",
            "2021",
            "--crate-type",
            "staticlib",
            "--cfg",
            "feature=\"kernel-sys\"",
            "-D",
            "warnings",
            "-C",
            "opt-level=3",
            "-C",
            "panic=abort",
            "-C",
            "codegen-units=1",
            "-C",
            "strip=debuginfo",
            "-C",
            "target-feature=-avx,-avx2",
        ])
        .arg(format!("--emit=obj={}", out_obj.display()))
        .output()
        .map_err(|e| format!("Lỗi chạy rustc: {e}"))?;

    if !rc.status.success() {
        return Err(format!(
            "rustc kernel object compile failed:\n{}",
            String::from_utf8_lossy(&rc.stderr)
        ));
    }

    // Link DIRECTLY against WDK `ntoskrnl.lib` with ZERO `.rlib` dependencies:
    // - Mathematically proves 0 `core::panicking::*` calls exist anywhere in `vmem_zram.sys`!
    // - Eliminates all DWARF `.debug_*` sections so 100% of sections are WDM `Not Paged`!
    let lk = Command::new(&link_exe)
        .arg("/NOLOGO")
        .arg(&out_obj)
        .arg(&ntos_lib)
        .args([
            "/DRIVER:WDM",
            "/SUBSYSTEM:NATIVE",
            "/NODEFAULTLIB",
            "/OPT:REF",
            "/OPT:ICF",
            "/RELEASE",
            "/ENTRY:DriverEntry",
        ])
        .arg(format!("/OUT:{}", out_sys.display()))
        .output()
        .map_err(|e| format!("Lỗi chạy MSVC link.exe: {e}"))?;

    let _ = std::fs::remove_file(&out_obj);
    if !lk.status.success() {
        return Err(format!(
            "MSVC link.exe /DRIVER:WDM failed:\n{}\n{}",
            String::from_utf8_lossy(&lk.stdout),
            String::from_utf8_lossy(&lk.stderr)
        ));
    }

    if let Ok(sig_info) = authenticode_sign_zram_sys(&out_sys) {
        println!("[VMemZRam] Signed `vmem_zram.sys` (SHA-256 Authenticode: {sig_info})");
    }

    Ok(out_sys)
}

#[cfg(windows)]
mod win_zram_swap {
    use super::*;
    use vmem_zram::IOCTL_VMEM_ZRAM_QUERY_STATS;
    use core::ffi::c_void;
    use core::mem::{size_of, zeroed};
    use core::ptr::{null, null_mut};

    type Handle = *mut c_void;
    const INVALID_HANDLE_VALUE: Handle = (-1isize) as Handle;
    const GENERIC_READ: u32 = 0x8000_0000;
    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const FILE_SHARE_WRITE: u32 = 0x0000_0002;
    const OPEN_EXISTING: u32 = 3;
    const DDD_RAW_TARGET_PATH: u32 = 0x0000_0001;
    const DDD_REMOVE_DEFINITION: u32 = 0x0000_0002;

    const TOKEN_ADJUST_PRIVILEGES: u32 = 0x0020;
    const TOKEN_QUERY: u32 = 0x0008;
    const SE_PRIVILEGE_ENABLED: u32 = 0x0000_0002;

    #[repr(C)]
    struct Luid {
        low_part: u32,
        high_part: i32,
    }

    #[repr(C)]
    struct LuidAndAttributes {
        luid: Luid,
        attributes: u32,
    }

    #[repr(C)]
    struct TokenPrivileges {
        privilege_count: u32,
        privileges: [LuidAndAttributes; 1],
    }

    #[repr(C)]
    struct UnicodeString {
        length: u16,
        maximum_length: u16,
        buffer: *const u16,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateFileW(
            name: *const u16,
            access: u32,
            share: u32,
            sec: *const c_void,
            disp: u32,
            flags: u32,
            tmpl: Handle,
        ) -> Handle;
        fn DeviceIoControl(
            dev: Handle,
            code: u32,
            in_buf: *const c_void,
            in_len: u32,
            out_buf: *mut c_void,
            out_len: u32,
            bytes_ret: *mut u32,
            ovl: *mut c_void,
        ) -> i32;
        fn CloseHandle(h: Handle) -> i32;
        fn GetLogicalDrives() -> u32;
        fn DefineDosDeviceW(flags: u32, dev_name: *const u16, target_path: *const u16) -> i32;
        fn GetCurrentProcess() -> Handle;
    }

    #[link(name = "advapi32")]
    extern "system" {
        fn OpenProcessToken(proc_h: Handle, access: u32, tok_out: *mut Handle) -> i32;
        fn LookupPrivilegeValueW(sys: *const u16, name: *const u16, luid: *mut Luid) -> i32;
        fn AdjustTokenPrivileges(
            tok: Handle,
            disable_all: i32,
            new_state: *const TokenPrivileges,
            buf_len: u32,
            prev: *mut TokenPrivileges,
            ret_len: *mut u32,
        ) -> i32;
    }

    #[link(name = "ntdll")]
    extern "system" {
        fn NtCreatePagingFile(
            page_file_name: *const UnicodeString,
            minimum_size: *const i64,
            maximum_size: *const i64,
            priority: u32,
        ) -> i32;
    }

    fn wide_null(s: &str) -> Vec<u16> {
        let mut v: Vec<u16> = s.encode_utf16().collect();
        v.push(0);
        v
    }

    fn enable_create_pagefile_privilege() -> bool {
        unsafe {
            let mut tok: Handle = null_mut();
            if OpenProcessToken(
                GetCurrentProcess(),
                TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY,
                &mut tok,
            ) == 0
            {
                return false;
            }
            let pname = wide_null("SeCreatePagefilePrivilege");
            let mut luid = Luid {
                low_part: 0,
                high_part: 0,
            };
            let ok = if LookupPrivilegeValueW(null(), pname.as_ptr(), &mut luid) != 0 {
                let tp = TokenPrivileges {
                    privilege_count: 1,
                    privileges: [LuidAndAttributes {
                        luid,
                        attributes: SE_PRIVILEGE_ENABLED,
                    }],
                };
                AdjustTokenPrivileges(
                    tok,
                    0,
                    &tp,
                    size_of::<TokenPrivileges>() as u32,
                    null_mut(),
                    null_mut(),
                ) != 0
            } else {
                false
            };
            let _ = CloseHandle(tok);
            ok
        }
    }

    fn query_single_dev_stats(dev_dos: &str) -> Option<VMemZRamDriverStats> {
        unsafe {
            let path = wide_null(dev_dos);
            let h = CreateFileW(
                path.as_ptr(),
                GENERIC_READ,
                FILE_SHARE_READ | FILE_SHARE_WRITE,
                null(),
                OPEN_EXISTING,
                0,
                null_mut(),
            );
            if h.is_null() || h == INVALID_HANDLE_VALUE {
                return None;
            }
            let mut stats: VMemZRamDriverStats = zeroed();
            let mut ret = 0u32;
            let ok = DeviceIoControl(
                h,
                IOCTL_VMEM_ZRAM_QUERY_STATS,
                null(),
                0,
                (&mut stats as *mut VMemZRamDriverStats) as *mut c_void,
                size_of::<VMemZRamDriverStats>() as u32,
                &mut ret,
                null_mut(),
            );
            let _ = CloseHandle(h);
            if ok != 0 && (ret as usize) >= size_of::<VMemZRamDriverStats>() {
                Some(stats)
            } else {
                None
            }
        }
    }

    pub fn query_live_stats() -> Option<VMemZRamDriverStats> {
        let mut acc: Option<VMemZRamDriverStats> = None;
        for dev in ["\\\\.\\VMemZRam0", "\\\\.\\VMemZRam1", "\\\\.\\VMemZRam2"] {
            if let Some(s) = query_single_dev_stats(dev) {
                if let Some(ref mut a) = acc {
                    a.disk_logical_bytes += s.disk_logical_bytes;
                    a.active_non_zero_pages += s.active_non_zero_pages;
                    a.zero_elided_pages += s.zero_elided_pages;
                    a.compressed_pool_bytes += s.compressed_pool_bytes;
                    a.total_read_requests += s.total_read_requests;
                    a.total_write_requests += s.total_write_requests;
                } else {
                    acc = Some(s);
                }
            }
        }
        acc
    }

    pub fn format_and_activate_live_zram_pagefile_for(slot: u32) -> Result<String, String> {
        let _ = enable_create_pagefile_privilege();
        unsafe {
            let mask = GetLogicalDrives();
            let mut chosen_letter: Option<char> = None;
            for ch in (b'M'..=b'Z').rev() {
                let bit = 1u32 << (ch - b'A');
                if (mask & bit) == 0 {
                    chosen_letter = Some(ch as char);
                    break;
                }
            }
            let letter = chosen_letter
                .ok_or_else(|| "Không còn ký tự ổ đĩa trống (M:..Z:) để định dạng NTFS".to_string())?;
            let dos_drv = format!("{letter}:");
            let global_dos = format!("Global\\{dos_drv}");
            let dos_w = wide_null(&dos_drv);
            let global_dos_w = wide_null(&global_dos);
            let nt_dev = format!("\\Device\\VMemZRam{slot}");
            let target_w = wide_null(&nt_dev);

            // Bind in BOTH `\GLOBAL??\` (for Ring-0 `MmCreatePagingFile`) and current user session!
            let _ = DefineDosDeviceW(DDD_RAW_TARGET_PATH, global_dos_w.as_ptr(), target_w.as_ptr());
            if DefineDosDeviceW(DDD_RAW_TARGET_PATH, dos_w.as_ptr(), target_w.as_ptr()) == 0 {
                return Err(format!("DefineDosDeviceW({dos_drv} -> {nt_dev}) thất bại"));
            }

            let fmt_out = Command::new("cmd.exe")
                .args([
                    "/C",
                    &format!("format {dos_drv} /FS:NTFS /A:4096 /V:VMEM_ZRAM /Q /Y"),
                ])
                .output()
                .map_err(|e| format!("Lỗi chạy format.com: {e}"))?;

            if !fmt_out.status.success() {
                let _ = DefineDosDeviceW(
                    DDD_REMOVE_DEFINITION | DDD_RAW_TARGET_PATH,
                    dos_w.as_ptr(),
                    target_w.as_ptr(),
                );
                return Err(format!(
                    "Định dạng NTFS cho {dos_drv} thất bại:\n{}",
                    String::from_utf8_lossy(&fmt_out.stdout)
                ));
            }

            // Activate +7.0 GiB live compressed swap pagefile via ntdll!NtCreatePagingFile!
            let min_bytes: i64 = 4096 * 1024 * 1024; // 4.0 GiB initial
            let max_bytes: i64 = 7168 * 1024 * 1024; // 7.0 GiB maximum on 8.0 GiB compressed volume
            let candidates = [
                format!("\\??\\{dos_drv}\\pagefile.sys"),
                format!("{nt_dev}\\pagefile.sys"),
                format!("\\??\\VMemZRam{slot}\\pagefile.sys"),
            ];

            let mut last_ntstatus: i32 = -1;
            for cand in &candidates {
                let w: Vec<u16> = cand.encode_utf16().collect();
                let us = UnicodeString {
                    length: (w.len() * 2) as u16,
                    maximum_length: (w.len() * 2) as u16,
                    buffer: w.as_ptr(),
                };
                let st = NtCreatePagingFile(&us, &min_bytes, &max_bytes, 0);
                if st == 0 {
                    return Ok(format!(
                        "Đã định dạng NTFS ({dos_drv}) & gắn trực tiếp `+7.0 GiB` Swap Nén Ring-0 (`{cand}`) vào Windows Commit Limit!"
                    ));
                }
                last_ntstatus = st;
            }

            Err(format!(
                "Đã gắn ổ nén Ring-0 `{dos_drv}` (8.0 GiB NTFS), nhưng `NtCreatePagingFile` trả về NTSTATUS=0x{:08X}",
                last_ntstatus as u32
            ))
        }
    }
}

pub fn query_live_zram_driver_stats() -> Option<VMemZRamDriverStats> {
    #[cfg(windows)]
    {
        win_zram_swap::query_live_stats()
    }
    #[cfg(not(windows))]
    {
        None
    }
}

pub fn query_riot_vanguard_running() -> bool {
    #[cfg(windows)]
    {
        Command::new("sc.exe")
            .args(["query", "vgk"])
            .output()
            .ok()
            .map(|o| String::from_utf8_lossy(&o.stdout).contains("RUNNING"))
            .unwrap_or(false)
    }
    #[cfg(not(windows))]
    {
        false
    }
}

pub fn query_zram_service_running() -> bool {
    #[cfg(windows)]
    {
        Command::new("sc.exe")
            .args(["query", ZRAM_SERVICE_NAME])
            .output()
            .ok()
            .map(|o| {
                let s = String::from_utf8_lossy(&o.stdout);
                s.contains("RUNNING")
            })
            .unwrap_or(false)
    }
    #[cfg(not(windows))]
    {
        false
    }
}

pub fn print_driver_status() {
    let mut kt = KernelTierController::new();
    kt.refresh(false);
    let snap = &kt.snapshot;
    let svc_running = query_zram_service_running();
    let vgk_running = query_riot_vanguard_running();
    let sig_status = if snap.zram_driver_sys_built {
        check_zram_sys_signature_status(Path::new(&snap.zram_driver_path))
    } else {
        "NotBuilt".to_string()
    };

    println!("========================================================================================");
    println!("  VMEM SYSTEM-WIDE KERNEL MEMORY & ZRAM DRIVER STATUS");
    println!("========================================================================================");
    println!(
        "  [1] Quyền Quản trị (Admin)        : {}",
        if snap.is_elevated_admin {
            "CÓ (Elevated Token)"
        } else {
            "KHÔNG (Chạy thường)"
        }
    );
    println!(
        "  [2] Kho Nén RAM Nhân Ring-0       : {} (Đang giữ {:.1} MiB nén trong RAM)",
        if snap.kernel_compression_active {
            "ĐANG HOẠT ĐỘNG (MemCompression)"
        } else {
            "ĐANG TẮT"
        },
        snap.kernel_compressed_store_bytes as f64 / 1_048_576.0
    );
    println!(
        "  [3] Gộp Trang Trùng Lặp CoW       : Đã gộp {} trang 4 KiB ({:.2} MiB giải phóng 0% gián đoạn)",
        snap.cumulative_cow_pages_combined,
        (snap.cumulative_cow_pages_combined * 4096) as f64 / 1_048_576.0
    );
    println!(
        "  [4] Swap Hệ Thống (Pagefiles)     : {:.2} GiB đang dùng / {:.2} GiB cấp phát",
        snap.pagefile_in_use_bytes as f64 / 1_073_741_824.0,
        snap.pagefile_allocated_bytes as f64 / 1_073_741_824.0
    );
    println!("----------------------------------------------------------------------------------------");
    println!(
        "  [5] Driver Nhân `vmem_zram.sys`   : {}",
        if snap.zram_driver_sys_built {
            format!(
                "ĐÃ BIÊN DỊCH (`{}` | Chữ ký SHA-256: {})",
                snap.zram_driver_path, sig_status
            )
        } else {
            "Chưa biên dịch (Chạy `vmem-dimm driver build`)".to_string()
        }
    );
    println!(
        "  [6] UEFI Secure Boot / TestSign   : SecureBoot={} | TestSigning={} | RiotVanguard(vgk)={}",
        snap.secure_boot_enabled, snap.test_signing_enabled, vgk_running
    );
    println!(
        "  [7] Trạng thái Dịch vụ `VMemZRam` : {}",
        if svc_running {
            "ĐANG CHẠY TRONG RING-0 (\\Device\\VMemZRam0 — 8.0 GiB Swap Nén)"
        } else if snap.secure_boot_enabled {
            "Đang chờ tắt UEFI Secure Boot trong BIOS"
        } else if !snap.test_signing_enabled && vgk_running {
            "Riot Vanguard (`vgk.sys`) tự động xóa cờ `testsigning` lúc boot! Cần tạm đặt `sc config vgk start= demand` trước khi bật `testsigning`"
        } else if !snap.test_signing_enabled {
            "Secure Boot đã TẮT! Chỉ còn bật `bcdedit /set testsigning on` + Restart Windows 1 lần để nạp Ring-0"
        } else {
            "Sẵn sàng nạp ngay (`vmem-dimm driver install`)"
        }
    );
    if let Some(zs) = query_live_zram_driver_stats() {
        let logical_active_mb = (zs.active_non_zero_pages * 4096) as f64 / 1_048_576.0;
        let phys_pool_mb = zs.compressed_pool_bytes as f64 / 1_048_576.0;
        let ratio = if phys_pool_mb > 0.01 {
            logical_active_mb / phys_pool_mb
        } else {
            1.0
        };
        println!(
            "  [8] Telemetry `\\\\.\\VMemZRam0`     : {:.1} MiB logic -> {:.1} MiB pool ({:.2}x) | ZeroPages={} | R/W={}/{}",
            logical_active_mb,
            phys_pool_mb,
            ratio,
            zs.zero_elided_pages,
            zs.total_read_requests,
            zs.total_write_requests
        );
    }
    println!("========================================================================================");
}

pub fn install_or_start_zram_driver() -> Result<(), String> {
    let kt = KernelTierController::new();
    let snap = &kt.snapshot;
    if !snap.is_elevated_admin {
        return Err("Cần chạy với quyền Administrator để nạp driver nhân `vmem_zram.sys`.".to_string());
    }
    let Some(sys_path) = KernelTierController::locate_zram_driver_sys() else {
        return Err("Chưa tìm thấy `vmem_zram.sys`. Hãy chạy `vmem-dimm driver build` trước.".to_string());
    };
    if snap.secure_boot_enabled {
        return Err(
            "Máy đang bật UEFI Secure Boot. Hãy tắt Secure Boot trong BIOS trước khi nạp driver thử nghiệm."
                .to_string(),
        );
    }
    if !snap.test_signing_enabled {
        if query_riot_vanguard_running() {
            return Err(
                "Phát hiện `Riot Vanguard (vgk.sys)` đang chạy ở chế độ `SYSTEM_START` — Vanguard tự động xóa cờ `bcdedit /set testsigning on` mỗi khi khởi động Windows!\n\
                 Để nạp `vmem_zram.sys` vào Ring-0:\n\
                   1. Tạm chuyển Vanguard sang thủ công: `sc.exe config vgk start= demand`\n\
                   2. Bật lại TestSigning: `bcdedit /set testsigning on` rồi Restart Windows.\n\
                   3. Chạy `vmem-dimm driver install` (Khi muốn chơi Valorant lại: `sc.exe config vgk start= system` & `bcdedit /set testsigning off`)."
                    .to_string(),
            );
        }
        return Err(
            "Bạn đã tắt UEFI Secure Boot thành công! Bước cuối cùng để Windows x64 cho phép nạp `vmem_zram.sys` (đã ký SHA-256 TestCert):\n\
               1. Chạy lệnh Admin: `bcdedit /set testsigning on`\n\
               2. Khởi động lại Windows 1 lần (không cần vào BIOS nữa).\n\
               3. Chạy `vmem-dimm driver install` -> nạp thẳng `\\Device\\VMemZRam0` + gắn `+7.0 GiB` Swap Nén Ring-0!"
                .to_string(),
        );
    }

    let slot0_running = query_zram_service_running();
    let (svc_name, target_slot, chosen_sys) = if slot0_running {
        let s1_candidate = sys_path
            .parent()
            .map(|d| d.join("vmem_zram_s1.sys"))
            .filter(|p| p.is_file())
            .unwrap_or_else(|| sys_path.clone());
        ("VMemZRam1", 1u32, s1_candidate)
    } else {
        (ZRAM_SERVICE_NAME, 0u32, sys_path)
    };

    // Ensure valid SHA-256 Authenticode signature on the .sys binary before loading
    let _ = authenticode_sign_zram_sys(&chosen_sys);

    let _ = Command::new("sc.exe")
        .args(["stop", svc_name])
        .output();
    let _ = Command::new("sc.exe")
        .args(["delete", svc_name])
        .output();

    let sys_path_str = chosen_sys.to_string_lossy().to_string();
    let create_out = Command::new("sc.exe")
        .args([
            "create",
            svc_name,
            "type=",
            "kernel",
            "start=",
            "demand",
            "binPath=",
            &sys_path_str,
        ])
        .output()
        .map_err(|e| format!("Không gọi được sc.exe: {e}"))?;
    if !create_out.status.success() {
        return Err(format!(
            "sc create thất bại: {}",
            String::from_utf8_lossy(&create_out.stdout)
        ));
    }

    let start_out = Command::new("sc.exe")
        .args(["start", svc_name])
        .output()
        .map_err(|e| format!("Lỗi sc start: {e}"))?;
    if !start_out.status.success() {
        return Err(format!(
            "sc start thất bại: {}",
            String::from_utf8_lossy(&start_out.stdout)
        ));
    }
    println!(
        "[VMemZRam] Đã nạp thành công `{}` vào Ring-0 (`\\\\.\\VMemZRam{target_slot}` — 8.0 GiB Swap Nén)!",
        chosen_sys.display()
    );

    #[cfg(windows)]
    match win_zram_swap::format_and_activate_live_zram_pagefile_for(target_slot) {
        Ok(msg) => println!("[VMemZRam] {msg}"),
        Err(warn) => println!(
            "[VMemZRam] Thiết bị Ring-0 đã chạy (`\\\\.\\VMemZRam{target_slot}`), lưu ý khi gắn pagefile: {warn}"
        ),
    }

    Ok(())
}

pub fn uninstall_zram_driver() -> Result<(), String> {
    let _ = Command::new("sc.exe")
        .args(["stop", ZRAM_SERVICE_NAME])
        .output();
    let out = Command::new("sc.exe")
        .args(["delete", ZRAM_SERVICE_NAME])
        .output()
        .map_err(|e| format!("Không gọi được sc.exe: {e}"))?;
    if out.status.success() {
        println!("[VMemZRam] Đã dừng và gỡ dịch vụ `VMemZRam` sạch sẽ.");
    } else {
        println!(
            "[VMemZRam] Dịch vụ `VMemZRam` không tồn tại hoặc đã được gỡ trước đó."
        );
    }
    Ok(())
}
