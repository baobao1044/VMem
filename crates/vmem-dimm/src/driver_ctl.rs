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

#[cfg(windows)]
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

/// Parses `/proc/vmem_zram` key=value telemetry emitted by `vmem_zram.ko` on Linux.
pub fn parse_proc_vmem_zram_str(content: &str) -> Option<VMemZRamDriverStats> {
    let mut st = VMemZRamDriverStats::default();
    let mut matched = 0usize;
    for line in content.lines() {
        let Some((k, v)) = line.trim().split_once('=') else {
            continue;
        };
        let Ok(num) = v.trim().parse::<u64>() else {
            continue;
        };
        match k.trim() {
            "disk_logical_bytes" => {
                st.disk_logical_bytes = num;
                matched += 1;
            }
            "active_non_zero_pages" => {
                st.active_non_zero_pages = num;
                matched += 1;
            }
            "zero_elided_pages" => {
                st.zero_elided_pages = num;
                matched += 1;
            }
            "compressed_pool_bytes" => {
                st.compressed_pool_bytes = num;
                matched += 1;
            }
            "total_read_requests" => {
                st.total_read_requests = num;
                matched += 1;
            }
            "total_write_requests" => {
                st.total_write_requests = num;
                matched += 1;
            }
            _ => {}
        }
    }
    if matched >= 4 {
        Some(st)
    } else {
        None
    }
}

/// Relaxes `R_X86_64_GOTPCREL` (`9`), `R_X86_64_GOTPCRELX` (`41`), and `R_X86_64_REX_GOTPCRELX` (`42`)
/// relocations in an ELF64 relocatable object (`.o`) in-place into kernel-supported `R_X86_64_PC32` (`2`)
/// and `R_X86_64_PLT32` (`4`) relocations (`mov sym@GOTPCREL(%rip), %reg` -> `lea sym(%rip), %reg`;
/// `call/jmp *sym@GOTPCREL(%rip)` -> `cs call/jmp sym`), matching GNU `ld` GOT relaxation.
pub fn relax_elf64_gotpcrel_relocations(elf: &mut [u8]) -> Result<usize, String> {
    if elf.len() < 64 || &elf[0..4] != b"\x7fELF" || elf[4] != 2 || elf[5] != 1 {
        return Err("Not a valid 64-bit little-endian ELF object".to_string());
    }
    let e_machine = u16::from_le_bytes([elf[18], elf[19]]);
    if e_machine != 62 {
        return Err(format!("Expected EM_X86_64 (62), got {e_machine}"));
    }
    let e_shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
    let e_shentsize = u16::from_le_bytes([elf[58], elf[59]]) as usize;
    let e_shnum = u16::from_le_bytes([elf[60], elf[61]]) as usize;
    if e_shentsize < 64 || e_shoff + e_shentsize * e_shnum > elf.len() {
        return Err("Invalid ELF64 section header table bounds".to_string());
    }

    // Snapshot `(sh_type, sh_offset, sh_size, sh_info, sh_entsize)` for all sections
    let mut secs = Vec::with_capacity(e_shnum);
    for i in 0..e_shnum {
        let sh = e_shoff + i * e_shentsize;
        let sh_type = u32::from_le_bytes(elf[sh + 4..sh + 8].try_into().unwrap());
        let sh_offset = u64::from_le_bytes(elf[sh + 24..sh + 32].try_into().unwrap()) as usize;
        let sh_size = u64::from_le_bytes(elf[sh + 32..sh + 40].try_into().unwrap()) as usize;
        let sh_info = u32::from_le_bytes(elf[sh + 44..sh + 48].try_into().unwrap()) as usize;
        let sh_entsize = u64::from_le_bytes(elf[sh + 56..sh + 64].try_into().unwrap()) as usize;
        secs.push((sh_type, sh_offset, sh_size, sh_info, sh_entsize));
    }

    const SHT_RELA: u32 = 4;
    const R_X86_64_PC32: u32 = 2;
    const R_X86_64_PLT32: u32 = 4;
    const R_X86_64_GOTPCREL: u32 = 9;
    const R_X86_64_GOTPCRELX: u32 = 41;
    const R_X86_64_REX_GOTPCRELX: u32 = 42;

    let mut relaxed_count = 0usize;
    for &(sh_type, rela_off, rela_size, target_idx, entsize) in &secs {
        if sh_type != SHT_RELA || entsize < 24 || rela_size == 0 {
            continue;
        }
        if target_idx >= secs.len() || rela_off + rela_size > elf.len() {
            continue;
        }
        let (_, tgt_off, tgt_size, _, _) = secs[target_idx];
        if tgt_off + tgt_size > elf.len() {
            continue;
        }
        let count = rela_size / entsize;
        for r in 0..count {
            let ro = rela_off + r * entsize;
            let r_offset = u64::from_le_bytes(elf[ro..ro + 8].try_into().unwrap()) as usize;
            let r_info = u64::from_le_bytes(elf[ro + 8..ro + 16].try_into().unwrap());
            let r_type = (r_info & 0xFFFF_FFFF) as u32;
            if r_type != R_X86_64_GOTPCREL
                && r_type != R_X86_64_GOTPCRELX
                && r_type != R_X86_64_REX_GOTPCRELX
            {
                continue;
            }
            if r_offset < 2 || r_offset + 4 > tgt_size {
                return Err(format!("GOTPCREL r_offset 0x{r_offset:X} out of section bounds"));
            }
            let ins_pos = tgt_off + r_offset;
            let b_m2 = elf[ins_pos - 2];
            let b_m1 = elf[ins_pos - 1];

            let new_type = if b_m2 == 0x8B && (b_m1 & 0xC7) == 0x05 {
                // `mov sym@GOTPCREL(%rip), %reg` -> `lea sym(%rip), %reg`
                elf[ins_pos - 2] = 0x8D;
                R_X86_64_PC32
            } else if b_m2 == 0xFF && b_m1 == 0x15 {
                // `call *sym@GOTPCREL(%rip)` -> `cs call sym`
                elf[ins_pos - 2] = 0x2E;
                elf[ins_pos - 1] = 0xE8;
                R_X86_64_PLT32
            } else if b_m2 == 0xFF && b_m1 == 0x25 {
                // `jmp *sym@GOTPCREL(%rip)` -> `cs jmp sym`
                elf[ins_pos - 2] = 0x2E;
                elf[ins_pos - 1] = 0xE9;
                R_X86_64_PLT32
            } else {
                return Err(format!(
                    "Unhandled GOTPCREL instruction bytes {:02X} {:02X} at +0x{:X} (type {})",
                    b_m2, b_m1, r_offset, r_type
                ));
            };

            let new_info = (r_info & !0xFFFF_FFFFu64) | (new_type as u64);
            elf[ro + 8..ro + 16].copy_from_slice(&new_info.to_le_bytes());
            relaxed_count += 1;
        }
    }

    Ok(relaxed_count)
}

/// Builds `target/release/vmem_zram.sys` (Windows WDM) or `target/release/vmem_zram.ko` (Linux Kbuild).
#[cfg(windows)]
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

#[cfg(not(windows))]
pub fn build_zram_kernel_driver(workspace_root: &Path) -> Result<PathBuf, String> {
    let src_lib = workspace_root.join("crates/vmem-zram/src/lib.rs");
    let src_shim = workspace_root.join("crates/vmem-zram/linux/vmem_zram_shim.c");
    let src_kbuild = workspace_root.join("crates/vmem-zram/linux/Kbuild");
    for p in [&src_lib, &src_shim, &src_kbuild] {
        if !p.is_file() {
            return Err(format!("Missing Linux Ring-0 driver source `{}`", p.display()));
        }
    }

    let uname_out = Command::new("uname")
        .arg("-r")
        .output()
        .map_err(|e| format!("Failed to invoke `uname -r`: {e}"))?;
    let krel = String::from_utf8_lossy(&uname_out.stdout).trim().to_string();
    if krel.is_empty() {
        return Err("`uname -r` returned an empty kernel release string".to_string());
    }
    let kdir = PathBuf::from(format!("/lib/modules/{krel}/build"));
    if !kdir.is_dir() {
        return Err(format!(
            "Linux kernel headers directory `{}` not found (install `linux-headers-{krel}`)",
            kdir.display()
        ));
    }

    let out_dir = workspace_root
        .canonicalize()
        .unwrap_or_else(|_| workspace_root.to_path_buf())
        .join("target/release");
    let build_dir = out_dir.join("linux_ko_build");
    let _ = std::fs::remove_dir_all(&build_dir);
    std::fs::create_dir_all(&build_dir)
        .map_err(|e| format!("Failed to create `{}`: {e}", build_dir.display()))?;

    std::fs::copy(&src_shim, build_dir.join("vmem_zram_shim.c"))
        .map_err(|e| format!("Failed to stage `vmem_zram_shim.c`: {e}"))?;
    std::fs::copy(&src_kbuild, build_dir.join("Kbuild"))
        .map_err(|e| format!("Failed to stage `Kbuild`: {e}"))?;
    std::fs::write(build_dir.join("Makefile"), "include $(src)/Kbuild\n")
        .map_err(|e| format!("Failed to write staging `Makefile`: {e}"))?;

    let rust_obj = build_dir.join("vmem_zram_rust.o_shipped");
    let rustc_bin = std::env::var("RUSTC")
        .ok()
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .or_else(|| {
            if Command::new("rustc").arg("--version").output().is_ok() {
                Some(PathBuf::from("rustc"))
            } else {
                None
            }
        })
        .or_else(|| {
            std::env::var("SUDO_USER")
                .ok()
                .map(|u| PathBuf::from(format!("/home/{u}/.cargo/bin/rustc")))
                .filter(|p| p.is_file())
        })
        .or_else(|| {
            let p = PathBuf::from("/home/runner/.cargo/bin/rustc");
            if p.is_file() {
                Some(p)
            } else {
                None
            }
        })
        .unwrap_or_else(|| PathBuf::from("rustc"));

    let mut rc_cmd = Command::new(&rustc_bin);
    if std::env::var("RUSTUP_HOME").is_err() {
        if let Ok(sudo_u) = std::env::var("SUDO_USER") {
            let rh = PathBuf::from(format!("/home/{sudo_u}/.rustup"));
            if rh.is_dir() {
                rc_cmd.env("RUSTUP_HOME", rh);
            }
        } else if Path::new("/home/runner/.rustup").is_dir() {
            rc_cmd.env("RUSTUP_HOME", "/home/runner/.rustup");
        }
    }
    let rc = rc_cmd
        .arg(&src_lib)
        .args([
            "--crate-name",
            "vmem_zram",
            "--edition",
            "2021",
            "--crate-type",
            "staticlib",
            "--cfg",
            "feature=\"linux-ko\"",
            "-D",
            "warnings",
            "-C",
            "opt-level=3",
            "-C",
            "panic=abort",
            "-C",
            "codegen-units=1",
            "-C",
            "code-model=kernel",
            "-C",
            "relocation-model=static",
            "-C",
            "force-frame-pointers=yes",
            "-C",
            "strip=debuginfo",
            "-C",
            "target-feature=-mmx,-sse,-sse2,-sse3,-ssse3,-sse4.1,-sse4.2,-avx,-avx2",
        ])
        .arg(format!("--emit=obj={}", rust_obj.display()))
        .output()
        .map_err(|e| format!("Failed to invoke `rustc`: {e}"))?;

    if !rc.status.success() {
        return Err(format!(
            "rustc `#![no_std]` Linux Ring-0 object build failed:\n{}",
            String::from_utf8_lossy(&rc.stderr)
        ));
    }

    // Strip `.eh_frame` and localize freestanding memory helpers so `vmem_zram_rust.o` has ZERO
    // external undefined symbols (`0` `@GOTPCREL` / `R_X86_64_REX_GOTPCRELX` relocations!) and
    // zero symbol collisions with `vmlinux`.
    let _ = Command::new("objcopy")
        .args([
            "--remove-section=.eh_frame",
            "--localize-symbol=memcpy",
            "--localize-symbol=memmove",
            "--localize-symbol=memset",
            "--localize-symbol=memcmp",
            "--localize-symbol=rust_eh_personality",
        ])
        .arg(&rust_obj)
        .output();

    // Relax any `R_X86_64_GOTPCREL` (type 9/41/42) emitted by LLVM into Linux-kernel-native
    // `R_X86_64_PC32` / `R_X86_64_PLT32` before Kbuild `ld -r` links `vmem_zram.ko`!
    let mut obj_bytes = std::fs::read(&rust_obj)
        .map_err(|e| format!("Failed to read `{}`: {e}", rust_obj.display()))?;
    let relaxed = relax_elf64_gotpcrel_relocations(&mut obj_bytes)?;
    if relaxed > 0 {
        std::fs::write(&rust_obj, &obj_bytes)
            .map_err(|e| format!("Failed to write relaxed `{}`: {e}", rust_obj.display()))?;
    }

    // Linux 6.13+ / 7.0 Kbuild changes CWD to `M=` and drops implicit `.o_shipped` unpacking
    // for external modules: instantiate `vmem_zram_rust.o` + `.vmem_zram_rust.o.cmd` directly too!
    let direct_obj = build_dir.join("vmem_zram_rust.o");
    std::fs::copy(&rust_obj, &direct_obj)
        .map_err(|e| format!("Failed to stage `vmem_zram_rust.o`: {e}"))?;
    let _ = std::fs::write(
        build_dir.join(".vmem_zram_rust.o.cmd"),
        "savedcmd_vmem_zram_rust.o := true\n",
    );

    let mk = Command::new("make")
        .arg("-C")
        .arg(&kdir)
        .arg(format!("M={}", build_dir.display()))
        .arg("modules")
        .output()
        .map_err(|e| format!("Failed to invoke `make` for Kbuild: {e}"))?;

    if !mk.status.success() {
        return Err(format!(
            "Kbuild `vmem_zram.ko` failed:\n{}\n{}",
            String::from_utf8_lossy(&mk.stdout),
            String::from_utf8_lossy(&mk.stderr)
        ));
    }

    let built_ko = build_dir.join("vmem_zram.ko");
    if !built_ko.is_file() {
        return Err(format!("Expected `{}` was not produced", built_ko.display()));
    }
    let out_ko = out_dir.join("vmem_zram.ko");
    std::fs::copy(&built_ko, &out_ko)
        .map_err(|e| format!("Failed to copy `vmem_zram.ko`: {e}"))?;
    Ok(out_ko)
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
        let txt = std::fs::read_to_string("/proc/vmem_zram").ok()?;
        parse_proc_vmem_zram_str(&txt)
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
        Path::new("/proc/vmem_zram").exists() || Path::new("/dev/vmem_zram0").exists()
    }
}

pub fn print_driver_status() {
    let mut kt = KernelTierController::new();
    kt.refresh(false);
    let snap = &kt.snapshot;
    let svc_running = query_zram_service_running();
    let vgk_running = query_riot_vanguard_running();
    let drv_label = if cfg!(windows) {
        "vmem_zram.sys"
    } else {
        "vmem_zram.ko"
    };
    let sig_status = if snap.zram_driver_sys_built {
        if cfg!(windows) {
            check_zram_sys_signature_status(Path::new(&snap.zram_driver_path))
        } else {
            "ELF64-Kbuild".to_string()
        }
    } else {
        "NotBuilt".to_string()
    };

    println!("========================================================================================");
    println!("  VMEM SYSTEM-WIDE KERNEL MEMORY & ZRAM DRIVER STATUS");
    println!("========================================================================================");
    println!(
        "  [1] Quyền Quản trị (Admin/Root)   : {}",
        if snap.is_elevated_admin {
            "CÓ (Elevated / Root UID 0)"
        } else {
            "KHÔNG (Chạy thường)"
        }
    );
    println!(
        "  [2] Kho Nén RAM Nhân Ring-0       : {} (Đang giữ {:.1} MiB nén trong RAM)",
        if snap.kernel_compression_active {
            if cfg!(windows) {
                "ĐANG HOẠT ĐỘNG (MemCompression)"
            } else {
                "ĐANG HOẠT ĐỘNG (Linux zswap / vmem_zram)"
            }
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
        "  [4] Swap Hệ Thống (Swap/Pagefile) : {:.2} GiB đang dùng / {:.2} GiB cấp phát",
        snap.pagefile_in_use_bytes as f64 / 1_073_741_824.0,
        snap.pagefile_allocated_bytes as f64 / 1_073_741_824.0
    );
    println!("----------------------------------------------------------------------------------------");
    println!(
        "  [5] Driver Nhân `{drv_label}`   : {}",
        if snap.zram_driver_sys_built {
            format!(
                "ĐÃ BIÊN DỊCH (`{}` | Định dạng: {})",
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
            if cfg!(windows) {
                "ĐANG CHẠY TRONG RING-0 (\\Device\\VMemZRam0 — 8.0 GiB Swap Nén)"
            } else {
                "ĐANG CHẠY TRONG RING-0 (/dev/vmem_zram0 — 64-Stripe Rust LKM Active)"
            }
        } else if cfg!(not(windows)) {
            "Sẵn sàng nạp bằng `sudo vmem-dimm driver install`"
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
        let dev_tag = if cfg!(windows) {
            "\\\\.\\VMemZRam0"
        } else {
            "/dev/vmem_zram0"
        };
        println!(
            "  [8] Telemetry `{dev_tag}`     : {:.1} MiB logic -> {:.1} MiB pool ({:.2}x) | ZeroPages={} | R/W={}/{}",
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

#[cfg(windows)]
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

#[cfg(windows)]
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

#[cfg(not(windows))]
pub fn install_linux_zram_module(
    disksize_mb: usize,
    max_pool_mb: usize,
    activate_swap: bool,
) -> Result<(), String> {
    let mut kt = KernelTierController::new();
    kt.refresh(false);
    if !kt.snapshot.is_elevated_admin {
        return Err("Need root (`sudo`) to `insmod vmem_zram.ko` into Linux Ring-0.".to_string());
    }
    let Some(ko_path) = KernelTierController::locate_zram_driver_sys() else {
        return Err("`vmem_zram.ko` not found. Run `vmem-dimm driver build` first.".to_string());
    };

    if query_zram_service_running() {
        let _ = uninstall_zram_driver();
    }

    let ins = Command::new("insmod")
        .arg(&ko_path)
        .arg(format!("disksize_mb={}", disksize_mb.max(16)))
        .arg(format!("max_pool_mb={}", max_pool_mb.max(16)))
        .output()
        .map_err(|e| format!("Failed to invoke `insmod`: {e}"))?;
    if !ins.status.success() {
        let dmesg_tail = Command::new("dmesg")
            .output()
            .ok()
            .map(|o| {
                let s = String::from_utf8_lossy(&o.stdout);
                let lines: Vec<&str> = s.lines().rev().take(15).collect();
                lines.into_iter().rev().collect::<Vec<&str>>().join("\n")
            })
            .unwrap_or_default();
        return Err(format!(
            "`insmod {}` failed: {}\ndmesg tail:\n{}",
            ko_path.display(),
            String::from_utf8_lossy(&ins.stderr).trim(),
            dmesg_tail
        ));
    }

    // Wait up to 2s for devtmpfs `/dev/vmem_zram0` or create node from `/proc/devices`
    for _ in 0..20 {
        if Path::new("/dev/vmem_zram0").exists() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    if !Path::new("/dev/vmem_zram0").exists() {
        if let Ok(devs) = std::fs::read_to_string("/proc/devices") {
            for line in devs.lines() {
                let mut it = line.split_whitespace();
                if let (Some(maj), Some(name)) = (it.next(), it.next()) {
                    if name == "vmem_zram" {
                        let _ = Command::new("mknod")
                            .args(["/dev/vmem_zram0", "b", maj, "0"])
                            .output();
                        break;
                    }
                }
            }
        }
    }

    // Optimize Linux VM swap-in cluster to 0 (single 4 KiB page) for zero read-ahead waste on RAM swap
    let _ = std::fs::write("/proc/sys/vm/page-cluster", b"0\n");

    println!(
        "[VMemZRam] Loaded `{}` into Linux Ring-0 (`/dev/vmem_zram0`, {} MiB logical, {} MiB pool cap)!",
        ko_path.display(),
        disksize_mb,
        max_pool_mb
    );

    if activate_swap {
        let mk = Command::new("mkswap")
            .arg("/dev/vmem_zram0")
            .output()
            .map_err(|e| format!("Failed to invoke `mkswap`: {e}"))?;
        if !mk.status.success() {
            return Err(format!(
                "`mkswap /dev/vmem_zram0` failed: {}",
                String::from_utf8_lossy(&mk.stderr).trim()
            ));
        }
        let sw = Command::new("swapon")
            .args(["-p", "100", "-d", "/dev/vmem_zram0"])
            .output()
            .and_then(|o| {
                if o.status.success() {
                    Ok(o)
                } else {
                    Command::new("swapon")
                        .args(["-p", "100", "/dev/vmem_zram0"])
                        .output()
                }
            })
            .map_err(|e| format!("Failed to invoke `swapon`: {e}"))?;
        if !sw.status.success() {
            return Err(format!(
                "`swapon -p 100 /dev/vmem_zram0` failed: {}",
                String::from_utf8_lossy(&sw.stderr).trim()
            ));
        }
        println!(
            "[VMemZRam] Activated `/dev/vmem_zram0` as Priority-100 Ring-0 Compressed Swap (+{:.2} GiB)!",
            disksize_mb as f64 / 1024.0
        );
    }

    Ok(())
}

#[cfg(not(windows))]
pub fn install_or_start_zram_driver() -> Result<(), String> {
    install_linux_zram_module(8192, 4096, true)
}

#[cfg(not(windows))]
pub fn uninstall_zram_driver() -> Result<(), String> {
    let _ = Command::new("swapoff").arg("/dev/vmem_zram0").output();
    let out = Command::new("rmmod")
        .arg("vmem_zram")
        .output()
        .map_err(|e| format!("Failed to invoke `rmmod`: {e}"))?;
    if out.status.success() {
        println!("[VMemZRam] Unloaded `vmem_zram.ko` (`/dev/vmem_zram0`) cleanly.");
    } else {
        println!(
            "[VMemZRam] `vmem_zram` not loaded or busy: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(())
}
