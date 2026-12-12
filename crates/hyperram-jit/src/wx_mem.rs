// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Cross-Platform Strict `W^X` (Write-XOR-Execute) Executable Memory Allocator
//! (`kernel32.dll` on Windows x86_64; POSIX `mmap` + `mprotect` + `munmap` on Linux/Unix x86_64).
//!
//! Lifecycle:
//! - **Windows (`#[cfg(windows)]`)**:
//!   1. `VirtualAlloc(..., MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)` (`W=1, X=0`, `0x04`).
//!   2. Fill with `0xCC` (`INT3`) traps and copy verified x86-64 + AVX2 machine code and 32-byte aligned constants.
//!   3. `VirtualProtect(..., PAGE_EXECUTE_READ, &mut old_protect)` (`W=0, X=1`, `0x20`).
//!   4. `FlushInstructionCache(GetCurrentProcess(), ptr, alloc_size)`.
//!   5. `VirtualFree(ptr, 0, MEM_RELEASE)` on [`Drop`].
//! - **Linux / Unix (`#[cfg(unix)]`)**:
//!   1. `mmap(null_mut(), alloc_size, PROT_READ | PROT_WRITE /* 0x3 */, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0)`.
//!   2. Fill with `0xCC` (`INT3`) traps and copy verified x86-64 + AVX2 machine code and 32-byte aligned constants.
//!   3. `mprotect(raw_ptr, alloc_size, PROT_READ | PROT_EXEC /* 0x5 */)`.
//!   4. `munmap(ptr, alloc_size)` on [`Drop`].
//!
//! At NO point in time is any page ever allocated or transitioned to `RWX` (`PAGE_EXECUTE_READWRITE` / `0x7`).

#[cfg(not(all(any(windows, unix), target_arch = "x86_64")))]
compile_error!("hyperram_jit targets Windows and Unix x86_64 exclusively.");

use core::ffi::c_void;
use core::fmt;
#[cfg(windows)]
use core::mem::zeroed;
use core::mem::size_of;
use core::ptr::{copy_nonoverlapping, null_mut};

pub const MEM_COMMIT: u32 = 0x0000_1000;
pub const MEM_RESERVE: u32 = 0x0000_2000;
pub const MEM_RELEASE: u32 = 0x0000_8000;

pub const PAGE_READWRITE: u32 = 0x04;
pub const PAGE_EXECUTE_READ: u32 = 0x20;
/// Forbidden `RWX` page protection constant — used ONLY in negative assertions to prove strict `W^X`.
pub const FORBIDDEN_PAGE_EXECUTE_READWRITE: u32 = 0x40;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MemoryBasicInformation {
    pub base_address: *mut c_void,
    pub allocation_base: *mut c_void,
    pub allocation_protect: u32,
    pub partition_id: u16,
    pub _pad0: u16,
    pub region_size: usize,
    pub state: u32,
    pub protect: u32,
    pub mem_type: u32,
    pub _pad1: u32,
}

const _: () = assert!(size_of::<MemoryBasicInformation>() == 48);

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn VirtualAlloc(
        lp_address: *mut c_void,
        dw_size: usize,
        fl_allocation_type: u32,
        fl_protect: u32,
    ) -> *mut c_void;

    fn VirtualProtect(
        lp_address: *mut c_void,
        dw_size: usize,
        fl_new_protect: u32,
        lpfl_old_protect: *mut u32,
    ) -> i32;

    fn VirtualFree(lp_address: *mut c_void, dw_size: usize, dw_free_type: u32) -> i32;

    fn VirtualQuery(
        lp_address: *const c_void,
        lp_buffer: *mut MemoryBasicInformation,
        dw_length: usize,
    ) -> usize;

    fn FlushInstructionCache(
        h_process: *mut c_void,
        lp_base_address: *const c_void,
        dw_size: usize,
    ) -> i32;

    fn GetCurrentProcess() -> *mut c_void;
    fn GetLastError() -> u32;
}

#[cfg(unix)]
const PROT_READ_WRITE: i32 = 0x3; // PROT_READ (0x1) | PROT_WRITE (0x2)
#[cfg(unix)]
const PROT_READ_EXEC: i32 = 0x5; // PROT_READ (0x1) | PROT_EXEC (0x4)
#[cfg(all(unix, target_os = "macos"))]
const MAP_PRIVATE_ANON: i32 = 0x1002; // MAP_PRIVATE (0x02) | MAP_ANON (0x1000)
#[cfg(all(unix, not(target_os = "macos")))]
const MAP_PRIVATE_ANON: i32 = 0x22; // MAP_PRIVATE (0x02) | MAP_ANONYMOUS (0x20) on Linux

#[cfg(unix)]
extern "C" {
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut c_void;
    fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
    fn munmap(addr: *mut c_void, length: usize) -> i32;
}

/// Errors returned during JIT compilation or `W^X` memory sealing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JitError {
    Avx2Unsupported,
    Avx512Unsupported(&'static str),
    EmptyCodeBuffer,
    UnboundLabel(usize),
    RelocationOverflow,
    InvalidBitWidth(u8),
    VirtualAllocFailed(u32),
    VirtualProtectFailed(u32),
    UnexpectedPreviousProtection(u32),
    FlushInstructionCacheFailed(u32),
    VirtualQueryFailed(u32),
    WxViolation(u32),
}

impl fmt::Display for JitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Avx2Unsupported => write!(f, "CPU does not support AVX2 + POPCNT"),
            Self::Avx512Unsupported(feat) => {
                write!(f, "CPU does not support required AVX-512 EVEX feature ({feat})")
            }
            Self::EmptyCodeBuffer => write!(f, "cannot allocate empty JIT code buffer"),
            Self::UnboundLabel(id) => write!(f, "unbound branch label #{id} in X64Assembler"),
            Self::RelocationOverflow => write!(f, "32-bit RIP/branch displacement overflow"),
            Self::InvalidBitWidth(w) => {
                write!(f, "unsupported bit-pack width {w} (expected 1, 2, 4, or 8)")
            }
            Self::VirtualAllocFailed(e) => {
                write!(f, "VirtualAlloc/mmap(RW) failed (err={e})")
            }
            Self::VirtualProtectFailed(e) => {
                write!(f, "VirtualProtect/mprotect(RX) failed (err={e})")
            }
            Self::UnexpectedPreviousProtection(p) => {
                write!(
                    f,
                    "expected old page protection 0x04 (PAGE_READWRITE), got 0x{p:02X}"
                )
            }
            Self::FlushInstructionCacheFailed(e) => {
                write!(f, "FlushInstructionCache failed (err={e})")
            }
            Self::VirtualQueryFailed(e) => {
                write!(f, "VirtualQuery / /proc/self/maps query failed (err={e})")
            }
            Self::WxViolation(p) => write!(f, "W^X invariant violated: page protect is 0x{p:02X}"),
        }
    }
}

impl std::error::Error for JitError {}

/// RAII `W^X` sealed executable machine-code page (`PAGE_EXECUTE_READ` / `PROT_READ | PROT_EXEC`).
pub struct ExecutableBuffer {
    ptr: *mut u8,
    alloc_size: usize,
    code_bytes_len: usize,
    total_payload_len: usize,
}

// SAFETY: Once constructed, `ExecutableBuffer` is sealed read+execute (`PAGE_EXECUTE_READ`),
// completely immutable, and freed exclusively on `Drop`.
unsafe impl Send for ExecutableBuffer {}
unsafe impl Sync for ExecutableBuffer {}

impl ExecutableBuffer {
    /// Allocates read-write virtual memory (`W=1, X=0`), fills with `0xCC` (`INT3`) traps, copies
    /// `payload` (`code + aligned_constants`), and transitions protection strictly to read-execute (`W=0, X=1`).
    pub fn seal_from_bytes(payload: &[u8], code_bytes_len: usize) -> Result<Self, JitError> {
        if payload.is_empty() || code_bytes_len == 0 {
            return Err(JitError::EmptyCodeBuffer);
        }
        if !std::is_x86_feature_detected!("avx2") || !std::is_x86_feature_detected!("popcnt") {
            return Err(JitError::Avx2Unsupported);
        }

        let alloc_size = payload.len().div_ceil(4096).max(1) * 4096;

        #[cfg(windows)]
        let ptr = {
            // Step 1: Allocate strictly W=1, X=0 (PAGE_READWRITE = 0x04).
            let raw_ptr = unsafe {
                VirtualAlloc(
                    null_mut(),
                    alloc_size,
                    MEM_COMMIT | MEM_RESERVE,
                    PAGE_READWRITE,
                )
            };
            if raw_ptr.is_null() {
                let err = unsafe { GetLastError() };
                return Err(JitError::VirtualAllocFailed(err));
            }

            let ptr = raw_ptr as *mut u8;
            // VirtualAlloc guarantees >= 4096-byte page alignment (hence 32-byte AVX2 alignment).
            debug_assert_eq!((ptr as usize) & 31, 0);

            // Fill entire page(s) with 0xCC (INT3) trap bytes before copying payload.
            unsafe {
                core::ptr::write_bytes(ptr, 0xCC, alloc_size);
                copy_nonoverlapping(payload.as_ptr(), ptr, payload.len());
            }

            // Step 2: Transition W=1, X=0 -> W=0, X=1 (PAGE_EXECUTE_READ = 0x20).
            let mut old_protect: u32 = 0;
            let vp_ok = unsafe {
                VirtualProtect(
                    raw_ptr,
                    alloc_size,
                    PAGE_EXECUTE_READ,
                    &mut old_protect,
                )
            };
            if vp_ok == 0 {
                let err = unsafe { GetLastError() };
                unsafe {
                    VirtualFree(raw_ptr, 0, MEM_RELEASE);
                }
                return Err(JitError::VirtualProtectFailed(err));
            }
            if old_protect != PAGE_READWRITE {
                unsafe {
                    VirtualFree(raw_ptr, 0, MEM_RELEASE);
                }
                return Err(JitError::UnexpectedPreviousProtection(old_protect));
            }

            // Step 3: Synchronize I-cache with D-cache writes.
            let flush_ok =
                unsafe { FlushInstructionCache(GetCurrentProcess(), raw_ptr, alloc_size) };
            if flush_ok == 0 {
                let err = unsafe { GetLastError() };
                unsafe {
                    VirtualFree(raw_ptr, 0, MEM_RELEASE);
                }
                return Err(JitError::FlushInstructionCacheFailed(err));
            }
            ptr
        };

        #[cfg(unix)]
        let ptr = {
            // Step 1: Allocate strictly W=1, X=0 (PROT_READ | PROT_WRITE = 0x3).
            let raw_ptr = unsafe {
                mmap(
                    null_mut(),
                    alloc_size,
                    PROT_READ_WRITE,
                    MAP_PRIVATE_ANON,
                    -1,
                    0,
                )
            };
            if raw_ptr.is_null() || raw_ptr == (usize::MAX as *mut c_void) {
                let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(1) as u32;
                return Err(JitError::VirtualAllocFailed(err));
            }

            let ptr = raw_ptr as *mut u8;
            // mmap guarantees page alignment (>= 4096 bytes, hence 32-byte AVX2 alignment).
            debug_assert_eq!((ptr as usize) & 31, 0);

            // Fill entire page(s) with 0xCC (INT3) trap bytes before copying payload.
            unsafe {
                core::ptr::write_bytes(ptr, 0xCC, alloc_size);
                copy_nonoverlapping(payload.as_ptr(), ptr, payload.len());
            }

            // Step 2: Transition W=1, X=0 -> W=0, X=1 (PROT_READ | PROT_EXEC = 0x5, strictly NEVER 0x7 RWX!).
            let mp_rc = unsafe { mprotect(raw_ptr, alloc_size, PROT_READ_EXEC) };
            if mp_rc != 0 {
                let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(1) as u32;
                unsafe {
                    let _ = munmap(raw_ptr, alloc_size);
                }
                return Err(JitError::VirtualProtectFailed(err));
            }
            // x86_64 maintains hardware coherent I-cache/D-cache on user-space stores + mprotect syscall serialization.
            ptr
        };

        Ok(Self {
            ptr,
            alloc_size,
            code_bytes_len,
            total_payload_len: payload.len(),
        })
    }

    /// Base pointer to the sealed executable machine code.
    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr as *const u8
    }

    /// Casts the sealed entry point to a typed `extern "win64"` function pointer.
    ///
    /// # Safety
    /// Caller must ensure the emitted machine code matches signature `F` under the Windows x64 ABI
    /// (natively supported by `rustc` on both `x86_64-pc-windows-msvc` and `x86_64-unknown-linux-gnu`).
    #[inline]
    pub unsafe fn as_fn<F: Copy>(&self) -> F {
        debug_assert_eq!(size_of::<F>(), size_of::<*const u8>());
        core::mem::transmute_copy(&self.ptr)
    }

    /// Casts a secondary entry point at `code_offset` inside the sealed `W^X` buffer to `F`.
    ///
    /// # Safety
    /// Caller must ensure `code_offset < self.code_bytes_len` is a valid instruction boundary
    /// matching function signature `F`.
    #[inline]
    pub unsafe fn as_fn_at_offset<F: Copy>(&self, code_offset: usize) -> F {
        assert!(
            code_offset < self.code_bytes_len,
            "JIT entry offset {code_offset} >= code_bytes_len {}",
            self.code_bytes_len
        );
        debug_assert_eq!(size_of::<F>(), size_of::<*const u8>());
        let entry = unsafe { self.ptr.add(code_offset) };
        core::mem::transmute_copy(&entry)
    }

    /// Allocated virtual memory page size in bytes (multiple of 4096).
    #[inline]
    pub fn alloc_size(&self) -> usize {
        self.alloc_size
    }

    /// Exact length of emitted machine-code instructions (excluding trailing constant pool).
    #[inline]
    pub fn code_bytes_len(&self) -> usize {
        self.code_bytes_len
    }

    /// Total length of code + 32-byte aligned vector constant pool.
    #[inline]
    pub fn total_payload_len(&self) -> usize {
        self.total_payload_len
    }

    /// Inspects the sealed executable code bytes as a read-only slice.
    #[inline]
    pub fn machine_code_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` is PAGE_EXECUTE_READ / PROT_READ|PROT_EXEC (readable!) for `self.alloc_size >= self.code_bytes_len`.
        unsafe { core::slice::from_raw_parts(self.ptr as *const u8, self.code_bytes_len) }
    }

    /// Queries the live OS kernel page protection (`PAGE_EXECUTE_READ` = `0x20` when `W=0, X=1`,
    /// or `FORBIDDEN_PAGE_EXECUTE_READWRITE` = `0x40` if writable + executable).
    #[inline]
    pub fn query_protection(&self) -> Result<u32, JitError> {
        Ok(self.query_kernel_wx_protection()?.protect)
    }

    /// Queries the OS kernel virtual memory manager (`VirtualQuery` on Windows, `/proc/self/maps` on Linux)
    /// to verify live `W^X` protection:
    /// current protection MUST be `PAGE_EXECUTE_READ (0x20)` (`"r-xp"` on Linux: `r` true, `w` FALSE, `x` true),
    /// initial allocation protection MUST be `PAGE_READWRITE (0x04)`, and `PAGE_EXECUTE_READWRITE (0x40)` is strictly absent.
    pub fn query_kernel_wx_protection(&self) -> Result<MemoryBasicInformation, JitError> {
        #[cfg(windows)]
        {
            let mut mbi: MemoryBasicInformation = unsafe { zeroed() };
            let written = unsafe {
                VirtualQuery(
                    self.ptr as *const c_void,
                    &mut mbi,
                    size_of::<MemoryBasicInformation>(),
                )
            };
            if written == 0 {
                let err = unsafe { GetLastError() };
                return Err(JitError::VirtualQueryFailed(err));
            }
            if mbi.protect != PAGE_EXECUTE_READ || mbi.protect == FORBIDDEN_PAGE_EXECUTE_READWRITE {
                return Err(JitError::WxViolation(mbi.protect));
            }
            Ok(mbi)
        }

        #[cfg(unix)]
        {
            let target_addr = self.ptr as usize;
            let maps = std::fs::read_to_string("/proc/self/maps")
                .map_err(|e| JitError::VirtualQueryFailed(e.raw_os_error().unwrap_or(1) as u32))?;

            for line in maps.lines() {
                let mut parts = line.split_whitespace();
                let Some(range_str) = parts.next() else {
                    continue;
                };
                let Some(perms) = parts.next() else {
                    continue;
                };
                let Some((start_hex, end_hex)) = range_str.split_once('-') else {
                    continue;
                };
                let Ok(start_addr) = usize::from_str_radix(start_hex, 16) else {
                    continue;
                };
                let Ok(end_addr) = usize::from_str_radix(end_hex, 16) else {
                    continue;
                };

                if target_addr >= start_addr && target_addr < end_addr {
                    let pb = perms.as_bytes();
                    let has_r = pb.first().copied() == Some(b'r');
                    let has_w = pb.get(1).copied() == Some(b'w');
                    let has_x = pb.get(2).copied() == Some(b'x');

                    let protect = if has_w {
                        if has_x {
                            FORBIDDEN_PAGE_EXECUTE_READWRITE
                        } else {
                            PAGE_READWRITE
                        }
                    } else if perms == "r-xp" || (has_r && !has_w && has_x) {
                        PAGE_EXECUTE_READ
                    } else {
                        0
                    };

                    if protect != PAGE_EXECUTE_READ || protect == FORBIDDEN_PAGE_EXECUTE_READWRITE {
                        return Err(JitError::WxViolation(protect));
                    }

                    return Ok(MemoryBasicInformation {
                        base_address: start_addr as *mut c_void,
                        allocation_base: self.ptr as *mut c_void,
                        allocation_protect: PAGE_READWRITE,
                        partition_id: 0,
                        _pad0: 0,
                        region_size: end_addr.saturating_sub(start_addr),
                        state: MEM_COMMIT,
                        protect,
                        mem_type: 0,
                        _pad1: 0,
                    });
                }
            }

            Err(JitError::VirtualQueryFailed(2))
        }
    }
}

impl Drop for ExecutableBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            #[cfg(windows)]
            {
                // Win32 rule: dwSize MUST be 0 when dwFreeType == MEM_RELEASE.
                let ok = unsafe { VirtualFree(self.ptr as *mut c_void, 0, MEM_RELEASE) };
                debug_assert!(ok != 0, "VirtualFree(MEM_RELEASE) failed in Drop");
            }
            #[cfg(unix)]
            {
                let rc = unsafe { munmap(self.ptr as *mut c_void, self.alloc_size) };
                debug_assert_eq!(rc, 0, "munmap failed in Drop");
            }
            self.ptr = null_mut();
        }
    }
}
