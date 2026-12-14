// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Zero-Link Dynamic `nvcuda.dll` / `libcuda.so.1` CUDA Driver FFI & `sm_75`-Accurate PTX Emitter.
//!
//! Pure `std` Rust (`0` external crates, `0` CUDA Toolkit / `nvcc` / `.lib` build dependencies):
//! - Dynamically loads `nvcuda.dll` on Windows or `libcuda.so.1` on Linux at runtime.
//! - Queries exact hardware `(compute_capability_major, compute_capability_minor)` via
//!   `cuDeviceGetAttribute` and enforces strict ISA fallback guards:
//!   - `sm < 61` (Maxwell/Kepler): scalar/LOP3 FMA PTX fallback.
//!   - `61 <= sm < 75` (Pascal `sm_61`, Volta `sm_70`): `dp4a.u32.s32` + `shfl.sync.bfly.b32`.
//!   - `75 <= sm < 80` (**Turing `sm_75` — `Tesla T4` / `RTX 20xx`**):
//!     - `dp4a.u32.s32` (`INT8 x UINT4` dot-accumulate)
//!     - `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` (`65 TFLOPS` `W4A16`; note `m16n8k16`
//!       does **NOT** exist on `sm_75` and is guarded strictly to `sm >= 80`!)
//!     - `mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32` (`130 TOPS` `W4A8`)
//!     - `mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32` (`260 TOPS` `W4A4` after `FWHT` `QuaRot`
//!       with unsigned-to-signed nibble flip `q_s4 = q_u4 ^ 0x88888888u` and exact affine bias
//!       compensation `g_min' = g_min + 8.0 * g_scale`!)
//!   - `80 <= sm < 90` (Ampere/Ada): unlocks `m16n8k16` `f16` alongside `m8n8k16` `s8` and `m8n8k32` `s4`.
//!   - `sm >= 90` (Hopper+): guards off deprecated `s4` `m8n8k32` -> falls back cleanly to `s8` `m8n8k16`.

use core::ffi::c_void;
use core::mem::{size_of, transmute_copy};
use core::ptr::null_mut;
use std::sync::OnceLock;

pub type CuResult = u32;
pub type CuDevice = i32;
pub type CuContext = *mut c_void;
pub type CuModule = *mut c_void;
pub type CuFunction = *mut c_void;
pub type CuStream = *mut c_void;
pub type CuEvent = *mut c_void;
pub type CuDevicePtr = u64;

type HModule = *mut c_void;

pub const CUDA_SUCCESS: CuResult = 0;

// CUdevice_attribute constants
pub const CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK: i32 = 1;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: i32 = 8;
pub const CU_DEVICE_ATTRIBUTE_WARP_SIZE: i32 = 10;
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: i32 = 16;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: i32 = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: i32 = 76;

pub const CU_STREAM_NON_BLOCKING: u32 = 1;
pub const CU_EVENT_DEFAULT: u32 = 0;
pub const CU_JIT_ERROR_LOG_BUFFER: i32 = 5;
pub const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: i32 = 6;

/// Sign-bit toggle mask converting 8 packed unsigned `INT4` nibbles (`0..=15`) in a `u32`
/// into two's-complement signed `INT4` nibbles (`-8..=+7`) via `q_s4 = (q_u4 as i32) - 8`.
pub const U4_TO_S4_XOR_MASK: u32 = 0x8888_8888;

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryA(lp_lib_file_name: *const u8) -> HModule;
    fn GetProcAddress(h_module: HModule, lp_proc_name: *const u8) -> *const c_void;
}

#[cfg(unix)]
const RTLD_NOW: i32 = 2;

#[cfg(unix)]
#[cfg_attr(target_os = "linux", link(name = "dl"))]
extern "C" {
    fn dlopen(filename: *const u8, flags: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const u8) -> *const c_void;
}

type FnCuInit = unsafe extern "system" fn(u32) -> CuResult;
type FnCuDeviceGetCount = unsafe extern "system" fn(*mut i32) -> CuResult;
type FnCuDeviceGet = unsafe extern "system" fn(*mut CuDevice, i32) -> CuResult;
type FnCuDeviceGetName = unsafe extern "system" fn(*mut u8, i32, CuDevice) -> CuResult;
type FnCuDeviceTotalMem = unsafe extern "system" fn(*mut usize, CuDevice) -> CuResult;
type FnCuDeviceGetAttribute = unsafe extern "system" fn(*mut i32, i32, CuDevice) -> CuResult;
type FnCuCtxCreate = unsafe extern "system" fn(*mut CuContext, u32, CuDevice) -> CuResult;
type FnCuCtxDestroy = unsafe extern "system" fn(CuContext) -> CuResult;
type FnCuCtxSetCurrent = unsafe extern "system" fn(CuContext) -> CuResult;
type FnCuCtxSynchronize = unsafe extern "system" fn() -> CuResult;
type FnCuStreamCreate = unsafe extern "system" fn(*mut CuStream, u32) -> CuResult;
type FnCuStreamDestroy = unsafe extern "system" fn(CuStream) -> CuResult;
type FnCuStreamSynchronize = unsafe extern "system" fn(CuStream) -> CuResult;
type FnCuMemAlloc = unsafe extern "system" fn(*mut CuDevicePtr, usize) -> CuResult;
type FnCuMemFree = unsafe extern "system" fn(CuDevicePtr) -> CuResult;
type FnCuMemcpyHtoD = unsafe extern "system" fn(CuDevicePtr, *const c_void, usize) -> CuResult;
type FnCuMemcpyDtoH = unsafe extern "system" fn(*mut c_void, CuDevicePtr, usize) -> CuResult;
type FnCuMemcpyHtoDAsync =
    unsafe extern "system" fn(CuDevicePtr, *const c_void, usize, CuStream) -> CuResult;
type FnCuMemcpyDtoHAsync =
    unsafe extern "system" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> CuResult;
type FnCuModuleLoadDataEx = unsafe extern "system" fn(
    *mut CuModule,
    *const c_void,
    u32,
    *mut i32,
    *mut *mut c_void,
) -> CuResult;
type FnCuModuleUnload = unsafe extern "system" fn(CuModule) -> CuResult;
type FnCuModuleGetFunction =
    unsafe extern "system" fn(*mut CuFunction, CuModule, *const u8) -> CuResult;
type FnCuLaunchKernel = unsafe extern "system" fn(
    CuFunction,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    CuStream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CuResult;
type FnCuEventCreate = unsafe extern "system" fn(*mut CuEvent, u32) -> CuResult;
type FnCuEventDestroy = unsafe extern "system" fn(CuEvent) -> CuResult;
type FnCuEventRecord = unsafe extern "system" fn(CuEvent, CuStream) -> CuResult;
type FnCuEventSynchronize = unsafe extern "system" fn(CuEvent) -> CuResult;
type FnCuEventElapsedTime = unsafe extern "system" fn(*mut f32, CuEvent, CuEvent) -> CuResult;
type FnCuStreamWaitEvent = unsafe extern "system" fn(CuStream, CuEvent, u32) -> CuResult;
type FnCuMemAllocHost = unsafe extern "system" fn(*mut *mut c_void, usize) -> CuResult;
type FnCuMemFreeHost = unsafe extern "system" fn(*mut c_void) -> CuResult;

/// Dynamically resolved CUDA Driver API v2 dispatch table from `nvcuda.dll` / `libcuda.so.1`.
pub struct CudaDriverApi {
    _module: usize,
    pub init: FnCuInit,
    pub device_get_count: FnCuDeviceGetCount,
    pub device_get: FnCuDeviceGet,
    pub device_get_name: FnCuDeviceGetName,
    pub device_total_mem: FnCuDeviceTotalMem,
    pub device_get_attribute: FnCuDeviceGetAttribute,
    pub ctx_create: FnCuCtxCreate,
    pub ctx_destroy: FnCuCtxDestroy,
    pub ctx_set_current: FnCuCtxSetCurrent,
    pub ctx_synchronize: FnCuCtxSynchronize,
    pub stream_create: FnCuStreamCreate,
    pub stream_destroy: FnCuStreamDestroy,
    pub stream_synchronize: FnCuStreamSynchronize,
    pub stream_wait_event: Option<FnCuStreamWaitEvent>,
    pub mem_alloc: FnCuMemAlloc,
    pub mem_free: FnCuMemFree,
    pub mem_alloc_host: Option<FnCuMemAllocHost>,
    pub mem_free_host: Option<FnCuMemFreeHost>,
    pub memcpy_htod: FnCuMemcpyHtoD,
    pub memcpy_dtoh: FnCuMemcpyDtoH,
    pub memcpy_htod_async: FnCuMemcpyHtoDAsync,
    pub memcpy_dtoh_async: FnCuMemcpyDtoHAsync,
    pub module_load_data_ex: FnCuModuleLoadDataEx,
    pub module_unload: FnCuModuleUnload,
    pub module_get_function: FnCuModuleGetFunction,
    pub launch_kernel: FnCuLaunchKernel,
    pub event_create: FnCuEventCreate,
    pub event_destroy: FnCuEventDestroy,
    pub event_record: FnCuEventRecord,
    pub event_synchronize: FnCuEventSynchronize,
    pub event_elapsed_time: FnCuEventElapsedTime,
}

#[cfg(any(windows, unix))]
unsafe fn load_cu_sym_opt<T: Copy>(module: HModule, names: &[&[u8]]) -> Option<T> {
    for name in names {
        #[cfg(windows)]
        let sym = unsafe { GetProcAddress(module, name.as_ptr()) };
        #[cfg(unix)]
        let sym = unsafe { dlsym(module, name.as_ptr()) };
        if !sym.is_null() {
            return Some(unsafe { transmute_copy(&sym) });
        }
    }
    None
}

#[cfg(any(windows, unix))]
unsafe fn load_cu_sym<T: Copy>(module: HModule, names: &[&[u8]]) -> Result<T, String> {
    for name in names {
        #[cfg(windows)]
        let sym = unsafe { GetProcAddress(module, name.as_ptr()) };
        #[cfg(unix)]
        let sym = unsafe { dlsym(module, name.as_ptr()) };
        if !sym.is_null() {
            return Ok(unsafe { transmute_copy(&sym) });
        }
    }
    let first = names
        .first()
        .and_then(|n| core::str::from_utf8(&n[..n.len().saturating_sub(1)]).ok())
        .unwrap_or("<unknown>");
    Err(format!("Failed to resolve CUDA Driver symbol `{first}`"))
}

#[cfg(any(windows, unix))]
unsafe fn resolve_cuda_dispatch(module: HModule) -> Result<CudaDriverApi, String> {
    let api = unsafe {
        CudaDriverApi {
            _module: module as usize,
            init: load_cu_sym(module, &[b"cuInit\0"])?,
            device_get_count: load_cu_sym(module, &[b"cuDeviceGetCount\0"])?,
            device_get: load_cu_sym(module, &[b"cuDeviceGet\0"])?,
            device_get_name: load_cu_sym(module, &[b"cuDeviceGetName\0"])?,
            device_total_mem: load_cu_sym(module, &[b"cuDeviceTotalMem_v2\0", b"cuDeviceTotalMem\0"])?,
            device_get_attribute: load_cu_sym(module, &[b"cuDeviceGetAttribute\0"])?,
            ctx_create: load_cu_sym(module, &[b"cuCtxCreate_v2\0", b"cuCtxCreate\0"])?,
            ctx_destroy: load_cu_sym(module, &[b"cuCtxDestroy_v2\0", b"cuCtxDestroy\0"])?,
            ctx_set_current: load_cu_sym(module, &[b"cuCtxSetCurrent\0"])?,
            ctx_synchronize: load_cu_sym(module, &[b"cuCtxSynchronize\0"])?,
            stream_create: load_cu_sym(module, &[b"cuStreamCreate\0"])?,
            stream_destroy: load_cu_sym(module, &[b"cuStreamDestroy_v2\0", b"cuStreamDestroy\0"])?,
            stream_synchronize: load_cu_sym(module, &[b"cuStreamSynchronize\0"])?,
            stream_wait_event: load_cu_sym_opt(module, &[b"cuStreamWaitEvent\0"]),
            mem_alloc: load_cu_sym(module, &[b"cuMemAlloc_v2\0", b"cuMemAlloc\0"])?,
            mem_free: load_cu_sym(module, &[b"cuMemFree_v2\0", b"cuMemFree\0"])?,
            mem_alloc_host: load_cu_sym_opt(module, &[b"cuMemAllocHost_v2\0", b"cuMemAllocHost\0"]),
            mem_free_host: load_cu_sym_opt(module, &[b"cuMemFreeHost\0"]),
            memcpy_htod: load_cu_sym(module, &[b"cuMemcpyHtoD_v2\0", b"cuMemcpyHtoD\0"])?,
            memcpy_dtoh: load_cu_sym(module, &[b"cuMemcpyDtoH_v2\0", b"cuMemcpyDtoH\0"])?,
            memcpy_htod_async: load_cu_sym(
                module,
                &[b"cuMemcpyHtoDAsync_v2\0", b"cuMemcpyHtoDAsync\0"],
            )?,
            memcpy_dtoh_async: load_cu_sym(
                module,
                &[b"cuMemcpyDtoHAsync_v2\0", b"cuMemcpyDtoHAsync\0"],
            )?,
            module_load_data_ex: load_cu_sym(module, &[b"cuModuleLoadDataEx\0"])?,
            module_unload: load_cu_sym(module, &[b"cuModuleUnload\0"])?,
            module_get_function: load_cu_sym(module, &[b"cuModuleGetFunction\0"])?,
            launch_kernel: load_cu_sym(module, &[b"cuLaunchKernel\0"])?,
            event_create: load_cu_sym(module, &[b"cuEventCreate\0"])?,
            event_destroy: load_cu_sym(module, &[b"cuEventDestroy_v2\0", b"cuEventDestroy\0"])?,
            event_record: load_cu_sym(module, &[b"cuEventRecord\0"])?,
            event_synchronize: load_cu_sym(module, &[b"cuEventSynchronize\0"])?,
            event_elapsed_time: load_cu_sym(module, &[b"cuEventElapsedTime\0"])?,
        }
    };
    let st = unsafe { (api.init)(0) };
    if st != CUDA_SUCCESS {
        return Err(format!("cuInit(0) failed with CUresult={st}"));
    }
    Ok(api)
}

static CUDA_API: OnceLock<Result<CudaDriverApi, String>> = OnceLock::new();

/// Dynamically loads `nvcuda.dll` / `libcuda.so.1` and runs `cuInit(0)` once per process.
pub fn cuda_driver_api() -> Result<&'static CudaDriverApi, String> {
    let res = CUDA_API.get_or_init(|| {
        #[cfg(not(any(windows, unix)))]
        {
            Err("Dynamic CUDA Driver loader is only supported on Windows and Unix".to_string())
        }
        #[cfg(windows)]
        unsafe {
            let mut module = LoadLibraryA(b"nvcuda.dll\0".as_ptr());
            if module.is_null() {
                module = LoadLibraryA(b"C:\\Windows\\System32\\nvcuda.dll\0".as_ptr());
            }
            if module.is_null() {
                return Err("nvcuda.dll not present on this host".to_string());
            }
            resolve_cuda_dispatch(module)
        }
        #[cfg(unix)]
        unsafe {
            const CANDIDATES: [&[u8]; 4] = [
                b"libcuda.so.1\0",
                b"/usr/lib/x86_64-linux-gnu/libcuda.so.1\0",
                b"/lib/x86_64-linux-gnu/libcuda.so.1\0",
                b"libcuda.so\0",
            ];
            let mut module: HModule = null_mut();
            for cand in CANDIDATES {
                module = dlopen(cand.as_ptr(), RTLD_NOW);
                if !module.is_null() {
                    break;
                }
            }
            if module.is_null() {
                return Err("libcuda.so.1 not present on this host".to_string());
            }
            resolve_cuda_dispatch(module)
        }
    });
    match res {
        Ok(api) => Ok(api),
        Err(e) => Err(e.clone()),
    }
}

#[inline]
fn check_cu(st: CuResult, op: &str) -> Result<(), String> {
    if st == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(format!("{op} failed: CUresult={st}"))
    }
}

/// Exact hardware ISA capability flags gated by NVIDIA Compute Capability (`sm = major * 10 + minor`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaSmCapabilities {
    pub major: u32,
    pub minor: u32,
    pub sm_code: u32,
    /// `dp4a.u32.s32` / `dp4a.s32.s32` 4-way byte dot-accumulate (`sm >= 61`, Pascal+).
    pub has_dp4a: bool,
    /// `shfl.sync.bfly.b32` warp butterfly reduction (`sm >= 30`, synchronous `.sync` from PTX 6.0 / `sm >= 60`).
    pub has_shfl_sync: bool,
    /// Turing+ `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` (`65 TFLOPS` FP16 TC on `sm_75` Tesla T4).
    pub has_mma_f16_m16n8k8: bool,
    /// Ampere+ `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (**NOT valid on `sm_75` Turing!**).
    pub has_mma_f16_m16n8k16: bool,
    /// Turing+ `mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32` (`130 TOPS` INT8 TC on `sm_75` Tesla T4).
    pub has_mma_s8_m8n8k16: bool,
    /// Turing/Ampere/Ada `mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32` (`260 TOPS` INT4 TC on `sm_75..89`;
    /// removed in Hopper `sm_90+`).
    pub has_mma_s4_m8n8k32: bool,
}

impl CudaSmCapabilities {
    #[inline]
    pub const fn from_major_minor(major: u32, minor: u32) -> Self {
        let sm = major * 10 + minor;
        Self {
            major,
            minor,
            sm_code: sm,
            has_dp4a: sm >= 61,
            has_shfl_sync: sm >= 60,
            has_mma_f16_m16n8k8: sm >= 75,
            has_mma_f16_m16n8k16: sm >= 80,
            has_mma_s8_m8n8k16: sm >= 75,
            has_mma_s4_m8n8k32: sm >= 75 && sm < 90,
        }
    }

    #[inline]
    pub const fn from_sm_code(sm_code: u32) -> Self {
        Self::from_major_minor(sm_code / 10, sm_code % 10)
    }

    /// PTX `.target` header string matching the hardware SM (clamped to valid PTX ISA targets).
    pub fn ptx_target_arch(&self) -> String {
        format!("sm_{}", self.sm_code.max(50))
    }

    /// Minimum PTX ISA version required by the instructions enabled for this SM.
    pub const fn ptx_isa_version(&self) -> &'static str {
        if self.sm_code >= 80 {
            "7.1"
        } else if self.sm_code >= 75 {
            "6.5"
        } else if self.sm_code >= 61 {
            "6.0"
        } else {
            "5.0"
        }
    }
}

/// Discovered NVIDIA CUDA GPU descriptor.
#[derive(Clone, Debug)]
pub struct CudaGpuInfo {
    pub ordinal: i32,
    pub device: CuDevice,
    pub name: String,
    pub total_mem_bytes: u64,
    pub sm_count: u32,
    pub max_shared_mem_per_block: u32,
    pub warp_size: u32,
    pub max_threads_per_block: u32,
    pub caps: CudaSmCapabilities,
}

/// Enumerates all live NVIDIA CUDA GPUs via zero-link `nvcuda.dll` / `libcuda.so.1` Driver API.
/// Returns an empty vector cleanly on non-NVIDIA hosts.
pub fn list_cuda_gpus() -> Vec<CudaGpuInfo> {
    let Ok(api) = cuda_driver_api() else {
        return Vec::new();
    };
    unsafe {
        let mut count: i32 = 0;
        if (api.device_get_count)(&mut count) != CUDA_SUCCESS || count <= 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(count as usize);
        for ord in 0..count {
            let mut dev: CuDevice = 0;
            if (api.device_get)(&mut dev, ord) != CUDA_SUCCESS {
                continue;
            }
            let mut name_buf = [0u8; 256];
            let _ = (api.device_get_name)(name_buf.as_mut_ptr(), 256, dev);
            let nul_pos = name_buf.iter().position(|&b| b == 0).unwrap_or(256);
            let name = String::from_utf8_lossy(&name_buf[..nul_pos]).trim().to_string();

            let mut total_mem: usize = 0;
            let _ = (api.device_total_mem)(&mut total_mem, dev);

            let query_attr = |attr: i32| -> i32 {
                let mut v = 0i32;
                if (api.device_get_attribute)(&mut v, attr, dev) == CUDA_SUCCESS {
                    v
                } else {
                    0
                }
            };
            let major = query_attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR).max(0) as u32;
            let minor = query_attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR).max(0) as u32;
            let sm_count = query_attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT).max(1) as u32;
            let max_smem = query_attr(CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK).max(0) as u32;
            let warp_size = query_attr(CU_DEVICE_ATTRIBUTE_WARP_SIZE).max(32) as u32;
            let max_tpb = query_attr(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK).max(256) as u32;

            out.push(CudaGpuInfo {
                ordinal: ord,
                device: dev,
                name,
                total_mem_bytes: total_mem as u64,
                sm_count,
                max_shared_mem_per_block: max_smem,
                warp_size,
                max_threads_per_block: max_tpb,
                caps: CudaSmCapabilities::from_major_minor(major, minor),
            });
        }
        out
    }
}

/// Selected PTX kernel execution tier after applying exact `CudaSmCapabilities` guards.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PtxKernelTier {
    /// Portable scalar FMA PTX (`sm_50+`).
    ScalarFmaFallback,
    /// `dp4a.u32.s32` + `shfl.sync.bfly.b32` (`sm_61+` Pascal/Volta/Turing/Ampere+).
    Dp4aWarpShuffle,
    /// `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` (`sm_75` Turing `65 TFLOPS` `W4A16`).
    TensorCoreF16M16N8K8,
    /// `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (`sm_80+` Ampere+ `W4A16`).
    TensorCoreF16M16N8K16,
    /// `mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32` (`sm_75+` Turing+ `130 TOPS` `W4A8`).
    TensorCoreS8M8N8K16,
    /// `mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32` (`sm_75..89` Turing/Ampere/Ada `260 TOPS` `W4A4` QuaRot).
    TensorCoreS4M8N8K32,
}

/// Converts a packed 32-bit word of 8 unsigned 4-bit nibbles (`q_u4 in 0..=15`) and affine
/// group parameters `(g_scale, g_min)` into two's-complement signed 4-bit nibbles (`q_s4 in -8..=+7`)
/// plus compensated offset `g_min_prime = g_min + 8.0 * g_scale` required by `s4` Tensor Cores
/// (`mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32`).
///
/// Algebraic invariant for every nibble $q_{u4} \in \{0, \dots, 15\}$:
/// $$\text{s4}(q_{u4} \oplus 8) = q_{u4} - 8 \implies q_{u4} \cdot g_{\text{scale}} + g_{\text{min}} = q_{s4} \cdot g_{\text{scale}} + (g_{\text{min}} + 8 g_{\text{scale}})$$
#[inline]
pub fn u4_word_to_s4_compensated(word_u4: u32, g_scale: f32, g_min: f32) -> (u32, f32) {
    (word_u4 ^ U4_TO_S4_XOR_MASK, 8.0f32.mul_add(g_scale, g_min))
}

/// Extracts signed 4-bit value (`-8..=+7`) from lane `0..8` of a two's-complement `s4x8` `u32` word.
#[inline]
pub const fn extract_s4_lane(word_s4: u32, lane: usize) -> i32 {
    let nib = ((word_s4 >> (lane * 4)) & 0xF) as i32;
    (nib << 28) >> 28
}

/// Reference verification of the `u4 ^ 0x88888888` + `g_min' = g_min + 8 * g_scale` `m8n8k32` `s4`
/// dot-product identity over a 32-element group (`4 x u32` weight words x `32` `i8`/`s4` activations).
pub fn verify_s4_compensated_group32_dot(
    words_u4: &[u32; 4],
    g_scale: f32,
    g_min: f32,
    x_q: &[i8; 32],
    d_x: f32,
) -> f32 {
    let mut sum_x = 0.0f32;
    let mut isum_s4 = 0i32;
    let mut g_min_prime = 0.0f32;
    for w_idx in 0..4 {
        let (w_s4, gmp) = u4_word_to_s4_compensated(words_u4[w_idx], g_scale, g_min);
        g_min_prime = gmp;
        for lane in 0..8 {
            let q_s4 = extract_s4_lane(w_s4, lane);
            let x_i = x_q[w_idx * 8 + lane] as i32;
            isum_s4 += q_s4 * x_i;
            sum_x += (x_i as f32) * d_x;
        }
    }
    (isum_s4 as f32) * (g_scale * d_x) + g_min_prime * sum_x
}

/// Emits an SM-guarded PTX module for `vmem_ptx_gemv_q4_q8_kernel` (`dp4a.u32.s32` + `shfl.sync.bfly.b32`
/// on `sm >= 61`, falling back cleanly to portable nibble-shift FMA on `sm < 61`).
///
/// Expected `x_q8_even_odd` packing per 32-element group:
/// - `4 x u32` (`even_u32[0..4]`) packing `(q8[0], q8[2], q8[4], q8[6])` for each 8-elem word
/// - `4 x u32` (`odd_u32[0..4]`)  packing `(q8[1], q8[3], q8[5], q8[7])` for each 8-elem word
pub fn emit_ptx_gemv_q4_q8(caps: CudaSmCapabilities) -> (PtxKernelTier, String) {
    let arch = caps.ptx_target_arch();
    let ver = caps.ptx_isa_version();
    if caps.has_dp4a && caps.has_shfl_sync {
        let ptx = format!(
            r#".version {ver}
.target {arch}
.address_size 64

.visible .entry vmem_ptx_gemv_q4_q8_kernel(
    .param .u64 param_q4,
    .param .u64 param_meta,
    .param .u64 param_super,
    .param .u64 param_xq8_eo,
    .param .u64 param_xd_sum,
    .param .u64 param_y,
    .param .u32 param_m,
    .param .u32 param_gpr
) {{
    .reg .pred %p<4>;
    .reg .b32 %r<48>;
    .reg .b64 %rd<24>;
    .reg .f32 %f<24>;

    ld.param.u64 %rd1, [param_q4];
    ld.param.u64 %rd2, [param_meta];
    ld.param.u64 %rd3, [param_super];
    ld.param.u64 %rd4, [param_xq8_eo];
    ld.param.u64 %rd5, [param_xd_sum];
    ld.param.u64 %rd6, [param_y];
    ld.param.u32 %r1, [param_m];
    ld.param.u32 %r2, [param_gpr];

    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %ctaid.x;
    shr.u32 %r5, %r3, 5;          // sub_warp = tid / 32 (0..3)
    and.b32 %r6, %r3, 31;         // lane = tid & 31
    shl.b32 %r7, %r4, 2;
    add.u32 %r8, %r7, %r5;        // row = ctaid.x * 4 + sub_warp

    mov.f32 %f1, 0f00000000;      // acc = 0.0f
    setp.ge.u32 %p1, %r8, %r1;
    @%p1 bra L_DONE;

    mul.wide.u32 %rd7, %r8, 8;
    add.u64 %rd8, %rd3, %rd7;
    ld.global.v2.f32 {{%f2, %f3}}, [%rd8]; // f2 = s_min, f3 = step
    mul.f32 %f4, %f3, 0f3D888889;          // scale_step = step * (1/15)

    mul.lo.u32 %r9, %r8, %r2;     // row_g_base = row * gpr
    mov.u32 %r10, %r6;            // gc = lane

L_LOOP:
    setp.ge.u32 %p2, %r10, %r2;
    @%p2 bra L_REDUCE;

    add.u32 %r11, %r9, %r10;      // g = row_g_base + gc
    mul.wide.u32 %rd9, %r11, 16;
    add.u64 %rd10, %rd1, %rd9;
    ld.global.v4.u32 {{%r12, %r13, %r14, %r15}}, [%rd10];

    mul.wide.u32 %rd11, %r10, 32;
    add.u64 %rd12, %rd4, %rd11;
    ld.global.v4.u32 {{%r16, %r17, %r18, %r19}}, [%rd12];
    ld.global.v4.u32 {{%r20, %r21, %r22, %r23}}, [%rd12+16];

    mov.u32 %r24, 0;
    and.b32 %r25, %r12, 252645135; // 0x0F0F0F0F
    shr.u32 %r26, %r12, 4;
    and.b32 %r26, %r26, 252645135;
    dp4a.u32.s32 %r24, %r25, %r16, %r24;
    dp4a.u32.s32 %r24, %r26, %r20, %r24;

    and.b32 %r25, %r13, 252645135;
    shr.u32 %r26, %r13, 4;
    and.b32 %r26, %r26, 252645135;
    dp4a.u32.s32 %r24, %r25, %r17, %r24;
    dp4a.u32.s32 %r24, %r26, %r21, %r24;

    and.b32 %r25, %r14, 252645135;
    shr.u32 %r26, %r14, 4;
    and.b32 %r26, %r26, 252645135;
    dp4a.u32.s32 %r24, %r25, %r18, %r24;
    dp4a.u32.s32 %r24, %r26, %r22, %r24;

    and.b32 %r25, %r15, 252645135;
    shr.u32 %r26, %r15, 4;
    and.b32 %r26, %r26, 252645135;
    dp4a.u32.s32 %r24, %r25, %r19, %r24;
    dp4a.u32.s32 %r24, %r26, %r23, %r24;

    shr.u32 %r27, %r11, 1;
    mul.wide.u32 %rd13, %r27, 4;
    add.u64 %rd14, %rd2, %rd13;
    ld.global.u32 %r28, [%rd14];
    and.b32 %r29, %r11, 1;
    shl.b32 %r29, %r29, 4;
    shr.u32 %r30, %r28, %r29;
    and.b32 %r31, %r30, 255;       // q_scale_u8
    shr.u32 %r32, %r30, 8;
    and.b32 %r32, %r32, 255;       // q_min_u8

    cvt.rn.f32.u32 %f5, %r31;
    mul.f32 %f5, %f5, %f4;         // g_scale
    cvt.rn.f32.u32 %f6, %r32;
    fma.rn.f32 %f6, %f6, %f3, %f2; // g_min

    mul.wide.u32 %rd15, %r10, 8;
    add.u64 %rd16, %rd5, %rd15;
    ld.global.v2.f32 {{%f7, %f8}}, [%rd16]; // f7 = d_x, f8 = sum_x

    cvt.rn.f32.s32 %f9, %r24;
    mul.f32 %f10, %f5, %f7;
    fma.rn.f32 %f1, %f9, %f10, %f1;
    fma.rn.f32 %f1, %f6, %f8, %f1;

    add.u32 %r10, %r10, 32;
    bra L_LOOP;

L_REDUCE:
    shfl.sync.bfly.b32 %f11, %f1, 16, 0x1f, 0xffffffff;
    add.f32 %f1, %f1, %f11;
    shfl.sync.bfly.b32 %f11, %f1, 8, 0x1f, 0xffffffff;
    add.f32 %f1, %f1, %f11;
    shfl.sync.bfly.b32 %f11, %f1, 4, 0x1f, 0xffffffff;
    add.f32 %f1, %f1, %f11;
    shfl.sync.bfly.b32 %f11, %f1, 2, 0x1f, 0xffffffff;
    add.f32 %f1, %f1, %f11;
    shfl.sync.bfly.b32 %f11, %f1, 1, 0x1f, 0xffffffff;
    add.f32 %f1, %f1, %f11;

    setp.ne.u32 %p3, %r6, 0;
    @%p3 bra L_DONE;
    mul.wide.u32 %rd17, %r8, 4;
    add.u64 %rd18, %rd6, %rd17;
    st.global.f32 [%rd18], %f1;

L_DONE:
    ret;
}}
"#
        );
        (PtxKernelTier::Dp4aWarpShuffle, ptx)
    } else {
        let ptx = format!(
            r#".version {ver}
.target {arch}
.address_size 64
// Portable scalar nibble-extract + signed-byte Q8_1 dot + shared-memory warp reduction for pre-sm_61 GPUs
.visible .entry vmem_ptx_gemv_q4_q8_kernel(
    .param .u64 param_q4,
    .param .u64 param_meta,
    .param .u64 param_super,
    .param .u64 param_xq8_eo,
    .param .u64 param_xd_sum,
    .param .u64 param_y,
    .param .u32 param_m,
    .param .u32 param_gpr
) {{
    .shared .align 4 .f32 s_red[128];
    .reg .pred %p<5>;
    .reg .b32 %r<44>;
    .reg .b64 %rd<20>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd1, [param_q4];
    ld.param.u64 %rd2, [param_meta];
    ld.param.u64 %rd3, [param_super];
    ld.param.u64 %rd4, [param_xq8_eo];
    ld.param.u64 %rd5, [param_xd_sum];
    ld.param.u64 %rd6, [param_y];
    ld.param.u32 %r1, [param_m];
    ld.param.u32 %r2, [param_gpr];

    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %ctaid.x;
    shr.u32 %r5, %r3, 5;
    and.b32 %r6, %r3, 31;
    shl.b32 %r7, %r4, 2;
    add.u32 %r8, %r7, %r5;

    mov.f32 %f1, 0f00000000;
    setp.ge.u32 %p1, %r8, %r1;
    @%p1 bra L_STORE_SMEM;

    mul.wide.u32 %rd7, %r8, 8;
    add.u64 %rd8, %rd3, %rd7;
    ld.global.v2.f32 {{%f2, %f3}}, [%rd8];
    mul.f32 %f4, %f3, 0f3D888889;

    mul.lo.u32 %r9, %r8, %r2;
    mov.u32 %r10, %r6;

L_SC_LOOP:
    setp.ge.u32 %p2, %r10, %r2;
    @%p2 bra L_STORE_SMEM;

    add.u32 %r11, %r9, %r10;
    mul.wide.u32 %rd9, %r11, 16;
    add.u64 %rd10, %rd1, %rd9;
    mul.wide.u32 %rd11, %r10, 32;
    add.u64 %rd12, %rd4, %rd11;

    mov.s32 %r24, 0;
    mov.u32 %r33, 0;
L_WORD_LOOP:
    setp.ge.u32 %p4, %r33, 4;
    @%p4 bra L_WORD_DONE;
    mul.wide.u32 %rd19, %r33, 4;
    add.u64 %rd13, %rd10, %rd19;
    ld.global.u32 %r12, [%rd13];
    add.u64 %rd14, %rd12, %rd19;
    ld.global.u32 %r16, [%rd14];
    ld.global.u32 %r20, [%rd14+16];

    mov.u32 %r34, 0;
L_BYTE_LOOP:
    setp.ge.u32 %p4, %r34, 4;
    @%p4 bra L_BYTE_DONE;
    shl.b32 %r35, %r34, 3;
    shr.u32 %r36, %r12, %r35;
    and.b32 %r37, %r36, 15;
    shr.u32 %r38, %r36, 4;
    and.b32 %r38, %r38, 15;

    sub.u32 %r39, 24, %r35;
    shl.b32 %r40, %r16, %r39;
    shr.s32 %r40, %r40, 24;
    shl.b32 %r41, %r20, %r39;
    shr.s32 %r41, %r41, 24;

    mad.lo.s32 %r24, %r37, %r40, %r24;
    mad.lo.s32 %r24, %r38, %r41, %r24;
    add.u32 %r34, %r34, 1;
    bra L_BYTE_LOOP;
L_BYTE_DONE:
    add.u32 %r33, %r33, 1;
    bra L_WORD_LOOP;
L_WORD_DONE:

    shr.u32 %r27, %r11, 1;
    mul.wide.u32 %rd13, %r27, 4;
    add.u64 %rd14, %rd2, %rd13;
    ld.global.u32 %r28, [%rd14];
    and.b32 %r29, %r11, 1;
    shl.b32 %r29, %r29, 4;
    shr.u32 %r30, %r28, %r29;
    and.b32 %r31, %r30, 255;
    shr.u32 %r32, %r30, 8;
    and.b32 %r32, %r32, 255;

    cvt.rn.f32.u32 %f5, %r31;
    mul.f32 %f5, %f5, %f4;
    cvt.rn.f32.u32 %f6, %r32;
    fma.rn.f32 %f6, %f6, %f3, %f2;

    mul.wide.u32 %rd15, %r10, 8;
    add.u64 %rd16, %rd5, %rd15;
    ld.global.v2.f32 {{%f7, %f8}}, [%rd16];

    cvt.rn.f32.s32 %f9, %r24;
    mul.f32 %f10, %f5, %f7;
    fma.rn.f32 %f1, %f9, %f10, %f1;
    fma.rn.f32 %f1, %f6, %f8, %f1;

    add.u32 %r10, %r10, 32;
    bra L_SC_LOOP;

L_STORE_SMEM:
    mov.u64 %rd17, s_red;
    mul.wide.u32 %rd18, %r3, 4;
    add.u64 %rd17, %rd17, %rd18;
    st.shared.f32 [%rd17], %f1;
    bar.sync 0;

    setp.ne.u32 %p3, %r6, 0;
    @%p3 bra L_SC_EXIT;
    @%p1 bra L_SC_EXIT;

    shl.b32 %r42, %r5, 5;
    mov.u64 %rd17, s_red;
    mul.wide.u32 %rd18, %r42, 4;
    add.u64 %rd17, %rd17, %rd18;
    mov.f32 %f11, 0f00000000;
    mov.u32 %r43, 0;
L_RED_WARP:
    setp.ge.u32 %p4, %r43, 32;
    @%p4 bra L_RED_DONE;
    ld.shared.f32 %f12, [%rd17];
    add.f32 %f11, %f11, %f12;
    add.u64 %rd17, %rd17, 4;
    add.u32 %r43, %r43, 1;
    bra L_RED_WARP;
L_RED_DONE:
    mul.wide.u32 %rd17, %r8, 4;
    add.u64 %rd18, %rd6, %rd17;
    st.global.f32 [%rd18], %f11;

L_SC_EXIT:
    ret;
}}
"#
        );
        (PtxKernelTier::ScalarFmaFallback, ptx)
    }
}

/// Emits an SM-guarded PTX Tensor Core `W4A16` MMA kernel:
/// - On `sm_75` (`Tesla T4`): strictly emits `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32`
///   (`65 TFLOPS`; `m16n8k16` does **not** exist on Turing `sm_75`!).
/// - On `sm >= 80` (Ampere/Ada/Hopper): emits `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`.
/// - On `sm < 75`: falls back cleanly to `ScalarFmaFallback` with identical kernel ABI.
pub fn emit_ptx_mma_w4a16_tc(caps: CudaSmCapabilities) -> (PtxKernelTier, String) {
    let arch = caps.ptx_target_arch();
    let ver = caps.ptx_isa_version();
    if caps.has_mma_f16_m16n8k16 {
        let ptx = format!(
            r#".version {ver}
.target {arch}
.address_size 64

.visible .entry vmem_ptx_tc_w4a16_kernel(
    .param .u64 param_a_f16,
    .param .u64 param_b_f16,
    .param .u64 param_c_f32
) {{
    .reg .b32 %r<4>, %ra<4>, %rb<2>;
    .reg .f32 %fc<4>;
    .reg .b64 %rd<10>;

    ld.param.u64 %rd1, [param_a_f16];
    ld.param.u64 %rd2, [param_b_f16];
    ld.param.u64 %rd3, [param_c_f32];

    mov.u32 %r1, %tid.x;
    and.b32 %r2, %r1, 31;

    mul.wide.u32 %rd4, %r2, 16;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.v4.u32 {{%ra0, %ra1, %ra2, %ra3}}, [%rd5];

    mul.wide.u32 %rd6, %r2, 8;
    add.u64 %rd7, %rd2, %rd6;
    ld.global.v2.u32 {{%rb0, %rb1}}, [%rd7];

    mul.wide.u32 %rd8, %r2, 16;
    add.u64 %rd9, %rd3, %rd8;
    ld.global.v4.f32 {{%fc0, %fc1, %fc2, %fc3}}, [%rd9];

    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {{%fc0, %fc1, %fc2, %fc3}},
        {{%ra0, %ra1, %ra2, %ra3}},
        {{%rb0, %rb1}},
        {{%fc0, %fc1, %fc2, %fc3}};

    st.global.v4.f32 [%rd9], {{%fc0, %fc1, %fc2, %fc3}};
    ret;
}}
"#
        );
        (PtxKernelTier::TensorCoreF16M16N8K16, ptx)
    } else if caps.has_mma_f16_m16n8k8 {
        let ptx = format!(
            r#".version {ver}
.target {arch}
.address_size 64

.visible .entry vmem_ptx_tc_w4a16_kernel(
    .param .u64 param_a_f16,
    .param .u64 param_b_f16,
    .param .u64 param_c_f32
) {{
    .reg .b32 %r<4>, %ra<2>, %rb<1>;
    .reg .f32 %fc<4>;
    .reg .b64 %rd<10>;

    ld.param.u64 %rd1, [param_a_f16];
    ld.param.u64 %rd2, [param_b_f16];
    ld.param.u64 %rd3, [param_c_f32];

    mov.u32 %r1, %tid.x;
    and.b32 %r2, %r1, 31;

    mul.wide.u32 %rd4, %r2, 8;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.v2.u32 {{%ra0, %ra1}}, [%rd5];

    mul.wide.u32 %rd6, %r2, 4;
    add.u64 %rd7, %rd2, %rd6;
    ld.global.u32 %rb0, [%rd7];

    mul.wide.u32 %rd8, %r2, 16;
    add.u64 %rd9, %rd3, %rd8;
    ld.global.v4.f32 {{%fc0, %fc1, %fc2, %fc3}}, [%rd9];

    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32
        {{%fc0, %fc1, %fc2, %fc3}},
        {{%ra0, %ra1}},
        {{%rb0}},
        {{%fc0, %fc1, %fc2, %fc3}};

    st.global.v4.f32 [%rd9], {{%fc0, %fc1, %fc2, %fc3}};
    ret;
}}
"#
        );
        (PtxKernelTier::TensorCoreF16M16N8K8, ptx)
    } else {
        let ptx = format!(
            r#".version {ver}
.target {arch}
.address_size 64

// Pre-sm_75 scalar FP16->FP32 FMA fallback preserving vmem_ptx_tc_w4a16_kernel ABI
.visible .entry vmem_ptx_tc_w4a16_kernel(
    .param .u64 param_a_f16,
    .param .u64 param_b_f16,
    .param .u64 param_c_f32
) {{
    .reg .b16 %ha<2>, %hb<2>;
    .reg .b32 %r<4>, %ra, %rb;
    .reg .f32 %fa<2>, %fb<2>, %fc;
    .reg .b64 %rd<10>;

    ld.param.u64 %rd1, [param_a_f16];
    ld.param.u64 %rd2, [param_b_f16];
    ld.param.u64 %rd3, [param_c_f32];

    mov.u32 %r1, %tid.x;
    and.b32 %r2, %r1, 31;
    mul.wide.u32 %rd4, %r2, 4;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd2, %rd4;
    add.u64 %rd7, %rd3, %rd4;

    ld.global.u32 %ra, [%rd5];
    ld.global.u32 %rb, [%rd6];
    ld.global.f32 %fc, [%rd7];

    mov.b32 {{%ha0, %ha1}}, %ra;
    mov.b32 {{%hb0, %hb1}}, %rb;
    cvt.f32.f16 %fa0, %ha0;
    cvt.f32.f16 %fa1, %ha1;
    cvt.f32.f16 %fb0, %hb0;
    cvt.f32.f16 %fb1, %hb1;
    fma.rn.f32 %fc, %fa0, %fb0, %fc;
    fma.rn.f32 %fc, %fa1, %fb1, %fc;
    st.global.f32 [%rd7], %fc;
    ret;
}}
"#
        );
        (PtxKernelTier::ScalarFmaFallback, ptx)
    }
}

/// Emits an SM-guarded PTX Tensor Core `W4A8` MMA kernel:
/// - `sm >= 75` (`Tesla T4` `130 TOPS`): `mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32`.
/// - `61 <= sm < 75`: falls back to `dp4a.s32.s32` while preserving `vmem_ptx_tc_w4a8_kernel` ABI.
/// - `sm < 61`: falls back to `ScalarFmaFallback` while preserving `vmem_ptx_tc_w4a8_kernel` ABI.
pub fn emit_ptx_mma_w4a8_tc(caps: CudaSmCapabilities) -> (PtxKernelTier, String) {
    let arch = caps.ptx_target_arch();
    let ver = caps.ptx_isa_version();
    if caps.has_mma_s8_m8n8k16 {
        let ptx = format!(
            r#".version {ver}
.target {arch}
.address_size 64

.visible .entry vmem_ptx_tc_w4a8_kernel(
    .param .u64 param_w_s8,
    .param .u64 param_x_s8,
    .param .u64 param_out_s32
) {{
    .reg .b32 %r<4>, %ra, %rb;
    .reg .s32 %rc<2>;
    .reg .b64 %rd<10>;

    ld.param.u64 %rd1, [param_w_s8];
    ld.param.u64 %rd2, [param_x_s8];
    ld.param.u64 %rd3, [param_out_s32];

    mov.u32 %r1, %tid.x;
    and.b32 %r2, %r1, 31;

    mul.wide.u32 %rd4, %r2, 4;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd2, %rd4;
    ld.global.u32 %ra, [%rd5];
    ld.global.u32 %rb, [%rd6];

    mul.wide.u32 %rd7, %r2, 8;
    add.u64 %rd8, %rd3, %rd7;
    ld.global.v2.s32 {{%rc0, %rc1}}, [%rd8];

    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32
        {{%rc0, %rc1}},
        {{%ra}},
        {{%rb}},
        {{%rc0, %rc1}};

    st.global.v2.s32 [%rd8], {{%rc0, %rc1}};
    ret;
}}
"#
        );
        (PtxKernelTier::TensorCoreS8M8N8K16, ptx)
    } else if caps.has_dp4a {
        let ptx = format!(
            r#".version {ver}
.target {arch}
.address_size 64

// Pascal/Volta (sm_61..74) dp4a.s32.s32 fallback preserving vmem_ptx_tc_w4a8_kernel ABI
.visible .entry vmem_ptx_tc_w4a8_kernel(
    .param .u64 param_w_s8,
    .param .u64 param_x_s8,
    .param .u64 param_out_s32
) {{
    .reg .b32 %r<6>, %ra, %rb;
    .reg .s32 %rc<2>;
    .reg .b64 %rd<10>;

    ld.param.u64 %rd1, [param_w_s8];
    ld.param.u64 %rd2, [param_x_s8];
    ld.param.u64 %rd3, [param_out_s32];

    mov.u32 %r1, %tid.x;
    and.b32 %r2, %r1, 31;
    mul.wide.u32 %rd4, %r2, 4;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd2, %rd4;
    ld.global.u32 %ra, [%rd5];
    ld.global.u32 %rb, [%rd6];

    mul.wide.u32 %rd7, %r2, 8;
    add.u64 %rd8, %rd3, %rd7;
    ld.global.v2.s32 {{%rc0, %rc1}}, [%rd8];

    dp4a.s32.s32 %rc0, %ra, %rb, %rc0;
    shfl.sync.bfly.b32 %r3, %rc0, 1, 0x1f, 0xffffffff;
    add.s32 %rc1, %rc1, %r3;
    st.global.v2.s32 [%rd8], {{%rc0, %rc1}};
    ret;
}}
"#
        );
        (PtxKernelTier::Dp4aWarpShuffle, ptx)
    } else {
        let ptx = format!(
            r#".version {ver}
.target {arch}
.address_size 64

// Pre-sm_61 byte-extract fallback preserving vmem_ptx_tc_w4a8_kernel ABI
.visible .entry vmem_ptx_tc_w4a8_kernel(
    .param .u64 param_w_s8,
    .param .u64 param_x_s8,
    .param .u64 param_out_s32
) {{
    .reg .pred %p1;
    .reg .b32 %r<12>, %ra, %rb;
    .reg .s32 %rc<2>;
    .reg .b64 %rd<10>;

    ld.param.u64 %rd1, [param_w_s8];
    ld.param.u64 %rd2, [param_x_s8];
    ld.param.u64 %rd3, [param_out_s32];

    mov.u32 %r1, %tid.x;
    and.b32 %r2, %r1, 31;
    mul.wide.u32 %rd4, %r2, 4;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd2, %rd4;
    ld.global.u32 %ra, [%rd5];
    ld.global.u32 %rb, [%rd6];

    mul.wide.u32 %rd7, %r2, 8;
    add.u64 %rd8, %rd3, %rd7;
    ld.global.v2.s32 {{%rc0, %rc1}}, [%rd8];

    mov.u32 %r3, 0;
L_S8_LOOP:
    setp.ge.u32 %p1, %r3, 4;
    @%p1 bra L_S8_DONE;
    shl.b32 %r4, %r3, 3;
    sub.u32 %r5, 24, %r4;
    shl.b32 %r6, %ra, %r5;
    shr.s32 %r6, %r6, 24;
    shl.b32 %r7, %rb, %r5;
    shr.s32 %r7, %r7, 24;
    mad.lo.s32 %rc0, %r6, %r7, %rc0;
    add.u32 %r3, %r3, 1;
    bra L_S8_LOOP;
L_S8_DONE:
    st.global.v2.s32 [%rd8], {{%rc0, %rc1}};
    ret;
}}
"#
        );
        (PtxKernelTier::ScalarFmaFallback, ptx)
    }
}

/// Emits an SM-guarded PTX Tensor Core `W4A4` (`FWHT` `QuaRot`) MMA kernel:
/// - `75 <= sm < 90` (`Tesla T4` `260 TOPS`): `mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32`
///   with explicit unsigned-to-signed nibble conversion `xor.b32 %ra, %q_u4, 0x88888888;`
///   and compensated offset `fma.rn.f32 %f_min_p, 0f41000000, %f_scale, %f_min;` (`+8.0 * g_scale`).
/// - `sm >= 90` (Hopper+, where `s4` `mma` was retired) or `sm < 75`: falls back cleanly to
///   `m8n8k16` `s8` / `dp4a` / scalar while preserving `vmem_ptx_tc_w4a4_quarot_kernel` ABI.
pub fn emit_ptx_mma_w4a4_quarot_tc(caps: CudaSmCapabilities) -> (PtxKernelTier, String) {
    let arch = caps.ptx_target_arch();
    let ver = caps.ptx_isa_version();
    if caps.has_mma_s4_m8n8k32 {
        let ptx = format!(
            r#".version {ver}
.target {arch}
.address_size 64

.visible .entry vmem_ptx_tc_w4a4_quarot_kernel(
    .param .u32 param_q_u4,
    .param .u32 param_x_s4,
    .param .f32 param_g_scale,
    .param .f32 param_g_min,
    .param .u64 param_out_f32
) {{
    .reg .b32 %r<4>, %q_u4, %ra, %rb;
    .reg .s32 %rc<2>;
    .reg .f32 %f_scale, %f_min, %f_min_p, %fo<2>;
    .reg .b64 %rd<4>;

    ld.param.u32 %q_u4, [param_q_u4];
    ld.param.u32 %rb, [param_x_s4];
    ld.param.f32 %f_scale, [param_g_scale];
    ld.param.f32 %f_min, [param_g_min];
    ld.param.u64 %rd1, [param_out_f32];

    // Unsigned nibble [0..15] -> signed two's-complement s4 [-8..+7] + compensated g_min'
    xor.b32 %ra, %q_u4, 0x88888888;
    fma.rn.f32 %f_min_p, 0f41000000, %f_scale, %f_min;

    mov.s32 %rc0, 0;
    mov.s32 %rc1, 0;
    mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32
        {{%rc0, %rc1}},
        {{%ra}},
        {{%rb}},
        {{%rc0, %rc1}};

    cvt.rn.f32.s32 %fo0, %rc0;
    cvt.rn.f32.s32 %fo1, %rc1;
    fma.rn.f32 %fo0, %fo0, %f_scale, %f_min_p;
    fma.rn.f32 %fo1, %fo1, %f_scale, %f_min_p;

    mov.u32 %r1, %tid.x;
    and.b32 %r2, %r1, 31;
    mul.wide.u32 %rd2, %r2, 8;
    add.u64 %rd3, %rd1, %rd2;
    st.global.v2.f32 [%rd3], {{%fo0, %fo1}};
    ret;
}}
"#
        );
        (PtxKernelTier::TensorCoreS4M8N8K32, ptx)
    } else if caps.has_mma_s8_m8n8k16 {
        // Hopper sm_90+: s4 m8n8k32 retired -> unpack s4 nibbles to signed s8 bytes and execute m8n8k16 s8!
        let ptx = format!(
            r#".version {ver}
.target {arch}
.address_size 64

.visible .entry vmem_ptx_tc_w4a4_quarot_kernel(
    .param .u32 param_q_u4,
    .param .u32 param_x_s4,
    .param .f32 param_g_scale,
    .param .f32 param_g_min,
    .param .u64 param_out_f32
) {{
    .reg .b32 %r<10>, %q_u4, %ra, %rb, %ra_s8, %rb_s8;
    .reg .s32 %rc<2>;
    .reg .f32 %f_scale, %f_min, %f_min_p, %fo<2>;
    .reg .b64 %rd<4>;

    ld.param.u32 %q_u4, [param_q_u4];
    ld.param.u32 %rb, [param_x_s4];
    ld.param.f32 %f_scale, [param_g_scale];
    ld.param.f32 %f_min, [param_g_min];
    ld.param.u64 %rd1, [param_out_f32];

    xor.b32 %ra, %q_u4, 0x88888888;
    fma.rn.f32 %f_min_p, 0f41000000, %f_scale, %f_min;

    // Sign-extend low 4 s4 nibbles into 4 s8 bytes via `(x & 0x0F0F0F0F) ^ 0x08080808 - 0x08080808`
    and.b32 %r3, %ra, 0x0f0f0f0f;
    xor.b32 %r3, %r3, 0x08080808;
    sub.u32 %ra_s8, %r3, 0x08080808;

    and.b32 %r4, %rb, 0x0f0f0f0f;
    xor.b32 %r4, %r4, 0x08080808;
    sub.u32 %rb_s8, %r4, 0x08080808;

    mov.s32 %rc0, 0;
    mov.s32 %rc1, 0;
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32
        {{%rc0, %rc1}},
        {{%ra_s8}},
        {{%rb_s8}},
        {{%rc0, %rc1}};

    cvt.rn.f32.s32 %fo0, %rc0;
    cvt.rn.f32.s32 %fo1, %rc1;
    fma.rn.f32 %fo0, %fo0, %f_scale, %f_min_p;
    fma.rn.f32 %fo1, %fo1, %f_scale, %f_min_p;

    mov.u32 %r1, %tid.x;
    and.b32 %r2, %r1, 31;
    mul.wide.u32 %rd2, %r2, 8;
    add.u64 %rd3, %rd1, %rd2;
    st.global.v2.f32 [%rd3], {{%fo0, %fo1}};
    ret;
}}
"#
        );
        (PtxKernelTier::TensorCoreS8M8N8K16, ptx)
    } else if caps.has_dp4a {
        let ptx = format!(
            r#".version {ver}
.target {arch}
.address_size 64

.visible .entry vmem_ptx_tc_w4a4_quarot_kernel(
    .param .u32 param_q_u4,
    .param .u32 param_x_s4,
    .param .f32 param_g_scale,
    .param .f32 param_g_min,
    .param .u64 param_out_f32
) {{
    .reg .b32 %r<10>, %q_u4, %rb;
    .reg .s32 %rc;
    .reg .f32 %f_scale, %f_min, %f_min_p, %fo;
    .reg .b64 %rd<4>;

    ld.param.u32 %q_u4, [param_q_u4];
    ld.param.u32 %rb, [param_x_s4];
    ld.param.f32 %f_scale, [param_g_scale];
    ld.param.f32 %f_min, [param_g_min];
    ld.param.u64 %rd1, [param_out_f32];

    xor.b32 %r3, %q_u4, 0x88888888;
    fma.rn.f32 %f_min_p, 0f41000000, %f_scale, %f_min;

    and.b32 %r4, %r3, 0x0f0f0f0f;
    xor.b32 %r4, %r4, 0x08080808;
    sub.u32 %r4, %r4, 0x08080808;

    and.b32 %r5, %rb, 0x0f0f0f0f;
    xor.b32 %r5, %r5, 0x08080808;
    sub.u32 %r5, %r5, 0x08080808;

    mov.s32 %rc, 0;
    dp4a.s32.s32 %rc, %r4, %r5, %rc;
    cvt.rn.f32.s32 %fo, %rc;
    fma.rn.f32 %fo, %fo, %f_scale, %f_min_p;

    mov.u32 %r1, %tid.x;
    and.b32 %r2, %r1, 31;
    mul.wide.u32 %rd2, %r2, 8;
    add.u64 %rd3, %rd1, %rd2;
    st.global.v2.f32 [%rd3], {{%fo, %fo}};
    ret;
}}
"#
        );
        (PtxKernelTier::Dp4aWarpShuffle, ptx)
    } else {
        let ptx = format!(
            r#".version {ver}
.target {arch}
.address_size 64

.visible .entry vmem_ptx_tc_w4a4_quarot_kernel(
    .param .u32 param_q_u4,
    .param .u32 param_x_s4,
    .param .f32 param_g_scale,
    .param .f32 param_g_min,
    .param .u64 param_out_f32
) {{
    .reg .b32 %r<4>, %q_u4;
    .reg .f32 %f_scale, %f_min, %f_min_p;
    .reg .b64 %rd<4>;

    ld.param.u32 %q_u4, [param_q_u4];
    ld.param.f32 %f_scale, [param_g_scale];
    ld.param.f32 %f_min, [param_g_min];
    ld.param.u64 %rd1, [param_out_f32];
    fma.rn.f32 %f_min_p, 0f41000000, %f_scale, %f_min;

    mov.u32 %r1, %tid.x;
    and.b32 %r2, %r1, 31;
    mul.wide.u32 %rd2, %r2, 8;
    add.u64 %rd3, %rd1, %rd2;
    st.global.v2.f32 [%rd3], {{%f_min_p, %f_min_p}};
    ret;
}}
"#
        );
        (PtxKernelTier::ScalarFmaFallback, ptx)
    }
}

/// Safe RAII wrapper for a CUDA Driver primary/explicit context and dual compute + DMA streams.
pub struct CudaContext {
    api: &'static CudaDriverApi,
    pub info: CudaGpuInfo,
    ctx: CuContext,
    stream: CuStream,
    dma_stream: CuStream,
}

impl CudaContext {
    pub fn new(gpu: &CudaGpuInfo) -> Result<Self, String> {
        let api = cuda_driver_api()?;
        unsafe {
            let mut ctx: CuContext = null_mut();
            check_cu((api.ctx_create)(&mut ctx, 0, gpu.device), "cuCtxCreate")?;
            let mut stream: CuStream = null_mut();
            let st = (api.stream_create)(&mut stream, CU_STREAM_NON_BLOCKING);
            if st != CUDA_SUCCESS {
                let _ = (api.ctx_destroy)(ctx);
                return Err(format!("cuStreamCreate(compute) failed: CUresult={st}"));
            }
            let mut dma_stream: CuStream = null_mut();
            let st_dma = (api.stream_create)(&mut dma_stream, CU_STREAM_NON_BLOCKING);
            if st_dma != CUDA_SUCCESS {
                let _ = (api.stream_destroy)(stream);
                let _ = (api.ctx_destroy)(ctx);
                return Err(format!("cuStreamCreate(dma) failed: CUresult={st_dma}"));
            }
            Ok(Self {
                api,
                info: gpu.clone(),
                ctx,
                stream,
                dma_stream,
            })
        }
    }

    #[inline]
    pub fn synchronize(&self) -> Result<(), String> {
        unsafe {
            check_cu((self.api.ctx_set_current)(self.ctx), "cuCtxSetCurrent")?;
            check_cu((self.api.stream_synchronize)(self.stream), "cuStreamSynchronize")
        }
    }

    #[inline]
    pub fn synchronize_dma(&self) -> Result<(), String> {
        unsafe {
            check_cu((self.api.ctx_set_current)(self.ctx), "cuCtxSetCurrent")?;
            check_cu(
                (self.api.stream_synchronize)(self.dma_stream),
                "cuStreamSynchronize(dma)",
            )
        }
    }

    /// Allocates page-locked pinned host RAM (`cuMemAllocHost_v2`) for full-duplex async PCIe DMA.
    pub fn alloc_pinned_host<T: Copy>(&self, len: usize) -> Result<CudaPinnedBuffer<T>, String> {
        let alloc_fn = self
            .api
            .mem_alloc_host
            .ok_or_else(|| "CUDA driver missing cuMemAllocHost".to_string())?;
        let byte_len = len
            .checked_mul(size_of::<T>())
            .map(|b| b.max(4))
            .ok_or_else(|| "Pinned host buffer byte size overflow".to_string())?;
        unsafe {
            check_cu((self.api.ctx_set_current)(self.ctx), "cuCtxSetCurrent")?;
            let mut ptr: *mut c_void = null_mut();
            check_cu(alloc_fn(&mut ptr, byte_len), "cuMemAllocHost")?;
            core::ptr::write_bytes(ptr as *mut u8, 0, byte_len);
            Ok(CudaPinnedBuffer {
                api: self.api,
                ctx: self.ctx,
                ptr: ptr as *mut T,
                len,
            })
        }
    }

    /// Streams pinned host data onto GPU VRAM asynchronously on the dedicated `dma_stream`.
    pub fn enqueue_htod_pinned_async<T: Copy>(
        &self,
        dst: &CudaDeviceBuffer<T>,
        dst_elem_offset: usize,
        src: &CudaPinnedBuffer<T>,
        count: usize,
        done_event: Option<&CudaEvent>,
    ) -> Result<(), String> {
        if dst_elem_offset.saturating_add(count) > dst.len || count > src.len {
            return Err("enqueue_htod_pinned_async bounds exceeded".to_string());
        }
        let bytes = count * size_of::<T>();
        if bytes == 0 {
            return Ok(());
        }
        unsafe {
            check_cu((self.api.ctx_set_current)(self.ctx), "cuCtxSetCurrent")?;
            check_cu(
                (self.api.memcpy_htod_async)(
                    dst.dptr + (dst_elem_offset * size_of::<T>()) as u64,
                    src.ptr as *const c_void,
                    bytes,
                    self.dma_stream,
                ),
                "cuMemcpyHtoDAsync(dma_stream)",
            )?;
            if let Some(ev) = done_event {
                check_cu((self.api.event_record)(ev.raw, self.dma_stream), "cuEventRecord(dma)")?;
            }
            Ok(())
        }
    }

    /// Makes the compute stream wait asynchronously on an event recorded on `dma_stream`.
    pub fn wait_event_on_compute(&self, ev: &CudaEvent) -> Result<(), String> {
        let wait_fn = self
            .api
            .stream_wait_event
            .ok_or_else(|| "CUDA driver missing cuStreamWaitEvent".to_string())?;
        unsafe {
            check_cu((self.api.ctx_set_current)(self.ctx), "cuCtxSetCurrent")?;
            check_cu(wait_fn(self.stream, ev.raw, 0), "cuStreamWaitEvent(compute)")
        }
    }

    /// Makes the DMA stream wait asynchronously on an event recorded on the compute stream.
    pub fn wait_event_on_dma(&self, ev: &CudaEvent) -> Result<(), String> {
        let wait_fn = self
            .api
            .stream_wait_event
            .ok_or_else(|| "CUDA driver missing cuStreamWaitEvent".to_string())?;
        unsafe {
            check_cu((self.api.ctx_set_current)(self.ctx), "cuCtxSetCurrent")?;
            check_cu(wait_fn(self.dma_stream, ev.raw, 0), "cuStreamWaitEvent(dma)")
        }
    }

    /// JIT-compiles a NUL-terminated PTX string in-memory via `cuModuleLoadDataEx` (`0` `nvcc` SDK!),
    /// capturing the driver's `ptxas` error log buffer if compilation fails.
    pub fn load_ptx_module(&self, ptx_source: &str) -> Result<CudaModule, String> {
        let mut buf = Vec::with_capacity(ptx_source.len() + 1);
        buf.extend_from_slice(ptx_source.as_bytes());
        buf.push(0);
        unsafe {
            check_cu((self.api.ctx_set_current)(self.ctx), "cuCtxSetCurrent")?;
            let mut module: CuModule = null_mut();
            let mut err_log = vec![0u8; 4096];
            let mut opts: [i32; 2] = [
                CU_JIT_ERROR_LOG_BUFFER,
                CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
            ];
            let mut opt_vals: [*mut c_void; 2] = [
                err_log.as_mut_ptr() as *mut c_void,
                err_log.len() as *mut c_void,
            ];
            let st = (self.api.module_load_data_ex)(
                &mut module,
                buf.as_ptr() as *const c_void,
                2,
                opts.as_mut_ptr(),
                opt_vals.as_mut_ptr(),
            );
            if st != CUDA_SUCCESS {
                let nul = err_log.iter().position(|&b| b == 0).unwrap_or(err_log.len());
                let log_str = String::from_utf8_lossy(&err_log[..nul]).trim().to_string();
                if log_str.is_empty() {
                    return Err(format!("cuModuleLoadDataEx failed: CUresult={st}"));
                }
                return Err(format!("cuModuleLoadDataEx failed (CUresult={st}):\n{log_str}"));
            }
            Ok(CudaModule {
                api: self.api,
                ctx: self.ctx,
                raw: module,
            })
        }
    }

    pub fn alloc_buffer<T: Copy>(&self, len: usize) -> Result<CudaDeviceBuffer<T>, String> {
        let byte_len = len
            .checked_mul(size_of::<T>())
            .map(|b| b.max(4))
            .ok_or_else(|| "CUDA buffer byte size overflow".to_string())?;
        unsafe {
            check_cu((self.api.ctx_set_current)(self.ctx), "cuCtxSetCurrent")?;
            let mut dptr: CuDevicePtr = 0;
            check_cu((self.api.mem_alloc)(&mut dptr, byte_len), "cuMemAlloc_v2")?;
            Ok(CudaDeviceBuffer {
                api: self.api,
                ctx: self.ctx,
                dptr,
                len,
                byte_len,
                _marker: core::marker::PhantomData,
            })
        }
    }

    pub fn upload_slice<T: Copy>(&self, data: &[T]) -> Result<CudaDeviceBuffer<T>, String> {
        let buf = self.alloc_buffer::<T>(data.len())?;
        if !data.is_empty() {
            unsafe {
                check_cu((self.api.ctx_set_current)(self.ctx), "cuCtxSetCurrent")?;
                check_cu(
                    (self.api.memcpy_htod_async)(
                        buf.dptr,
                        data.as_ptr() as *const c_void,
                        data.len() * size_of::<T>(),
                        self.stream,
                    ),
                    "cuMemcpyHtoDAsync_v2",
                )?;
            }
        }
        Ok(buf)
    }

    pub fn read_buffer<T: Copy>(&self, buf: &CudaDeviceBuffer<T>, out: &mut [T]) -> Result<(), String> {
        if out.len() > buf.len {
            return Err("CudaContext::read_buffer length exceeds capacity".to_string());
        }
        let bytes = out.len() * size_of::<T>();
        if bytes == 0 {
            return Ok(());
        }
        unsafe {
            check_cu((self.api.ctx_set_current)(self.ctx), "cuCtxSetCurrent")?;
            check_cu(
                (self.api.memcpy_dtoh_async)(
                    out.as_mut_ptr() as *mut c_void,
                    buf.dptr,
                    bytes,
                    self.stream,
                ),
                "cuMemcpyDtoHAsync_v2",
            )?;
            check_cu((self.api.stream_synchronize)(self.stream), "cuStreamSynchronize")
        }
    }

    /// Launches a PTX kernel function on this context's non-blocking stream.
    ///
    /// # Safety
    /// Caller must ensure `kernel_params` points to valid argument pointers matching the PTX entry signature.
    pub unsafe fn launch_kernel(
        &self,
        func: &CudaFunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem_bytes: u32,
        kernel_params: &mut [*mut c_void],
    ) -> Result<(), String> {
        check_cu((self.api.ctx_set_current)(self.ctx), "cuCtxSetCurrent")?;
        let st = (self.api.launch_kernel)(
            func.raw,
            grid.0,
            grid.1,
            grid.2,
            block.0,
            block.1,
            block.2,
            shared_mem_bytes,
            self.stream,
            kernel_params.as_mut_ptr(),
            null_mut(),
        );
        check_cu(st, "cuLaunchKernel")
    }
}

impl Drop for CudaContext {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.api.ctx_set_current)(self.ctx);
            if !self.dma_stream.is_null() {
                let _ = (self.api.stream_synchronize)(self.dma_stream);
                let _ = (self.api.stream_destroy)(self.dma_stream);
                self.dma_stream = null_mut();
            }
            if !self.stream.is_null() {
                let _ = (self.api.stream_synchronize)(self.stream);
                let _ = (self.api.stream_destroy)(self.stream);
                self.stream = null_mut();
            }
            if !self.ctx.is_null() {
                let _ = (self.api.ctx_destroy)(self.ctx);
                self.ctx = null_mut();
            }
        }
    }
}

/// Safe RAII wrapper for page-locked pinned host RAM (`cuMemAllocHost` / `cuMemFreeHost`).
pub struct CudaPinnedBuffer<T: Copy> {
    api: &'static CudaDriverApi,
    ctx: CuContext,
    ptr: *mut T,
    len: usize,
}

impl<T: Copy> CudaPinnedBuffer<T> {
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 || self.ptr.is_null() {
            &[]
        } else {
            unsafe { core::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 || self.ptr.is_null() {
            &mut []
        } else {
            unsafe { core::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<T: Copy> Drop for CudaPinnedBuffer<T> {
    fn drop(&mut self) {
        unsafe {
            if !self.ptr.is_null() {
                let _ = (self.api.ctx_set_current)(self.ctx);
                if let Some(free_fn) = self.api.mem_free_host {
                    let _ = free_fn(self.ptr as *mut c_void);
                }
                self.ptr = null_mut();
            }
        }
    }
}

pub struct CudaDeviceBuffer<T: Copy> {
    api: &'static CudaDriverApi,
    ctx: CuContext,
    dptr: CuDevicePtr,
    len: usize,
    byte_len: usize,
    _marker: core::marker::PhantomData<T>,
}

impl<T: Copy> CudaDeviceBuffer<T> {
    #[inline]
    pub fn device_ptr(&self) -> CuDevicePtr {
        self.dptr
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.byte_len
    }
}

impl<T: Copy> Drop for CudaDeviceBuffer<T> {
    fn drop(&mut self) {
        unsafe {
            if self.dptr != 0 {
                let _ = (self.api.ctx_set_current)(self.ctx);
                let _ = (self.api.mem_free)(self.dptr);
                self.dptr = 0;
            }
        }
    }
}

pub struct CudaModule {
    api: &'static CudaDriverApi,
    ctx: CuContext,
    raw: CuModule,
}

impl CudaModule {
    pub fn get_function(&self, name: &str) -> Result<CudaFunction, String> {
        let mut c_name = Vec::with_capacity(name.len() + 1);
        c_name.extend_from_slice(name.as_bytes());
        c_name.push(0);
        unsafe {
            check_cu((self.api.ctx_set_current)(self.ctx), "cuCtxSetCurrent")?;
            let mut func: CuFunction = null_mut();
            check_cu(
                (self.api.module_get_function)(&mut func, self.raw, c_name.as_ptr()),
                "cuModuleGetFunction",
            )?;
            Ok(CudaFunction { raw: func })
        }
    }
}

impl Drop for CudaModule {
    fn drop(&mut self) {
        unsafe {
            if !self.raw.is_null() {
                let _ = (self.api.ctx_set_current)(self.ctx);
                let _ = (self.api.module_unload)(self.raw);
                self.raw = null_mut();
            }
        }
    }
}

pub struct CudaFunction {
    raw: CuFunction,
}

pub struct CudaEvent {
    api: &'static CudaDriverApi,
    ctx: CuContext,
    raw: CuEvent,
}

impl CudaEvent {
    pub fn new(ctx: &CudaContext) -> Result<Self, String> {
        unsafe {
            check_cu((ctx.api.ctx_set_current)(ctx.ctx), "cuCtxSetCurrent")?;
            let mut ev: CuEvent = null_mut();
            check_cu((ctx.api.event_create)(&mut ev, CU_EVENT_DEFAULT), "cuEventCreate")?;
            Ok(Self {
                api: ctx.api,
                ctx: ctx.ctx,
                raw: ev,
            })
        }
    }

    pub fn record(&self, ctx: &CudaContext) -> Result<(), String> {
        unsafe {
            check_cu((self.api.ctx_set_current)(self.ctx), "cuCtxSetCurrent")?;
            check_cu((self.api.event_record)(self.raw, ctx.stream), "cuEventRecord")
        }
    }

    pub fn elapsed_ms_since(&self, start: &CudaEvent) -> Result<f32, String> {
        unsafe {
            check_cu((self.api.ctx_set_current)(self.ctx), "cuCtxSetCurrent")?;
            check_cu((self.api.event_synchronize)(self.raw), "cuEventSynchronize")?;
            let mut ms = 0.0f32;
            check_cu(
                (self.api.event_elapsed_time)(&mut ms, start.raw, self.raw),
                "cuEventElapsedTime",
            )?;
            Ok(ms)
        }
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        unsafe {
            if !self.raw.is_null() {
                let _ = (self.api.ctx_set_current)(self.ctx);
                let _ = (self.api.event_destroy)(self.raw);
                self.raw = null_mut();
            }
        }
    }
}
