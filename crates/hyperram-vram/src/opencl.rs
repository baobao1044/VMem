// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Dynamic Zero-Link `OpenCL.dll` / `libOpenCL.so.1` Runtime FFI & Safe RAII Wrappers (OpenCL 1.2–3.0).
//!
//! v5 Silicon-Ceiling Upgrades:
//! - Hardware-first APU / UMA classification (`CL_DEVICE_HOST_UNIFIED_MEMORY == CL_TRUE` takes
//!   strict priority before `"radeon"` substring matching).
//! - Split non-profiling fast production command queue (`properties = 0`, zero WDDM timestamp tax)
//!   vs on-demand profiled benchmark queue (`CL_QUEUE_PROFILING_ENABLE`) with automatic fence handoff.
//! - Vendor capability & SM probes (`-cl-nv-arch sm_xx`, `cl_intel_subgroups` + `cl_khr_fp16`,
//!   `cl_amd_media_ops2` `amd_bfe`, `OpenCL 3.0` SVM capability bitmask `0xB`).
//! - Zero-copy `OpenCL 3.0` Fine-Grain `ClSvmBuffer<T>` (`clSVMAlloc`) & `CL_MEM_ALLOC_HOST_PTR`
//!   map/unmap helpers for UMA (`Intel UHD 620`).
//! - Process-wide in-memory + on-disk binary shader caching (`clGetProgramInfo(CL_PROGRAM_BINARIES)`
//!   + `clCreateProgramWithBinary`).

use core::ffi::c_void;
use core::mem::{size_of, transmute_copy};
use core::ptr::{null, null_mut};
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

pub type ClPlatformId = *mut c_void;
pub type ClDeviceId = *mut c_void;
pub type ClContext = *mut c_void;
pub type ClCommandQueue = *mut c_void;
pub type ClMem = *mut c_void;
pub type ClProgram = *mut c_void;
pub type ClKernel = *mut c_void;
pub type ClEvent = *mut c_void;

type HModule = *mut c_void;

const _: () = assert!(size_of::<*const c_void>() == size_of::<extern "system" fn()>());

// OpenCL status & boolean constants
pub const CL_SUCCESS: i32 = 0;
pub const CL_FALSE: u32 = 0;
pub const CL_TRUE: u32 = 1;

// cl_platform_info
pub const CL_PLATFORM_VERSION: u32 = 0x0901;
pub const CL_PLATFORM_NAME: u32 = 0x0902;
pub const CL_PLATFORM_VENDOR: u32 = 0x0903;

// cl_device_type
pub const CL_DEVICE_TYPE_GPU: u64 = 1 << 2;

// cl_device_info
pub const CL_DEVICE_VENDOR_ID: u32 = 0x1001;
pub const CL_DEVICE_MAX_COMPUTE_UNITS: u32 = 0x1002;
pub const CL_DEVICE_MAX_WORK_GROUP_SIZE: u32 = 0x1004;
pub const CL_DEVICE_MAX_CLOCK_FREQUENCY: u32 = 0x100C;
pub const CL_DEVICE_MAX_MEM_ALLOC_SIZE: u32 = 0x1010;
pub const CL_DEVICE_GLOBAL_MEM_SIZE: u32 = 0x101F;
pub const CL_DEVICE_LOCAL_MEM_SIZE: u32 = 0x1023;
pub const CL_DEVICE_NAME: u32 = 0x102B;
pub const CL_DEVICE_VENDOR: u32 = 0x102C;
pub const CL_DRIVER_VERSION: u32 = 0x102D;
pub const CL_DEVICE_VERSION: u32 = 0x102F;
pub const CL_DEVICE_EXTENSIONS: u32 = 0x1030;
pub const CL_DEVICE_HOST_UNIFIED_MEMORY: u32 = 0x1035;
pub const CL_DEVICE_OPENCL_C_VERSION: u32 = 0x103D;
pub const CL_DEVICE_SVM_CAPABILITIES: u32 = 0x1053;

// Vendor cl_device_info extensions (NVIDIA / AMD)
pub const CL_DEVICE_COMPUTE_CAPABILITY_MAJOR_NV: u32 = 0x4000;
pub const CL_DEVICE_COMPUTE_CAPABILITY_MINOR_NV: u32 = 0x4001;
pub const CL_DEVICE_WARP_SIZE_NV: u32 = 0x4003;
pub const CL_DEVICE_BOARD_NAME_AMD: u32 = 0x4038;
pub const CL_DEVICE_WAVEFRONT_WIDTH_AMD: u32 = 0x4043;

// cl_device_svm_capabilities (OpenCL 2.0 / 3.0)
pub const CL_DEVICE_SVM_COARSE_GRAIN_BUFFER: u64 = 1 << 0; // 0x1
pub const CL_DEVICE_SVM_FINE_GRAIN_BUFFER: u64 = 1 << 1; // 0x2
pub const CL_DEVICE_SVM_FINE_GRAIN_SYSTEM: u64 = 1 << 2; // 0x4
pub const CL_DEVICE_SVM_ATOMICS: u64 = 1 << 3; // 0x8

// cl_context_properties
pub const CL_CONTEXT_PLATFORM: isize = 0x1084;

// cl_command_queue_properties
pub const CL_QUEUE_FAST_PRODUCTION: u64 = 0;
pub const CL_QUEUE_PROFILING_ENABLE: u64 = 1 << 1; // 2

// cl_mem_flags & cl_svm_mem_flags
pub const CL_MEM_READ_WRITE: u64 = 1 << 0;
pub const CL_MEM_WRITE_ONLY: u64 = 1 << 1;
pub const CL_MEM_READ_ONLY: u64 = 1 << 2;
pub const CL_MEM_USE_HOST_PTR: u64 = 1 << 3;
pub const CL_MEM_ALLOC_HOST_PTR: u64 = 1 << 4;
pub const CL_MEM_COPY_HOST_PTR: u64 = 1 << 5;
pub const CL_MEM_SVM_FINE_GRAIN_BUFFER: u64 = 1 << 10;
pub const CL_MEM_SVM_ATOMICS: u64 = 1 << 11;

// cl_map_flags
pub const CL_MAP_READ: u64 = 1 << 0;
pub const CL_MAP_WRITE: u64 = 1 << 1;
pub const CL_MAP_WRITE_INVALIDATE_REGION: u64 = 1 << 2;

// cl_program_info
pub const CL_PROGRAM_NUM_DEVICES: u32 = 0x1162;
pub const CL_PROGRAM_DEVICES: u32 = 0x1163;
pub const CL_PROGRAM_BINARY_SIZES: u32 = 0x1165;
pub const CL_PROGRAM_BINARIES: u32 = 0x1166;

// cl_program_build_info
pub const CL_PROGRAM_BUILD_LOG: u32 = 0x1183;

// cl_profiling_info
pub const CL_PROFILING_COMMAND_QUEUED: u32 = 0x1280;
pub const CL_PROFILING_COMMAND_SUBMIT: u32 = 0x1281;
pub const CL_PROFILING_COMMAND_START: u32 = 0x1282;
pub const CL_PROFILING_COMMAND_END: u32 = 0x1283;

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

type FnGetPlatformIDs = unsafe extern "system" fn(u32, *mut ClPlatformId, *mut u32) -> i32;
type FnGetPlatformInfo =
    unsafe extern "system" fn(ClPlatformId, u32, usize, *mut c_void, *mut usize) -> i32;
type FnGetDeviceIDs =
    unsafe extern "system" fn(ClPlatformId, u64, u32, *mut ClDeviceId, *mut u32) -> i32;
type FnGetDeviceInfo =
    unsafe extern "system" fn(ClDeviceId, u32, usize, *mut c_void, *mut usize) -> i32;
type FnCreateContext = unsafe extern "system" fn(
    *const isize,
    u32,
    *const ClDeviceId,
    Option<unsafe extern "system" fn(*const u8, *const c_void, usize, *mut c_void)>,
    *mut c_void,
    *mut i32,
) -> ClContext;
type FnReleaseContext = unsafe extern "system" fn(ClContext) -> i32;
type FnCreateCommandQueue =
    unsafe extern "system" fn(ClContext, ClDeviceId, u64, *mut i32) -> ClCommandQueue;
type FnReleaseCommandQueue = unsafe extern "system" fn(ClCommandQueue) -> i32;
type FnFinish = unsafe extern "system" fn(ClCommandQueue) -> i32;
type FnFlush = unsafe extern "system" fn(ClCommandQueue) -> i32;
type FnCreateBuffer =
    unsafe extern "system" fn(ClContext, u64, usize, *mut c_void, *mut i32) -> ClMem;
type FnReleaseMemObject = unsafe extern "system" fn(ClMem) -> i32;
type FnEnqueueWriteBuffer = unsafe extern "system" fn(
    ClCommandQueue,
    ClMem,
    u32,
    usize,
    usize,
    *const c_void,
    u32,
    *const ClEvent,
    *mut ClEvent,
) -> i32;
type FnEnqueueReadBuffer = unsafe extern "system" fn(
    ClCommandQueue,
    ClMem,
    u32,
    usize,
    usize,
    *mut c_void,
    u32,
    *const ClEvent,
    *mut ClEvent,
) -> i32;
type FnEnqueueMapBuffer = unsafe extern "system" fn(
    ClCommandQueue,
    ClMem,
    u32,
    u64,
    usize,
    usize,
    u32,
    *const ClEvent,
    *mut ClEvent,
    *mut i32,
) -> *mut c_void;
type FnEnqueueUnmapMemObject = unsafe extern "system" fn(
    ClCommandQueue,
    ClMem,
    *mut c_void,
    u32,
    *const ClEvent,
    *mut ClEvent,
) -> i32;
type FnCreateProgramWithSource = unsafe extern "system" fn(
    ClContext,
    u32,
    *const *const u8,
    *const usize,
    *mut i32,
) -> ClProgram;
type FnCreateProgramWithBinary = unsafe extern "system" fn(
    ClContext,
    u32,
    *const ClDeviceId,
    *const usize,
    *const *const u8,
    *mut i32,
    *mut i32,
) -> ClProgram;
type FnGetProgramInfo =
    unsafe extern "system" fn(ClProgram, u32, usize, *mut c_void, *mut usize) -> i32;
type FnBuildProgram = unsafe extern "system" fn(
    ClProgram,
    u32,
    *const ClDeviceId,
    *const u8,
    Option<unsafe extern "system" fn(ClProgram, *mut c_void)>,
    *mut c_void,
) -> i32;
type FnGetProgramBuildInfo =
    unsafe extern "system" fn(ClProgram, ClDeviceId, u32, usize, *mut c_void, *mut usize) -> i32;
type FnReleaseProgram = unsafe extern "system" fn(ClProgram) -> i32;
type FnCreateKernel = unsafe extern "system" fn(ClProgram, *const u8, *mut i32) -> ClKernel;
type FnSetKernelArg = unsafe extern "system" fn(ClKernel, u32, usize, *const c_void) -> i32;
type FnReleaseKernel = unsafe extern "system" fn(ClKernel) -> i32;
type FnEnqueueNDRangeKernel = unsafe extern "system" fn(
    ClCommandQueue,
    ClKernel,
    u32,
    *const usize,
    *const usize,
    *const usize,
    u32,
    *const ClEvent,
    *mut ClEvent,
) -> i32;
type FnWaitForEvents = unsafe extern "system" fn(u32, *const ClEvent) -> i32;
type FnGetEventProfilingInfo =
    unsafe extern "system" fn(ClEvent, u32, usize, *mut c_void, *mut usize) -> i32;
type FnReleaseEvent = unsafe extern "system" fn(ClEvent) -> i32;

// Optional OpenCL 2.0 / 3.0 SVM entry points
type FnSVMAlloc = unsafe extern "system" fn(ClContext, u64, usize, u32) -> *mut c_void;
type FnSVMFree = unsafe extern "system" fn(ClContext, *mut c_void);
type FnSetKernelArgSVMPointer = unsafe extern "system" fn(ClKernel, u32, *const c_void) -> i32;
type FnEnqueueSVMMap = unsafe extern "system" fn(
    ClCommandQueue,
    u32,
    u64,
    *mut c_void,
    usize,
    u32,
    *const ClEvent,
    *mut ClEvent,
) -> i32;
type FnEnqueueSVMUnmap = unsafe extern "system" fn(
    ClCommandQueue,
    *mut c_void,
    u32,
    *const ClEvent,
    *mut ClEvent,
) -> i32;

/// Dynamically resolved OpenCL 1.2 + optional OpenCL 2.0/3.0 SVM & binary-cache dispatch table.
pub struct OpenClApi {
    _module: usize,
    pub get_platform_ids: FnGetPlatformIDs,
    pub get_platform_info: FnGetPlatformInfo,
    pub get_device_ids: FnGetDeviceIDs,
    pub get_device_info: FnGetDeviceInfo,
    pub create_context: FnCreateContext,
    pub release_context: FnReleaseContext,
    pub create_command_queue: FnCreateCommandQueue,
    pub release_command_queue: FnReleaseCommandQueue,
    pub finish: FnFinish,
    pub flush: FnFlush,
    pub create_buffer: FnCreateBuffer,
    pub release_mem_object: FnReleaseMemObject,
    pub enqueue_write_buffer: FnEnqueueWriteBuffer,
    pub enqueue_read_buffer: FnEnqueueReadBuffer,
    pub enqueue_map_buffer: Option<FnEnqueueMapBuffer>,
    pub enqueue_unmap_mem_object: Option<FnEnqueueUnmapMemObject>,
    pub create_program_with_source: FnCreateProgramWithSource,
    pub create_program_with_binary: Option<FnCreateProgramWithBinary>,
    pub get_program_info: Option<FnGetProgramInfo>,
    pub build_program: FnBuildProgram,
    pub get_program_build_info: FnGetProgramBuildInfo,
    pub release_program: FnReleaseProgram,
    pub create_kernel: FnCreateKernel,
    pub set_kernel_arg: FnSetKernelArg,
    pub release_kernel: FnReleaseKernel,
    pub enqueue_nd_range_kernel: FnEnqueueNDRangeKernel,
    pub wait_for_events: FnWaitForEvents,
    pub get_event_profiling_info: FnGetEventProfilingInfo,
    pub release_event: FnReleaseEvent,
    pub svm_alloc: Option<FnSVMAlloc>,
    pub svm_free: Option<FnSVMFree>,
    pub set_kernel_arg_svm_pointer: Option<FnSetKernelArgSVMPointer>,
    pub enqueue_svm_map: Option<FnEnqueueSVMMap>,
    pub enqueue_svm_unmap: Option<FnEnqueueSVMUnmap>,
}

#[cfg(any(windows, unix))]
unsafe fn load_sym_opt<T: Copy>(module: HModule, nul_terminated_name: &[u8]) -> Option<T> {
    #[cfg(windows)]
    let sym = unsafe { GetProcAddress(module, nul_terminated_name.as_ptr()) };
    #[cfg(unix)]
    let sym = unsafe { dlsym(module, nul_terminated_name.as_ptr()) };
    if sym.is_null() {
        None
    } else {
        Some(unsafe { transmute_copy(&sym) })
    }
}

#[cfg(any(windows, unix))]
unsafe fn load_sym<T: Copy>(module: HModule, nul_terminated_name: &[u8]) -> Result<T, String> {
    if let Some(f) = unsafe { load_sym_opt(module, nul_terminated_name) } {
        Ok(f)
    } else {
        let printable = core::str::from_utf8(&nul_terminated_name[..nul_terminated_name.len() - 1])
            .unwrap_or("<unknown>");
        #[cfg(windows)]
        return Err(format!(
            "GetProcAddress failed for OpenCL symbol `{printable}`"
        ));
        #[cfg(unix)]
        return Err(format!("dlsym failed for OpenCL symbol `{printable}`"));
    }
}

#[cfg(any(windows, unix))]
unsafe fn resolve_opencl_dispatch(module: HModule) -> Result<OpenClApi, String> {
    unsafe {
        Ok(OpenClApi {
            _module: module as usize,
            get_platform_ids: load_sym(module, b"clGetPlatformIDs\0")?,
            get_platform_info: load_sym(module, b"clGetPlatformInfo\0")?,
            get_device_ids: load_sym(module, b"clGetDeviceIDs\0")?,
            get_device_info: load_sym(module, b"clGetDeviceInfo\0")?,
            create_context: load_sym(module, b"clCreateContext\0")?,
            release_context: load_sym(module, b"clReleaseContext\0")?,
            create_command_queue: load_sym(module, b"clCreateCommandQueue\0")?,
            release_command_queue: load_sym(module, b"clReleaseCommandQueue\0")?,
            finish: load_sym(module, b"clFinish\0")?,
            flush: load_sym(module, b"clFlush\0")?,
            create_buffer: load_sym(module, b"clCreateBuffer\0")?,
            release_mem_object: load_sym(module, b"clReleaseMemObject\0")?,
            enqueue_write_buffer: load_sym(module, b"clEnqueueWriteBuffer\0")?,
            enqueue_read_buffer: load_sym(module, b"clEnqueueReadBuffer\0")?,
            enqueue_map_buffer: load_sym_opt(module, b"clEnqueueMapBuffer\0"),
            enqueue_unmap_mem_object: load_sym_opt(module, b"clEnqueueUnmapMemObject\0"),
            create_program_with_source: load_sym(module, b"clCreateProgramWithSource\0")?,
            create_program_with_binary: load_sym_opt(module, b"clCreateProgramWithBinary\0"),
            get_program_info: load_sym_opt(module, b"clGetProgramInfo\0"),
            build_program: load_sym(module, b"clBuildProgram\0")?,
            get_program_build_info: load_sym(module, b"clGetProgramBuildInfo\0")?,
            release_program: load_sym(module, b"clReleaseProgram\0")?,
            create_kernel: load_sym(module, b"clCreateKernel\0")?,
            set_kernel_arg: load_sym(module, b"clSetKernelArg\0")?,
            release_kernel: load_sym(module, b"clReleaseKernel\0")?,
            enqueue_nd_range_kernel: load_sym(module, b"clEnqueueNDRangeKernel\0")?,
            wait_for_events: load_sym(module, b"clWaitForEvents\0")?,
            get_event_profiling_info: load_sym(module, b"clGetEventProfilingInfo\0")?,
            release_event: load_sym(module, b"clReleaseEvent\0")?,
            svm_alloc: load_sym_opt(module, b"clSVMAlloc\0"),
            svm_free: load_sym_opt(module, b"clSVMFree\0"),
            set_kernel_arg_svm_pointer: load_sym_opt(module, b"clSetKernelArgSVMPointer\0"),
            enqueue_svm_map: load_sym_opt(module, b"clEnqueueSVMMap\0"),
            enqueue_svm_unmap: load_sym_opt(module, b"clEnqueueSVMUnmap\0"),
        })
    }
}

static OPENCL_API: OnceLock<Result<OpenClApi, String>> = OnceLock::new();

/// Loads `OpenCL.dll` (Windows) or `libOpenCL.so.1` (Linux/Unix) once for the lifetime of the
/// process and resolves OpenCL 1.2 + optional OpenCL 2.0/3.0 SVM entry points.
pub fn opencl_api() -> Result<&'static OpenClApi, String> {
    let res = OPENCL_API.get_or_init(|| {
        #[cfg(not(any(windows, unix)))]
        {
            Err("Dynamic OpenCL loader is only supported on Windows and Unix.".to_string())
        }
        #[cfg(windows)]
        unsafe {
            let mut module = LoadLibraryA(b"OpenCL.dll\0".as_ptr());
            if module.is_null() {
                module = LoadLibraryA(b"C:\\Windows\\System32\\OpenCL.dll\0".as_ptr());
            }
            if module.is_null() {
                return Err("Failed to load OpenCL.dll via LoadLibraryA".to_string());
            }
            resolve_opencl_dispatch(module)
        }
        #[cfg(unix)]
        unsafe {
            const CANDIDATES: [&[u8]; 5] = [
                b"libOpenCL.so.1\0",
                b"/usr/lib/x86_64-linux-gnu/libOpenCL.so.1\0",
                b"/lib/x86_64-linux-gnu/libOpenCL.so.1\0",
                b"/usr/local/cuda/targets/x86_64-linux/lib/libOpenCL.so.1\0",
                b"libOpenCL.so\0",
            ];
            let mut module: HModule = null_mut();
            for cand in CANDIDATES {
                module = dlopen(cand.as_ptr(), RTLD_NOW);
                if !module.is_null() {
                    break;
                }
            }
            if module.is_null() {
                return Err("Failed to load libOpenCL.so.1 via dlopen".to_string());
            }
            resolve_opencl_dispatch(module)
        }
    });
    match res {
        Ok(api) => Ok(api),
        Err(e) => Err(e.clone()),
    }
}

pub fn cl_error_name(err: i32) -> &'static str {
    match err {
        0 => "CL_SUCCESS",
        -1 => "CL_DEVICE_NOT_FOUND",
        -2 => "CL_DEVICE_NOT_AVAILABLE",
        -3 => "CL_COMPILER_NOT_AVAILABLE",
        -4 => "CL_MEM_OBJECT_ALLOCATION_FAILURE",
        -5 => "CL_OUT_OF_RESOURCES",
        -6 => "CL_OUT_OF_HOST_MEMORY",
        -7 => "CL_PROFILING_INFO_NOT_AVAILABLE",
        -11 => "CL_BUILD_PROGRAM_FAILURE",
        -30 => "CL_INVALID_VALUE",
        -32 => "CL_INVALID_PLATFORM",
        -33 => "CL_INVALID_DEVICE",
        -34 => "CL_INVALID_CONTEXT",
        -36 => "CL_INVALID_COMMAND_QUEUE",
        -38 => "CL_INVALID_MEM_OBJECT",
        -42 => "CL_INVALID_BINARY",
        -43 => "CL_INVALID_BUILD_OPTIONS",
        -44 => "CL_INVALID_PROGRAM",
        -45 => "CL_INVALID_PROGRAM_EXECUTABLE",
        -46 => "CL_INVALID_KERNEL_NAME",
        -48 => "CL_INVALID_KERNEL",
        -49 => "CL_INVALID_ARG_INDEX",
        -50 => "CL_INVALID_ARG_VALUE",
        -51 => "CL_INVALID_ARG_SIZE",
        -52 => "CL_INVALID_KERNEL_ARGS",
        -54 => "CL_INVALID_WORK_GROUP_SIZE",
        -55 => "CL_INVALID_WORK_ITEM_SIZE",
        -61 => "CL_INVALID_BUFFER_SIZE",
        -63 => "CL_INVALID_GLOBAL_WORK_SIZE",
        -64 => "CL_INVALID_PROPERTY",
        _ => "CL_UNKNOWN_ERROR",
    }
}

#[inline]
fn check_cl(status: i32, op: &str) -> Result<(), String> {
    if status == CL_SUCCESS {
        Ok(())
    } else {
        Err(format!("{op} failed: {} ({status})", cl_error_name(status)))
    }
}

/// Classifies discrete PCIe GPU vs integrated UMA / APU device with strict hardware-flag priority:
/// `host_unified == Some(CL_TRUE)` MUST win over `"radeon"` brand matching so AMD Ryzen Radeon APUs
/// (`Radeon Vega`, `Radeon 780M`, `Radeon(TM) Graphics`) are classified as UMA (`is_discrete == false`),
/// while discrete `AMD Radeon (TM) 520 / Hainan` (`host_unified == Some(CL_FALSE)`) remains `true`.
pub fn classify_gpu_is_discrete(
    vendor_id: u32,
    device_name: &str,
    vendor_name: &str,
    host_unified: Option<u32>,
) -> bool {
    let lower_dev = device_name.to_ascii_lowercase();
    let lower_ven = vendor_name.to_ascii_lowercase();

    if host_unified == Some(CL_TRUE) {
        return false;
    }
    if host_unified == Some(CL_FALSE) {
        if lower_dev.contains("uhd") || lower_dev.contains("hd graphics") {
            return false;
        }
        return true;
    }

    // Fallback when an OpenCL 3.0 ICD omits deprecated CL_DEVICE_HOST_UNIFIED_MEMORY
    if lower_dev.contains("uhd")
        || lower_dev.contains("hd graphics")
        || lower_dev.contains("iris")
        || lower_dev.contains("apu")
        || lower_dev.contains("780m")
        || lower_dev.contains("680m")
        || lower_dev.contains("880m")
        || lower_dev.contains("890m")
        || lower_dev == "amd radeon(tm) graphics"
    {
        return false;
    }
    lower_ven.contains("nvidia")
        || lower_dev.contains("nvidia")
        || lower_dev.contains("tesla")
        || lower_dev.contains("geforce")
        || lower_dev.contains("rtx")
        || lower_dev.contains("a100")
        || lower_dev.contains("l4")
        || lower_dev.contains("arc")
        || lower_dev.contains("radeon")
        || vendor_id == 0x10DE
}

/// Discovered OpenCL GPU hardware & vendor extension capability descriptor.
#[derive(Clone, Debug)]
pub struct GpuInfo {
    pub platform_name: String,
    pub device_name: String,
    pub vendor_name: String,
    pub opencl_c_version: String,
    pub driver_version: String,
    pub device_version: String,
    pub extensions: String,
    pub vendor_id: u32,
    pub global_mem_bytes: u64,
    pub max_mem_alloc_bytes: u64,
    pub local_mem_bytes: u64,
    pub compute_units: u32,
    pub max_clock_mhz: u32,
    pub max_work_group_size: usize,
    pub is_discrete: bool,
    pub host_unified_memory: bool,
    /// OpenCL 2.0/3.0 `CL_DEVICE_SVM_CAPABILITIES` bitmask (`0xB` on `Intel UHD 620`).
    pub svm_capabilities: u64,
    /// NVIDIA `(compute_capability_major, compute_capability_minor)` when running on NVIDIA OpenCL.
    pub nv_compute_capability: Option<(u32, u32)>,
    /// Native execution SIMD / wavefront width (`32` NVIDIA, `64` AMD GCN / `32` RDNA, `16` Intel Gen9.5).
    pub preferred_wavefront_size: u32,
    pub has_fp16: bool,
    pub has_intel_subgroups: bool,
    pub has_khr_subgroups: bool,
    pub has_amd_media_ops: bool,
    pub has_amd_media_ops2: bool,
    pub has_nv_compiler_options: bool,
    pub(crate) platform_id: usize,
    pub(crate) device_id: usize,
}

impl GpuInfo {
    #[inline]
    pub fn has_coarse_grain_svm(&self) -> bool {
        (self.svm_capabilities & CL_DEVICE_SVM_COARSE_GRAIN_BUFFER) != 0
    }

    #[inline]
    pub fn has_fine_grain_svm(&self) -> bool {
        (self.svm_capabilities & CL_DEVICE_SVM_FINE_GRAIN_BUFFER) != 0
    }

    #[inline]
    pub fn has_svm_atomics(&self) -> bool {
        (self.svm_capabilities & CL_DEVICE_SVM_ATOMICS) != 0
    }

    /// Integer NVIDIA SM code (e.g. `75` for Turing `Tesla T4`, `0` on AMD/Intel).
    #[inline]
    pub fn nv_sm_code(&self) -> u32 {
        self.nv_compute_capability
            .map(|(maj, min)| maj * 10 + min)
            .unwrap_or(0)
    }

    /// Produces vendor-specialized OpenCL compiler flags (`-cl-nv-arch sm_xx` + hardware ISA
    /// feature macros) layered onto `base_options`.
    pub fn vendor_augmented_build_options(&self, base_options: &str) -> String {
        let mut opts = String::from(base_options.trim());
        let push_flag = |dst: &mut String, flag: &str| {
            if !dst.contains(flag) {
                if !dst.is_empty() {
                    dst.push(' ');
                }
                dst.push_str(flag);
            }
        };

        let sm = self.nv_sm_code();
        if sm >= 50 {
            if self.has_nv_compiler_options && !opts.contains("-cl-nv-arch") {
                push_flag(&mut opts, &format!("-cl-nv-arch sm_{sm}"));
            }
            push_flag(&mut opts, &format!("-DVMEM_NV_SM={sm}"));
            if sm >= 61 {
                push_flag(&mut opts, "-DVMEM_NV_DP4A=1");
            }
            if sm >= 60 {
                push_flag(&mut opts, "-DVMEM_NV_SUBGROUP=1");
            }
        }
        if self.has_amd_media_ops2 {
            push_flag(&mut opts, "-DVMEM_AMD_MEDIA_OPS2=1");
        } else if self.has_amd_media_ops {
            push_flag(&mut opts, "-DVMEM_AMD_MEDIA_OPS=1");
        }
        if self.has_intel_subgroups {
            push_flag(&mut opts, "-DVMEM_INTEL_SUBGROUPS=1");
        }
        if self.has_fp16 {
            push_flag(&mut opts, "-DVMEM_HAS_FP16=1");
        }
        opts
    }
}

fn query_platform_string(api: &OpenClApi, platform: ClPlatformId, param: u32) -> String {
    unsafe {
        let mut size: usize = 0;
        if (api.get_platform_info)(platform, param, 0, null_mut(), &mut size) != CL_SUCCESS
            || size == 0
        {
            return String::new();
        }
        let mut buf = vec![0u8; size];
        if (api.get_platform_info)(
            platform,
            param,
            size,
            buf.as_mut_ptr() as *mut c_void,
            null_mut(),
        ) != CL_SUCCESS
        {
            return String::new();
        }
        while buf.last() == Some(&0) {
            buf.pop();
        }
        String::from_utf8_lossy(&buf).trim().to_string()
    }
}

fn query_device_string(api: &OpenClApi, device: ClDeviceId, param: u32) -> String {
    unsafe {
        let mut size: usize = 0;
        if (api.get_device_info)(device, param, 0, null_mut(), &mut size) != CL_SUCCESS || size == 0
        {
            return String::new();
        }
        let mut buf = vec![0u8; size];
        if (api.get_device_info)(
            device,
            param,
            size,
            buf.as_mut_ptr() as *mut c_void,
            null_mut(),
        ) != CL_SUCCESS
        {
            return String::new();
        }
        while buf.last() == Some(&0) {
            buf.pop();
        }
        String::from_utf8_lossy(&buf).trim().to_string()
    }
}

fn query_device_scalar_opt<T: Copy + Default>(
    api: &OpenClApi,
    device: ClDeviceId,
    param: u32,
) -> Option<T> {
    unsafe {
        let mut val = T::default();
        let status = (api.get_device_info)(
            device,
            param,
            size_of::<T>(),
            (&mut val as *mut T) as *mut c_void,
            null_mut(),
        );
        if status == CL_SUCCESS {
            Some(val)
        } else {
            None
        }
    }
}

fn query_device_scalar<T: Copy + Default>(api: &OpenClApi, device: ClDeviceId, param: u32) -> T {
    query_device_scalar_opt(api, device, param).unwrap_or_default()
}

fn has_ext_token(extensions: &str, token: &str) -> bool {
    extensions.split_whitespace().any(|t| t == token)
}

/// Enumerates all live OpenCL GPU devices across all installed platforms on the host.
///
/// Discrete GPUs are ordered before integrated UMA GPUs for deterministic dual-GPU reporting.
pub fn list_opencl_gpus() -> Vec<GpuInfo> {
    let Ok(api) = opencl_api() else {
        return Vec::new();
    };
    unsafe {
        let mut num_platforms: u32 = 0;
        if (api.get_platform_ids)(0, null_mut(), &mut num_platforms) != CL_SUCCESS
            || num_platforms == 0
        {
            return Vec::new();
        }
        let mut platforms = vec![null_mut(); num_platforms as usize];
        if (api.get_platform_ids)(num_platforms, platforms.as_mut_ptr(), &mut num_platforms)
            != CL_SUCCESS
        {
            return Vec::new();
        }

        let mut gpus = Vec::new();
        for &platform in &platforms {
            if platform.is_null() {
                continue;
            }
            let platform_name = query_platform_string(api, platform, CL_PLATFORM_NAME);
            let mut num_devices: u32 = 0;
            let st = (api.get_device_ids)(
                platform,
                CL_DEVICE_TYPE_GPU,
                0,
                null_mut(),
                &mut num_devices,
            );
            if st != CL_SUCCESS || num_devices == 0 {
                continue;
            }
            let mut devices = vec![null_mut(); num_devices as usize];
            if (api.get_device_ids)(
                platform,
                CL_DEVICE_TYPE_GPU,
                num_devices,
                devices.as_mut_ptr(),
                &mut num_devices,
            ) != CL_SUCCESS
            {
                continue;
            }

            for &dev in &devices {
                if dev.is_null() {
                    continue;
                }
                let raw_device_name = query_device_string(api, dev, CL_DEVICE_NAME);
                let vendor_name = query_device_string(api, dev, CL_DEVICE_VENDOR);
                let opencl_c_version = query_device_string(api, dev, CL_DEVICE_OPENCL_C_VERSION);
                let driver_version = query_device_string(api, dev, CL_DRIVER_VERSION);
                let device_version = query_device_string(api, dev, CL_DEVICE_VERSION);
                let extensions = query_device_string(api, dev, CL_DEVICE_EXTENSIONS);
                let global_mem_bytes: u64 = query_device_scalar(api, dev, CL_DEVICE_GLOBAL_MEM_SIZE);
                let max_mem_alloc_bytes: u64 =
                    query_device_scalar(api, dev, CL_DEVICE_MAX_MEM_ALLOC_SIZE);
                let local_mem_bytes: u64 = query_device_scalar(api, dev, CL_DEVICE_LOCAL_MEM_SIZE);
                let compute_units: u32 = query_device_scalar(api, dev, CL_DEVICE_MAX_COMPUTE_UNITS);
                let max_clock_mhz: u32 =
                    query_device_scalar(api, dev, CL_DEVICE_MAX_CLOCK_FREQUENCY);
                let max_work_group_size: usize =
                    query_device_scalar(api, dev, CL_DEVICE_MAX_WORK_GROUP_SIZE);
                let vendor_id: u32 = query_device_scalar(api, dev, CL_DEVICE_VENDOR_ID);
                let host_unified_opt: Option<u32> =
                    query_device_scalar_opt(api, dev, CL_DEVICE_HOST_UNIFIED_MEMORY);
                let svm_capabilities: u64 =
                    query_device_scalar(api, dev, CL_DEVICE_SVM_CAPABILITIES);

                let device_name = if vendor_id == 0x1002 {
                    let board = query_device_string(api, dev, CL_DEVICE_BOARD_NAME_AMD);
                    if !board.is_empty() && !raw_device_name.contains(&board) {
                        format!("{board} ({raw_device_name})")
                    } else {
                        raw_device_name
                    }
                } else {
                    raw_device_name
                };

                let is_discrete =
                    classify_gpu_is_discrete(vendor_id, &device_name, &vendor_name, host_unified_opt);
                let host_unified_memory = host_unified_opt == Some(CL_TRUE) || !is_discrete;

                let nv_compute_capability = if vendor_id == 0x10DE
                    || has_ext_token(&extensions, "cl_nv_device_attribute_query")
                {
                    let maj = query_device_scalar_opt::<u32>(
                        api,
                        dev,
                        CL_DEVICE_COMPUTE_CAPABILITY_MAJOR_NV,
                    );
                    let min = query_device_scalar_opt::<u32>(
                        api,
                        dev,
                        CL_DEVICE_COMPUTE_CAPABILITY_MINOR_NV,
                    );
                    match (maj, min) {
                        (Some(ma), Some(mi)) if ma > 0 => Some((ma, mi)),
                        _ => None,
                    }
                } else {
                    None
                };

                let preferred_wavefront_size = if let Some(w) =
                    query_device_scalar_opt::<u32>(api, dev, CL_DEVICE_WARP_SIZE_NV)
                        .filter(|&w| w > 0)
                {
                    w
                } else if let Some(w) =
                    query_device_scalar_opt::<u32>(api, dev, CL_DEVICE_WAVEFRONT_WIDTH_AMD)
                        .filter(|&w| w > 0)
                {
                    w
                } else if vendor_id == 0x1002 {
                    64
                } else if vendor_id == 0x8086 {
                    16
                } else {
                    32
                };

                let has_fp16 = has_ext_token(&extensions, "cl_khr_fp16");
                let has_intel_subgroups = has_ext_token(&extensions, "cl_intel_subgroups");
                let has_khr_subgroups = has_ext_token(&extensions, "cl_khr_subgroups");
                let has_amd_media_ops = has_ext_token(&extensions, "cl_amd_media_ops");
                let has_amd_media_ops2 = has_ext_token(&extensions, "cl_amd_media_ops2");
                let has_nv_compiler_options = has_ext_token(&extensions, "cl_nv_compiler_options");

                gpus.push(GpuInfo {
                    platform_name: platform_name.clone(),
                    device_name,
                    vendor_name,
                    opencl_c_version,
                    driver_version,
                    device_version,
                    extensions,
                    vendor_id,
                    global_mem_bytes,
                    max_mem_alloc_bytes,
                    local_mem_bytes,
                    compute_units,
                    max_clock_mhz,
                    max_work_group_size,
                    is_discrete,
                    host_unified_memory,
                    svm_capabilities,
                    nv_compute_capability,
                    preferred_wavefront_size,
                    has_fp16,
                    has_intel_subgroups,
                    has_khr_subgroups,
                    has_amd_media_ops,
                    has_amd_media_ops2,
                    has_nv_compiler_options,
                    platform_id: platform as usize,
                    device_id: dev as usize,
                });
            }
        }

        // Order discrete GPUs first, then by global memory size descending.
        gpus.sort_by(|a, b| {
            b.is_discrete
                .cmp(&a.is_discrete)
                .then_with(|| b.global_mem_bytes.cmp(&a.global_mem_bytes))
        });
        gpus
    }
}

// ============================================================================
// Process-Wide In-Memory + Disk OpenCL Program Binary Shader Cache
// ============================================================================

static PROGRAM_BINARY_CACHE: OnceLock<Mutex<HashMap<(u64, u64), Vec<u8>>>> = OnceLock::new();
static BINARY_CACHE_HITS: AtomicUsize = AtomicUsize::new(0);
static BINARY_CACHE_MISSES: AtomicUsize = AtomicUsize::new(0);

fn binary_cache_map() -> &'static Mutex<HashMap<(u64, u64), Vec<u8>>> {
    PROGRAM_BINARY_CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Returns `(cache_hits, cache_misses)` for the OpenCL binary shader cache in this process.
pub fn opencl_binary_cache_stats() -> (usize, usize) {
    (
        BINARY_CACHE_HITS.load(Ordering::Relaxed),
        BINARY_CACHE_MISSES.load(Ordering::Relaxed),
    )
}

fn hash_shader_key(info: &GpuInfo, options: &str, source: &str) -> (u64, u64) {
    fn mix64(mut h: u64, bytes: &[u8], prime: u64) -> u64 {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(prime);
        }
        h ^= 0xFF;
        h = h.wrapping_mul(prime);
        h
    }
    let mut h1 = 0xCBF2_9CE4_8422_2325u64;
    let mut h2 = 0x9E37_79B9_7F4A_7C15u64;
    let vid_bytes = info.vendor_id.to_le_bytes();
    for field in [
        &vid_bytes[..],
        info.platform_name.as_bytes(),
        info.device_name.as_bytes(),
        info.vendor_name.as_bytes(),
        info.driver_version.as_bytes(),
        info.opencl_c_version.as_bytes(),
        options.as_bytes(),
        source.as_bytes(),
    ] {
        h1 = mix64(h1, field, 0x0000_0100_0000_01B3);
        h2 = mix64(h2, field, 0xBF58_476D_1CE4_E5B9);
    }
    h2 ^= h2 >> 30;
    h2 = h2.wrapping_mul(0x94D0_49BB_1331_11EB);
    h2 ^= h2 >> 31;
    (h1, h2)
}

/// Safe RAII wrapper for `cl_context` with split **non-profiling fast production queue**
/// (`properties = 0`, default for all `*_fast` / async inference dispatches) and **on-demand
/// profiled benchmark queue** (`CL_QUEUE_PROFILING_ENABLE`, seamlessly fenced on transition).
pub struct GpuContext {
    api: &'static OpenClApi,
    pub info: GpuInfo,
    device: ClDeviceId,
    context: ClContext,
    fast_queue: ClCommandQueue,
    dma_queue: ClCommandQueue,
    profile_queue: Mutex<Option<ClCommandQueue>>,
    using_profile_queue: AtomicBool,
}

impl GpuContext {
    /// Creates an OpenCL context with a zero-overhead fast production queue (`properties = 0`)
    /// as primary queue and lazy on-demand hardware-profiled queue for benchmark `enqueue_1d` calls.
    pub fn new(gpu: &GpuInfo) -> Result<Self, String> {
        Self::new_internal(gpu, false)
    }

    /// Creates a fast production OpenCL context (`properties = 0`, zero `CL_QUEUE_PROFILING_ENABLE`
    /// overhead on every kernel/DMA command).
    pub fn new_fast(gpu: &GpuInfo) -> Result<Self, String> {
        Self::new_internal(gpu, false)
    }

    /// Creates an OpenCL context pre-initializing both the fast queue (`properties = 0`) and
    /// the dedicated benchmark profiling queue (`CL_QUEUE_PROFILING_ENABLE`).
    pub fn new_profiled(gpu: &GpuInfo) -> Result<Self, String> {
        Self::new_internal(gpu, true)
    }

    fn new_internal(gpu: &GpuInfo, eager_profile_queue: bool) -> Result<Self, String> {
        let api = opencl_api()?;
        let platform = gpu.platform_id as ClPlatformId;
        let device = gpu.device_id as ClDeviceId;
        let props: [isize; 3] = [CL_CONTEXT_PLATFORM, platform as isize, 0];

        unsafe {
            let mut err: i32 = 0;
            let context =
                (api.create_context)(props.as_ptr(), 1, &device, None, null_mut(), &mut err);
            if context.is_null() || err != CL_SUCCESS {
                return Err(format!(
                    "clCreateContext failed on `{}`: {} ({err})",
                    gpu.device_name,
                    cl_error_name(err)
                ));
            }

            let mut q_err: i32 = 0;
            let fast_queue = (api.create_command_queue)(
                context,
                device,
                CL_QUEUE_FAST_PRODUCTION,
                &mut q_err,
            );
            if fast_queue.is_null() || q_err != CL_SUCCESS {
                let _ = (api.release_context)(context);
                return Err(format!(
                    "clCreateCommandQueue(properties=0) failed on `{}`: {} ({q_err})",
                    gpu.device_name,
                    cl_error_name(q_err)
                ));
            }

            let mut dma_err: i32 = 0;
            let dma_queue = (api.create_command_queue)(
                context,
                device,
                CL_QUEUE_FAST_PRODUCTION,
                &mut dma_err,
            );
            if dma_queue.is_null() || dma_err != CL_SUCCESS {
                let _ = (api.release_command_queue)(fast_queue);
                let _ = (api.release_context)(context);
                return Err(format!(
                    "clCreateCommandQueue(dma_queue) failed on `{}`: {} ({dma_err})",
                    gpu.device_name,
                    cl_error_name(dma_err)
                ));
            }

            let init_prof = if eager_profile_queue {
                let mut p_err: i32 = 0;
                let pq = (api.create_command_queue)(
                    context,
                    device,
                    CL_QUEUE_PROFILING_ENABLE,
                    &mut p_err,
                );
                if pq.is_null() || p_err != CL_SUCCESS {
                    let _ = (api.release_command_queue)(dma_queue);
                    let _ = (api.release_command_queue)(fast_queue);
                    let _ = (api.release_context)(context);
                    return Err(format!(
                        "clCreateCommandQueue(CL_QUEUE_PROFILING_ENABLE) failed on `{}`: {} ({p_err})",
                        gpu.device_name,
                        cl_error_name(p_err)
                    ));
                }
                Some(pq)
            } else {
                None
            };

            Ok(Self {
                api,
                info: gpu.clone(),
                device,
                context,
                fast_queue,
                dma_queue,
                profile_queue: Mutex::new(init_prof),
                using_profile_queue: AtomicBool::new(false),
            })
        }
    }

    /// Raw handle to the non-profiling production `cl_command_queue` (`properties = 0`).
    #[inline]
    pub fn fast_queue_raw(&self) -> ClCommandQueue {
        self.fast_queue
    }

    /// Raw handle to the dedicated async PCIe DMA `cl_command_queue` (`DMA || Compute` overlap).
    #[inline]
    pub fn dma_queue_raw(&self) -> ClCommandQueue {
        self.dma_queue
    }

    /// Blocks until all queued operations on the dedicated DMA command queue finish.
    #[inline]
    pub fn finish_dma(&self) -> Result<(), String> {
        let st = unsafe { (self.api.finish)(self.dma_queue) };
        check_cl(st, "clFinish(dma_queue)")
    }

    /// Flushes queued async commands on the dedicated DMA command queue without blocking.
    #[inline]
    pub fn flush_dma(&self) -> Result<(), String> {
        let st = unsafe { (self.api.flush)(self.dma_queue) };
        check_cl(st, "clFlush(dma_queue)")
    }

    /// Returns `true` if the most recent dispatch used the hardware-profiled benchmark queue.
    #[inline]
    pub fn is_using_profile_queue(&self) -> bool {
        self.using_profile_queue.load(Ordering::Acquire)
    }

    #[inline]
    fn route_fast_queue(&self) -> Result<ClCommandQueue, String> {
        if self.using_profile_queue.load(Ordering::Acquire) {
            let guard = self
                .profile_queue
                .lock()
                .map_err(|_| "profile_queue mutex poisoned".to_string())?;
            if self.using_profile_queue.load(Ordering::Relaxed) {
                if let Some(pq) = *guard {
                    let st = unsafe { (self.api.finish)(pq) };
                    check_cl(st, "clFinish(profile->fast)")?;
                }
                self.using_profile_queue.store(false, Ordering::Release);
            }
        }
        Ok(self.fast_queue)
    }

    fn route_profile_queue(&self) -> Result<ClCommandQueue, String> {
        let mut guard = self
            .profile_queue
            .lock()
            .map_err(|_| "profile_queue mutex poisoned".to_string())?;
        let pq = if let Some(existing) = *guard {
            existing
        } else {
            let mut p_err: i32 = 0;
            let created = unsafe {
                (self.api.create_command_queue)(
                    self.context,
                    self.device,
                    CL_QUEUE_PROFILING_ENABLE,
                    &mut p_err,
                )
            };
            if created.is_null() || p_err != CL_SUCCESS {
                return Err(format!(
                    "clCreateCommandQueue(CL_QUEUE_PROFILING_ENABLE) failed on `{}`: {} ({p_err})",
                    self.info.device_name,
                    cl_error_name(p_err)
                ));
            }
            *guard = Some(created);
            created
        };
        if !self.using_profile_queue.load(Ordering::Relaxed) {
            let st = unsafe { (self.api.finish)(self.fast_queue) };
            check_cl(st, "clFinish(fast->profile)")?;
            self.using_profile_queue.store(true, Ordering::Release);
        }
        Ok(pq)
    }

    #[inline]
    fn current_active_queue(&self) -> Result<ClCommandQueue, String> {
        if self.using_profile_queue.load(Ordering::Acquire) {
            let guard = self
                .profile_queue
                .lock()
                .map_err(|_| "profile_queue mutex poisoned".to_string())?;
            if let Some(pq) = *guard {
                return Ok(pq);
            }
        }
        Ok(self.fast_queue)
    }

    #[inline]
    pub fn finish(&self) -> Result<(), String> {
        let q = self.current_active_queue()?;
        let st = unsafe { (self.api.finish)(q) };
        check_cl(st, "clFinish")
    }

    #[inline]
    pub fn flush(&self) -> Result<(), String> {
        let q = self.current_active_queue()?;
        let st = unsafe { (self.api.flush)(q) };
        check_cl(st, "clFlush")
    }

    fn compile_source_raw(&self, source: &str, options: &str) -> Result<ClProgramGuard, String> {
        unsafe {
            let ptr = source.as_ptr();
            let len = source.len();
            let mut err: i32 = 0;
            let prog =
                (self.api.create_program_with_source)(self.context, 1, &ptr, &len, &mut err);
            if prog.is_null() || err != CL_SUCCESS {
                return Err(format!(
                    "clCreateProgramWithSource failed on `{}`: {} ({err})",
                    self.info.device_name,
                    cl_error_name(err)
                ));
            }
            let guard = ClProgramGuard {
                api: self.api,
                device: self.device,
                raw: prog,
            };

            let mut opts_c = Vec::with_capacity(options.len() + 1);
            opts_c.extend_from_slice(options.as_bytes());
            opts_c.push(0);

            let build_st = (self.api.build_program)(
                guard.raw,
                1,
                &self.device,
                opts_c.as_ptr(),
                None,
                null_mut(),
            );
            if build_st != CL_SUCCESS {
                let log = self.program_build_log(guard.raw);
                return Err(format!(
                    "clBuildProgram failed on `{}` ({} / {build_st}):\n{}",
                    self.info.device_name,
                    cl_error_name(build_st),
                    log
                ));
            }
            Ok(guard)
        }
    }

    /// Reconstructs a `ClProgramGuard` directly from a pre-compiled device binary ISA blob
    /// (`clCreateProgramWithBinary` + `clBuildProgram`).
    pub fn build_program_from_binary(
        &self,
        binary: &[u8],
        options: &str,
    ) -> Result<ClProgramGuard, String> {
        if binary.is_empty() {
            return Err("Empty OpenCL program binary".to_string());
        }
        let create_bin = self
            .api
            .create_program_with_binary
            .ok_or_else(|| "clCreateProgramWithBinary unavailable in OpenCL ICD".to_string())?;
        unsafe {
            let len = binary.len();
            let ptr = binary.as_ptr();
            let mut bin_status: i32 = 0;
            let mut err: i32 = 0;
            let prog = create_bin(
                self.context,
                1,
                &self.device,
                &len,
                &ptr,
                &mut bin_status,
                &mut err,
            );
            if prog.is_null() || err != CL_SUCCESS || bin_status != CL_SUCCESS {
                return Err(format!(
                    "clCreateProgramWithBinary failed on `{}`: err={} ({err}), bin_status={bin_status}",
                    self.info.device_name,
                    cl_error_name(err)
                ));
            }
            let guard = ClProgramGuard {
                api: self.api,
                device: self.device,
                raw: prog,
            };
            let trimmed = options.trim();
            let mut opts_c = Vec::new();
            let opts_ptr = if trimmed.is_empty() {
                null()
            } else {
                opts_c.reserve_exact(trimmed.len() + 1);
                opts_c.extend_from_slice(trimmed.as_bytes());
                opts_c.push(0);
                opts_c.as_ptr()
            };
            let build_st = (self.api.build_program)(
                guard.raw,
                1,
                &self.device,
                opts_ptr,
                None,
                null_mut(),
            );
            if build_st != CL_SUCCESS {
                let log = self.program_build_log(guard.raw);
                return Err(format!(
                    "clBuildProgram(from_binary) failed on `{}` ({} / {build_st}):\n{log}",
                    self.info.device_name,
                    cl_error_name(build_st)
                ));
            }
            Ok(guard)
        }
    }

    /// Compiles OpenCL C source code with automatic vendor ISA augmentation (`-cl-nv-arch sm_xx`,
    /// `cl_intel_subgroups`, `cl_amd_media_ops2`), process-wide in-memory binary shader caching,
    /// and optional on-disk binary persistence (`cache_dir`).
    pub fn build_program_cached(
        &self,
        source: &str,
        options: &str,
        cache_dir: Option<&Path>,
    ) -> Result<ClProgramGuard, String> {
        let vendor_opts = self.info.vendor_augmented_build_options(options);
        let key = hash_shader_key(&self.info, &vendor_opts, source);

        // 1. Check process-wide in-memory binary cache
        if let Ok(map) = binary_cache_map().lock() {
            if let Some(bin) = map.get(&key) {
                if let Ok(prog) = self.build_program_from_binary(bin, "") {
                    BINARY_CACHE_HITS.fetch_add(1, Ordering::Relaxed);
                    return Ok(prog);
                }
            }
        }

        // 2. Check optional on-disk binary cache
        let disk_path = cache_dir.map(|dir| {
            dir.join(format!("vmem_clbin_{:016x}_{:016x}.bin", key.0, key.1))
        });
        if let Some(ref path) = disk_path {
            if let Ok(bin) = std::fs::read(path) {
                if let Ok(prog) = self.build_program_from_binary(&bin, "") {
                    if let Ok(mut map) = binary_cache_map().lock() {
                        map.insert(key, bin);
                    }
                    BINARY_CACHE_HITS.fetch_add(1, Ordering::Relaxed);
                    return Ok(prog);
                }
            }
        }

        // 3. Compile from OpenCL C source (trying vendor-augmented options first, falling back to raw options)
        BINARY_CACHE_MISSES.fetch_add(1, Ordering::Relaxed);
        let prog = match self.compile_source_raw(source, &vendor_opts) {
            Ok(p) => p,
            Err(_) if vendor_opts != options => self.compile_source_raw(source, options)?,
            Err(e) => return Err(e),
        };

        // 4. Extract compiled binary ISA via clGetProgramInfo(CL_PROGRAM_BINARIES) and populate caches
        if let Ok(bin) = prog.extract_binary() {
            if !bin.is_empty() {
                if let Some(ref path) = disk_path {
                    if let Some(parent) = path.parent() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                    let tmp_path = path.with_extension(format!("tmp_{}", std::process::id()));
                    if std::fs::write(&tmp_path, &bin).is_ok() {
                        let _ = std::fs::rename(&tmp_path, path);
                    }
                }
                if let Ok(mut map) = binary_cache_map().lock() {
                    map.insert(key, bin);
                }
            }
        }

        Ok(prog)
    }

    /// Compiles OpenCL C source code for this GPU using vendor ISA flags and the in-memory
    /// binary shader cache (plus `VMEM_OPENCL_CACHE_DIR` on-disk cache if set in environment).
    pub fn build_program(&self, source: &str, options: &str) -> Result<ClProgramGuard, String> {
        let env_dir = std::env::var_os("VMEM_OPENCL_CACHE_DIR").map(std::path::PathBuf::from);
        self.build_program_cached(source, options, env_dir.as_deref())
    }

    fn program_build_log(&self, prog: ClProgram) -> String {
        unsafe {
            let mut log_size: usize = 0;
            let _ = (self.api.get_program_build_info)(
                prog,
                self.device,
                CL_PROGRAM_BUILD_LOG,
                0,
                null_mut(),
                &mut log_size,
            );
            if log_size == 0 {
                return "<empty build log>".to_string();
            }
            let mut buf = vec![0u8; log_size];
            let _ = (self.api.get_program_build_info)(
                prog,
                self.device,
                CL_PROGRAM_BUILD_LOG,
                log_size,
                buf.as_mut_ptr() as *mut c_void,
                null_mut(),
            );
            while buf.last() == Some(&0) {
                buf.pop();
            }
            String::from_utf8_lossy(&buf).trim().to_string()
        }
    }

    /// Allocates an uninitialized device VRAM buffer of `len` elements of `T`.
    pub fn alloc_buffer<T: Copy>(&self, flags: u64, len: usize) -> Result<ClBuffer<T>, String> {
        let byte_len = len
            .checked_mul(size_of::<T>())
            .and_then(|b| if b == 0 { Some(size_of::<T>().max(4)) } else { Some(b) })
            .ok_or_else(|| "VRAM buffer byte size overflow".to_string())?;
        unsafe {
            let mut err: i32 = 0;
            let mem = (self.api.create_buffer)(self.context, flags, byte_len, null_mut(), &mut err);
            if mem.is_null() || err != CL_SUCCESS {
                return Err(format!(
                    "clCreateBuffer({byte_len} B) failed on `{}`: {} ({err})",
                    self.info.device_name,
                    cl_error_name(err)
                ));
            }
            Ok(ClBuffer {
                api: self.api,
                raw: mem,
                len,
                byte_len,
                _marker: core::marker::PhantomData,
            })
        }
    }

    /// Allocates a host-accessible zero-copy UMA / pinned buffer via `CL_MEM_ALLOC_HOST_PTR`.
    pub fn alloc_host_ptr_buffer<T: Copy>(
        &self,
        flags: u64,
        len: usize,
    ) -> Result<ClBuffer<T>, String> {
        self.alloc_buffer::<T>(flags | CL_MEM_ALLOC_HOST_PTR, len)
    }

    /// Allocates a device buffer and uploads `data`, automatically using `CL_MEM_ALLOC_HOST_PTR | CL_MEM_COPY_HOST_PTR`
    /// zero-copy UMA allocation on integrated GPUs (`Intel UHD 620` / APUs).
    pub fn upload_slice_uma_aware<T: Copy>(
        &self,
        flags: u64,
        data: &[T],
    ) -> Result<ClBuffer<T>, String> {
        if self.info.host_unified_memory && !data.is_empty() {
            let byte_len = data
                .len()
                .checked_mul(size_of::<T>())
                .ok_or_else(|| "UMA buffer byte size overflow".to_string())?;
            unsafe {
                let mut err: i32 = 0;
                let mem = (self.api.create_buffer)(
                    self.context,
                    flags | CL_MEM_ALLOC_HOST_PTR | CL_MEM_COPY_HOST_PTR,
                    byte_len,
                    data.as_ptr() as *mut c_void,
                    &mut err,
                );
                if !mem.is_null() && err == CL_SUCCESS {
                    return Ok(ClBuffer {
                        api: self.api,
                        raw: mem,
                        len: data.len(),
                        byte_len,
                        _marker: core::marker::PhantomData,
                    });
                }
            }
        }
        self.upload_slice(flags, data)
    }

    /// Maps `buf` (`CL_MEM_ALLOC_HOST_PTR` zero-copy UMA or pinned buffer) for direct CPU write
    /// without intermediate staging copies, unmapping deterministically before returning.
    pub fn with_mapped_buffer_mut<T: Copy, R>(
        &self,
        buf: &ClBuffer<T>,
        f: impl FnOnce(&mut [T]) -> R,
    ) -> Result<R, String> {
        if buf.len == 0 {
            return Ok(f(&mut []));
        }
        let map_fn = self
            .api
            .enqueue_map_buffer
            .ok_or_else(|| "clEnqueueMapBuffer unavailable".to_string())?;
        let unmap_fn = self
            .api
            .enqueue_unmap_mem_object
            .ok_or_else(|| "clEnqueueUnmapMemObject unavailable".to_string())?;
        let q = self.route_fast_queue()?;
        let bytes = buf.len * size_of::<T>();
        unsafe {
            let mut err: i32 = 0;
            let ptr = map_fn(
                q,
                buf.raw,
                CL_TRUE,
                CL_MAP_WRITE_INVALIDATE_REGION,
                0,
                bytes,
                0,
                null(),
                null_mut(),
                &mut err,
            );
            if ptr.is_null() || err != CL_SUCCESS {
                // Fallback for older OpenCL 1.1/1.2 ICDs that only recognize CL_MAP_WRITE
                let ptr_fb = map_fn(
                    q,
                    buf.raw,
                    CL_TRUE,
                    CL_MAP_WRITE,
                    0,
                    bytes,
                    0,
                    null(),
                    null_mut(),
                    &mut err,
                );
                if ptr_fb.is_null() || err != CL_SUCCESS {
                    return Err(format!(
                        "clEnqueueMapBuffer(WRITE) failed: {} ({err})",
                        cl_error_name(err)
                    ));
                }
                let slice = core::slice::from_raw_parts_mut(ptr_fb as *mut T, buf.len);
                let out = f(slice);
                let st = unmap_fn(q, buf.raw, ptr_fb, 0, null(), null_mut());
                check_cl(st, "clEnqueueUnmapMemObject")?;
                return Ok(out);
            }
            let slice = core::slice::from_raw_parts_mut(ptr as *mut T, buf.len);
            let out = f(slice);
            let st = unmap_fn(q, buf.raw, ptr, 0, null(), null_mut());
            check_cl(st, "clEnqueueUnmapMemObject")?;
            Ok(out)
        }
    }

    /// Maps `buf` (`CL_MEM_ALLOC_HOST_PTR` zero-copy UMA or pinned buffer) for direct CPU read.
    pub fn with_mapped_buffer_read<T: Copy, R>(
        &self,
        buf: &ClBuffer<T>,
        f: impl FnOnce(&[T]) -> R,
    ) -> Result<R, String> {
        if buf.len == 0 {
            return Ok(f(&[]));
        }
        let map_fn = self
            .api
            .enqueue_map_buffer
            .ok_or_else(|| "clEnqueueMapBuffer unavailable".to_string())?;
        let unmap_fn = self
            .api
            .enqueue_unmap_mem_object
            .ok_or_else(|| "clEnqueueUnmapMemObject unavailable".to_string())?;
        let q = self.current_active_queue()?;
        let bytes = buf.len * size_of::<T>();
        unsafe {
            let mut err: i32 = 0;
            let ptr = map_fn(
                q,
                buf.raw,
                CL_TRUE,
                CL_MAP_READ,
                0,
                bytes,
                0,
                null(),
                null_mut(),
                &mut err,
            );
            if ptr.is_null() || err != CL_SUCCESS {
                return Err(format!(
                    "clEnqueueMapBuffer(READ) failed: {} ({err})",
                    cl_error_name(err)
                ));
            }
            let slice = core::slice::from_raw_parts(ptr as *const T, buf.len);
            let out = f(slice);
            let st = unmap_fn(q, buf.raw, ptr, 0, null(), null_mut());
            check_cl(st, "clEnqueueUnmapMemObject")?;
            Ok(out)
        }
    }

    /// Allocates an OpenCL 2.0/3.0 Shared Virtual Memory (`SVM`) buffer (`Fine-Grain + Atomics`
    /// automatically enabled when `info.svm_capabilities` advertises `0x2` / `0x8`, such as `0xB`
    /// on `Intel UHD 620`!).
    pub fn alloc_svm_buffer<T: Copy>(
        &self,
        base_flags: u64,
        len: usize,
    ) -> Result<ClSvmBuffer<T>, String> {
        if self.info.svm_capabilities == 0 {
            return Err(format!(
                "Device `{}` does not advertise OpenCL SVM capabilities",
                self.info.device_name
            ));
        }
        let svm_alloc = self
            .api
            .svm_alloc
            .ok_or_else(|| "clSVMAlloc entry point unavailable in OpenCL ICD".to_string())?;
        let _svm_free = self
            .api
            .svm_free
            .ok_or_else(|| "clSVMFree entry point unavailable in OpenCL ICD".to_string())?;

        let byte_len = len
            .checked_mul(size_of::<T>())
            .map(|b| b.max(64))
            .ok_or_else(|| "SVM buffer byte size overflow".to_string())?;

        let fine_grain = self.info.has_fine_grain_svm();
        let mut flags = base_flags;
        if fine_grain {
            flags |= CL_MEM_SVM_FINE_GRAIN_BUFFER;
            if self.info.has_svm_atomics() {
                flags |= CL_MEM_SVM_ATOMICS;
            }
        }

        let ptr = unsafe { svm_alloc(self.context, flags, byte_len, 64) };
        if ptr.is_null() {
            // Retry without CL_MEM_SVM_ATOMICS if base fine-grain succeeds without atomics
            if fine_grain && (flags & CL_MEM_SVM_ATOMICS) != 0 {
                let flags_no_atom = flags & !CL_MEM_SVM_ATOMICS;
                let ptr2 = unsafe { svm_alloc(self.context, flags_no_atom, byte_len, 64) };
                if !ptr2.is_null() {
                    return Ok(ClSvmBuffer {
                        api: self.api,
                        context: self.context,
                        ptr: ptr2 as *mut T,
                        len,
                        byte_len,
                        fine_grain: true,
                    });
                }
            }
            return Err(format!(
                "clSVMAlloc({byte_len} B, flags=0x{flags:x}) returned NULL on `{}`",
                self.info.device_name
            ));
        }
        Ok(ClSvmBuffer {
            api: self.api,
            context: self.context,
            ptr: ptr as *mut T,
            len,
            byte_len,
            fine_grain,
        })
    }

    /// Wraps an existing `ClSvmBuffer<T>` in a zero-copy `ClBuffer<T>` (`CL_MEM_USE_HOST_PTR`)
    /// so standard OpenCL 1.2 `__global` kernels (`set_arg_buffer`) access Fine-Grain SVM memory
    /// directly without PCIe/DRAM copies.
    pub fn wrap_svm_as_buffer<T: Copy>(
        &self,
        svm: &ClSvmBuffer<T>,
        mem_flags: u64,
    ) -> Result<ClBuffer<T>, String> {
        unsafe {
            let mut err: i32 = 0;
            let mem = (self.api.create_buffer)(
                self.context,
                mem_flags | CL_MEM_USE_HOST_PTR,
                svm.byte_len,
                svm.ptr as *mut c_void,
                &mut err,
            );
            if mem.is_null() || err != CL_SUCCESS {
                return Err(format!(
                    "clCreateBuffer(CL_MEM_USE_HOST_PTR over SVM) failed on `{}`: {} ({err})",
                    self.info.device_name,
                    cl_error_name(err)
                ));
            }
            Ok(ClBuffer {
                api: self.api,
                raw: mem,
                len: svm.len,
                byte_len: svm.byte_len,
                _marker: core::marker::PhantomData,
            })
        }
    }

    /// Allocates a device VRAM buffer and uploads `data` immediately.
    pub fn upload_slice<T: Copy>(&self, flags: u64, data: &[T]) -> Result<ClBuffer<T>, String> {
        let buf = self.alloc_buffer::<T>(flags, data.len())?;
        if !data.is_empty() {
            self.write_buffer(&buf, data)?;
        }
        Ok(buf)
    }

    /// Blocking host-to-VRAM upload into an existing `ClBuffer<T>` via the fast queue (`properties = 0`).
    pub fn write_buffer<T: Copy>(&self, buf: &ClBuffer<T>, data: &[T]) -> Result<(), String> {
        if data.len() > buf.len {
            return Err(format!(
                "write_buffer length {} exceeds buffer capacity {}",
                data.len(),
                buf.len
            ));
        }
        let bytes = data.len() * size_of::<T>();
        if bytes == 0 {
            return Ok(());
        }
        let q = self.route_fast_queue()?;
        let st = unsafe {
            (self.api.enqueue_write_buffer)(
                q,
                buf.raw,
                CL_TRUE,
                0,
                bytes,
                data.as_ptr() as *const c_void,
                0,
                null(),
                null_mut(),
            )
        };
        check_cl(st, "clEnqueueWriteBuffer")
    }

    /// Blocking VRAM-to-host readback from `ClBuffer<T>` on whichever in-order queue is active.
    pub fn read_buffer<T: Copy>(&self, buf: &ClBuffer<T>, out: &mut [T]) -> Result<(), String> {
        if out.len() > buf.len {
            return Err(format!(
                "read_buffer length {} exceeds buffer capacity {}",
                out.len(),
                buf.len
            ));
        }
        let bytes = out.len() * size_of::<T>();
        if bytes == 0 {
            return Ok(());
        }
        let q = self.current_active_queue()?;
        let st = unsafe {
            (self.api.enqueue_read_buffer)(
                q,
                buf.raw,
                CL_TRUE,
                0,
                bytes,
                out.as_mut_ptr() as *mut c_void,
                0,
                null(),
                null_mut(),
            )
        };
        check_cl(st, "clEnqueueReadBuffer")
    }

    /// Enqueues a 1D NDRange kernel on the dedicated benchmark profiling queue and returns
    /// a RAII `ClEventGuard` for hardware nanosecond GPU profiling.
    pub fn enqueue_1d(
        &self,
        kernel: &ClKernelGuard,
        global_work_size: usize,
        local_work_size: usize,
    ) -> Result<ClEventGuard, String> {
        let pq = self.route_profile_queue()?;
        let mut raw_event: ClEvent = null_mut();
        let st = unsafe {
            (self.api.enqueue_nd_range_kernel)(
                pq,
                kernel.raw,
                1,
                null(),
                &global_work_size,
                &local_work_size,
                0,
                null(),
                &mut raw_event,
            )
        };
        check_cl(st, "clEnqueueNDRangeKernel")?;
        if raw_event.is_null() {
            return Err("clEnqueueNDRangeKernel returned a null profiling event".to_string());
        }
        Ok(ClEventGuard {
            api: self.api,
            raw: raw_event,
        })
    }

    /// Enqueues a 2D NDRange kernel on the dedicated benchmark profiling queue and returns
    /// a RAII `ClEventGuard` for hardware nanosecond GPU profiling.
    pub fn enqueue_2d(
        &self,
        kernel: &ClKernelGuard,
        global_work_size: [usize; 2],
        local_work_size: [usize; 2],
    ) -> Result<ClEventGuard, String> {
        let pq = self.route_profile_queue()?;
        let mut raw_event: ClEvent = null_mut();
        let st = unsafe {
            (self.api.enqueue_nd_range_kernel)(
                pq,
                kernel.raw,
                2,
                null(),
                global_work_size.as_ptr(),
                local_work_size.as_ptr(),
                0,
                null(),
                &mut raw_event,
            )
        };
        check_cl(st, "clEnqueueNDRangeKernel(2D)")?;
        if raw_event.is_null() {
            return Err("clEnqueueNDRangeKernel(2D) returned a null profiling event".to_string());
        }
        Ok(ClEventGuard {
            api: self.api,
            raw: raw_event,
        })
    }

    /// Enqueues a 1D NDRange kernel on the non-profiling fast production queue (`properties = 0`)
    /// with zero `cl_event` allocation and zero WDDM profiling timestamp overhead.
    pub fn enqueue_1d_fast(
        &self,
        kernel: &ClKernelGuard,
        global_work_size: usize,
        local_work_size: usize,
    ) -> Result<(), String> {
        let q = self.route_fast_queue()?;
        let st = unsafe {
            (self.api.enqueue_nd_range_kernel)(
                q,
                kernel.raw,
                1,
                null(),
                &global_work_size,
                &local_work_size,
                0,
                null(),
                null_mut(),
            )
        };
        if st != 0 {
            let _ = self.finish();
        }
        check_cl(st, "clEnqueueNDRangeKernel(fast)")
    }

    /// Enqueues a 2D NDRange kernel on the non-profiling fast production queue (`properties = 0`).
    pub fn enqueue_2d_fast(
        &self,
        kernel: &ClKernelGuard,
        global_work_size: [usize; 2],
        local_work_size: [usize; 2],
    ) -> Result<(), String> {
        let q = self.route_fast_queue()?;
        let st = unsafe {
            (self.api.enqueue_nd_range_kernel)(
                q,
                kernel.raw,
                2,
                null(),
                global_work_size.as_ptr(),
                local_work_size.as_ptr(),
                0,
                null(),
                null_mut(),
            )
        };
        if st != 0 {
            let _ = self.finish();
        }
        check_cl(st, "clEnqueueNDRangeKernel(2D fast)")
    }

    /// Non-blocking (`CL_FALSE`) host-to-VRAM sub-buffer write pipelined onto the non-profiling
    /// fast production command queue (`properties = 0`).
    ///
    /// # Safety
    /// Caller must ensure `data` remains valid and unmodified until a subsequent blocking `read_buffer`
    /// or `finish()` completes on this in-order `GpuContext`.
    pub unsafe fn write_buffer_offset_async<T: Copy>(
        &self,
        buf: &ClBuffer<T>,
        elem_offset: usize,
        data: &[T],
    ) -> Result<(), String> {
        if elem_offset.saturating_add(data.len()) > buf.len {
            let _ = self.finish();
            return Err(format!(
                "write_buffer_offset_async range {}..{} exceeds buffer capacity {}",
                elem_offset,
                elem_offset + data.len(),
                buf.len
            ));
        }
        let bytes = data.len() * size_of::<T>();
        if bytes == 0 {
            return Ok(());
        }
        let q = self.route_fast_queue()?;
        let byte_offset = elem_offset * size_of::<T>();
        let st = unsafe {
            (self.api.enqueue_write_buffer)(
                q,
                buf.raw,
                0, // CL_FALSE: pipelined into non-profiling in-order queue!
                byte_offset,
                bytes,
                data.as_ptr() as *const c_void,
                0,
                null(),
                null_mut(),
            )
        };
        if st != 0 {
            let _ = self.finish();
        }
        check_cl(st, "clEnqueueWriteBuffer(async)")
    }

    /// Non-blocking (`CL_FALSE`) host-to-VRAM write queued on the **dedicated DMA command queue**,
    /// optionally gated on `wait_events` and emitting a completion [`ClEventGuard`].
    ///
    /// # Safety
    /// Caller must ensure `data` stays valid and unmodified until the returned [`ClEventGuard`] completes.
    pub unsafe fn enqueue_write_buffer_async<T: Copy>(
        &self,
        buf: &ClBuffer<T>,
        elem_offset: usize,
        data: &[T],
        wait_events: &[ClEvent],
    ) -> Result<ClEventGuard, String> {
        if elem_offset.saturating_add(data.len()) > buf.len {
            return Err(format!(
                "enqueue_write_buffer_async range {}..{} exceeds buffer capacity {}",
                elem_offset,
                elem_offset + data.len(),
                buf.len
            ));
        }
        let bytes = data.len() * size_of::<T>();
        if bytes == 0 {
            return Err("enqueue_write_buffer_async requires non-empty slice".to_string());
        }
        let wait_ptr = if wait_events.is_empty() {
            null()
        } else {
            wait_events.as_ptr()
        };
        let mut ev: ClEvent = null_mut();
        let st = (self.api.enqueue_write_buffer)(
            self.dma_queue,
            buf.raw,
            CL_FALSE,
            elem_offset * size_of::<T>(),
            bytes,
            data.as_ptr() as *const c_void,
            wait_events.len() as u32,
            wait_ptr,
            &mut ev,
        );
        check_cl(st, "clEnqueueWriteBuffer(dma_queue async)")?;
        let _ = (self.api.flush)(self.dma_queue);
        if ev.is_null() {
            return Err("clEnqueueWriteBuffer(dma_queue) returned null event".to_string());
        }
        Ok(ClEventGuard {
            api: self.api,
            raw: ev,
        })
    }

    /// Non-blocking (`CL_FALSE`) VRAM-to-host readback queued on the **dedicated DMA command queue**,
    /// optionally gated on `wait_events` and emitting a completion [`ClEventGuard`].
    ///
    /// # Safety
    /// Caller must ensure `out` remains uniquely borrowed/valid until the returned [`ClEventGuard`] completes.
    pub unsafe fn enqueue_read_buffer_async<T: Copy>(
        &self,
        buf: &ClBuffer<T>,
        elem_offset: usize,
        out: &mut [T],
        wait_events: &[ClEvent],
    ) -> Result<ClEventGuard, String> {
        if elem_offset.saturating_add(out.len()) > buf.len {
            return Err(format!(
                "enqueue_read_buffer_async range {}..{} exceeds buffer capacity {}",
                elem_offset,
                elem_offset + out.len(),
                buf.len
            ));
        }
        let bytes = out.len() * size_of::<T>();
        if bytes == 0 {
            return Err("enqueue_read_buffer_async requires non-empty slice".to_string());
        }
        let wait_ptr = if wait_events.is_empty() {
            null()
        } else {
            wait_events.as_ptr()
        };
        let mut ev: ClEvent = null_mut();
        let st = (self.api.enqueue_read_buffer)(
            self.dma_queue,
            buf.raw,
            CL_FALSE,
            elem_offset * size_of::<T>(),
            bytes,
            out.as_mut_ptr() as *mut c_void,
            wait_events.len() as u32,
            wait_ptr,
            &mut ev,
        );
        check_cl(st, "clEnqueueReadBuffer(dma_queue async)")?;
        let _ = (self.api.flush)(self.dma_queue);
        if ev.is_null() {
            return Err("clEnqueueReadBuffer(dma_queue) returned null event".to_string());
        }
        Ok(ClEventGuard {
            api: self.api,
            raw: ev,
        })
    }

    /// Enqueues a 1D NDRange kernel on the fast production compute queue (`properties = 0`),
    /// waiting on `wait_events` from `dma_queue` and returning a completion [`ClEventGuard`].
    pub fn enqueue_1d_after_events(
        &self,
        kernel: &ClKernelGuard,
        global_work_size: usize,
        local_work_size: usize,
        wait_events: &[ClEvent],
    ) -> Result<ClEventGuard, String> {
        let q = self.route_fast_queue()?;
        let wait_ptr = if wait_events.is_empty() {
            null()
        } else {
            wait_events.as_ptr()
        };
        let mut raw_event: ClEvent = null_mut();
        let st = unsafe {
            (self.api.enqueue_nd_range_kernel)(
                q,
                kernel.raw,
                1,
                null(),
                &global_work_size,
                &local_work_size,
                wait_events.len() as u32,
                wait_ptr,
                &mut raw_event,
            )
        };
        check_cl(st, "clEnqueueNDRangeKernel(after_events)")?;
        let _ = unsafe { (self.api.flush)(q) };
        if raw_event.is_null() {
            return Err("clEnqueueNDRangeKernel(after_events) returned null event".to_string());
        }
        Ok(ClEventGuard {
            api: self.api,
            raw: raw_event,
        })
    }

    /// Waits for an arbitrary slice of OpenCL event handles on the host CPU.
    pub fn wait_events(&self, events: &[ClEvent]) -> Result<(), String> {
        if events.is_empty() {
            return Ok(());
        }
        let st = unsafe { (self.api.wait_for_events)(events.len() as u32, events.as_ptr()) };
        check_cl(st, "clWaitForEvents(slice)")
    }
}

impl Drop for GpuContext {
    fn drop(&mut self) {
        unsafe {
            if !self.dma_queue.is_null() {
                let _ = (self.api.finish)(self.dma_queue);
                let _ = (self.api.release_command_queue)(self.dma_queue);
                self.dma_queue = null_mut();
            }
            if !self.fast_queue.is_null() {
                let _ = (self.api.finish)(self.fast_queue);
                let _ = (self.api.release_command_queue)(self.fast_queue);
                self.fast_queue = null_mut();
            }
            if let Ok(mut guard) = self.profile_queue.lock() {
                if let Some(pq) = guard.take() {
                    if !pq.is_null() {
                        let _ = (self.api.finish)(pq);
                        let _ = (self.api.release_command_queue)(pq);
                    }
                }
            }
            if !self.context.is_null() {
                let _ = (self.api.release_context)(self.context);
                self.context = null_mut();
            }
        }
    }
}

/// Safe RAII wrapper for OpenCL 2.0/3.0 Shared Virtual Memory (`clSVMAlloc` / `clSVMFree`).
///
/// On `Intel(R) UHD Graphics 620` (`SVM = 0xB` Fine-Grain Buffer + Atomics), CPU `&[T]` / `&mut [T]`
/// reads and writes are cache-coherent with GPU EUs with **zero** `clEnqueueWriteBuffer`,
/// `clEnqueueReadBuffer`, or `clEnqueueSVMMap` calls!
pub struct ClSvmBuffer<T: Copy> {
    api: &'static OpenClApi,
    context: ClContext,
    ptr: *mut T,
    len: usize,
    byte_len: usize,
    fine_grain: bool,
}

impl<T: Copy> ClSvmBuffer<T> {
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

    #[inline]
    pub fn is_fine_grain(&self) -> bool {
        self.fine_grain
    }

    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }

    /// Direct zero-copy CPU slice view (cache-coherent without mapping when `is_fine_grain() == true`;
    /// on coarse-grain SVM call `map_read` / `unmap` around host accesses).
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        unsafe { core::slice::from_raw_parts(self.ptr, self.len) }
    }

    /// Direct zero-copy mutable CPU slice view.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { core::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    /// Maps Coarse-Grain SVM before host writes (on Fine-Grain SVM `0xB`, synchronizes in-flight
    /// GPU commands on the active queue so host writes never race an active async GPU kernel!).
    pub fn map_mut(&mut self, ctx: &GpuContext) -> Result<(), String> {
        if self.fine_grain {
            return ctx.finish();
        }
        if self.len == 0 {
            return Ok(());
        }
        let map_fn = self
            .api
            .enqueue_svm_map
            .ok_or_else(|| "clEnqueueSVMMap unavailable".to_string())?;
        let q = ctx.route_fast_queue()?;
        let st = unsafe {
            map_fn(
                q,
                CL_TRUE,
                CL_MAP_WRITE,
                self.ptr as *mut c_void,
                self.len * size_of::<T>(),
                0,
                null(),
                null_mut(),
            )
        };
        check_cl(st, "clEnqueueSVMMap(WRITE)")
    }

    /// Maps Coarse-Grain SVM before host reads (synchronize queue only on Fine-Grain SVM `0xB`).
    pub fn map_read(&self, ctx: &GpuContext) -> Result<(), String> {
        if self.fine_grain {
            return ctx.finish();
        }
        if self.len == 0 {
            return Ok(());
        }
        let map_fn = self
            .api
            .enqueue_svm_map
            .ok_or_else(|| "clEnqueueSVMMap unavailable".to_string())?;
        let q = ctx.current_active_queue()?;
        let st = unsafe {
            map_fn(
                q,
                CL_TRUE,
                CL_MAP_READ,
                self.ptr as *mut c_void,
                self.len * size_of::<T>(),
                0,
                null(),
                null_mut(),
            )
        };
        check_cl(st, "clEnqueueSVMMap(READ)")
    }

    /// Unmaps Coarse-Grain SVM before GPU dispatch (instant no-op on Fine-Grain SVM `0xB`!).
    pub fn unmap(&self, ctx: &GpuContext) -> Result<(), String> {
        if self.fine_grain || self.len == 0 {
            return Ok(());
        }
        let unmap_fn = self
            .api
            .enqueue_svm_unmap
            .ok_or_else(|| "clEnqueueSVMUnmap unavailable".to_string())?;
        let q = ctx.route_fast_queue()?;
        let st = unsafe { unmap_fn(q, self.ptr as *mut c_void, 0, null(), null_mut()) };
        check_cl(st, "clEnqueueSVMUnmap")
    }
}

impl<T: Copy> Drop for ClSvmBuffer<T> {
    fn drop(&mut self) {
        unsafe {
            if !self.ptr.is_null() {
                if let Some(free_fn) = self.api.svm_free {
                    free_fn(self.context, self.ptr as *mut c_void);
                }
                self.ptr = null_mut();
            }
        }
    }
}

/// Safe RAII wrapper for `cl_mem` device VRAM allocations.
pub struct ClBuffer<T: Copy> {
    api: &'static OpenClApi,
    raw: ClMem,
    len: usize,
    byte_len: usize,
    _marker: core::marker::PhantomData<T>,
}

impl<T: Copy> ClBuffer<T> {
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

    #[inline]
    pub fn raw(&self) -> ClMem {
        self.raw
    }
}

impl<T: Copy> Drop for ClBuffer<T> {
    fn drop(&mut self) {
        unsafe {
            if !self.raw.is_null() {
                let _ = (self.api.release_mem_object)(self.raw);
                self.raw = null_mut();
            }
        }
    }
}

/// Safe RAII wrapper for `cl_program`.
pub struct ClProgramGuard {
    api: &'static OpenClApi,
    device: ClDeviceId,
    raw: ClProgram,
}

impl ClProgramGuard {
    pub fn create_kernel(&self, name: &str) -> Result<ClKernelGuard, String> {
        let mut c_name = Vec::with_capacity(name.len() + 1);
        c_name.extend_from_slice(name.as_bytes());
        c_name.push(0);
        unsafe {
            let mut err: i32 = 0;
            let raw = (self.api.create_kernel)(self.raw, c_name.as_ptr(), &mut err);
            if raw.is_null() || err != CL_SUCCESS {
                return Err(format!(
                    "clCreateKernel(`{name}`) failed: {} ({err})",
                    cl_error_name(err)
                ));
            }
            Ok(ClKernelGuard {
                api: self.api,
                raw,
            })
        }
    }

    /// Extracts the compiled device binary ISA via `clGetProgramInfo(CL_PROGRAM_BINARIES)`.
    pub fn extract_binary(&self) -> Result<Vec<u8>, String> {
        let get_info = self
            .api
            .get_program_info
            .ok_or_else(|| "clGetProgramInfo unavailable in OpenCL ICD".to_string())?;
        unsafe {
            let mut num_devs: u32 = 0;
            check_cl(
                get_info(
                    self.raw,
                    CL_PROGRAM_NUM_DEVICES,
                    size_of::<u32>(),
                    (&mut num_devs as *mut u32) as *mut c_void,
                    null_mut(),
                ),
                "clGetProgramInfo(NUM_DEVICES)",
            )?;
            let n = num_devs as usize;
            if n == 0 {
                return Err("Program has 0 associated devices".to_string());
            }

            let mut devs = vec![null_mut(); n];
            check_cl(
                get_info(
                    self.raw,
                    CL_PROGRAM_DEVICES,
                    n * size_of::<ClDeviceId>(),
                    devs.as_mut_ptr() as *mut c_void,
                    null_mut(),
                ),
                "clGetProgramInfo(DEVICES)",
            )?;

            let mut sizes = vec![0usize; n];
            check_cl(
                get_info(
                    self.raw,
                    CL_PROGRAM_BINARY_SIZES,
                    n * size_of::<usize>(),
                    sizes.as_mut_ptr() as *mut c_void,
                    null_mut(),
                ),
                "clGetProgramInfo(BINARY_SIZES)",
            )?;

            let target_idx = devs.iter().position(|&d| d == self.device).unwrap_or(0);
            if sizes[target_idx] == 0 {
                return Err("Driver returned 0-byte program binary".to_string());
            }

            let mut bufs: Vec<Vec<u8>> = sizes.iter().map(|&sz| vec![0u8; sz]).collect();
            let mut ptrs: Vec<*mut u8> = bufs
                .iter_mut()
                .map(|b| {
                    if b.is_empty() {
                        null_mut()
                    } else {
                        b.as_mut_ptr()
                    }
                })
                .collect();

            check_cl(
                get_info(
                    self.raw,
                    CL_PROGRAM_BINARIES,
                    n * size_of::<*mut u8>(),
                    ptrs.as_mut_ptr() as *mut c_void,
                    null_mut(),
                ),
                "clGetProgramInfo(BINARIES)",
            )?;

            Ok(bufs.swap_remove(target_idx))
        }
    }
}

impl Drop for ClProgramGuard {
    fn drop(&mut self) {
        unsafe {
            if !self.raw.is_null() {
                let _ = (self.api.release_program)(self.raw);
                self.raw = null_mut();
            }
        }
    }
}

/// Safe RAII wrapper for `cl_kernel`.
pub struct ClKernelGuard {
    api: &'static OpenClApi,
    raw: ClKernel,
}

impl ClKernelGuard {
    /// Binds a `ClBuffer<T>` argument at `index`.
    pub fn set_arg_buffer<T: Copy>(&self, index: u32, buf: &ClBuffer<T>) -> Result<(), String> {
        let handle = buf.raw;
        let st = unsafe {
            (self.api.set_kernel_arg)(
                self.raw,
                index,
                size_of::<ClMem>(),
                (&handle as *const ClMem) as *const c_void,
            )
        };
        check_cl(st, "clSetKernelArg(cl_mem)")
    }

    /// Binds an OpenCL 2.0/3.0 `ClSvmBuffer<T>` pointer directly via `clSetKernelArgSVMPointer`.
    pub fn set_arg_svm_buffer<T: Copy>(
        &self,
        index: u32,
        svm: &ClSvmBuffer<T>,
    ) -> Result<(), String> {
        let set_svm = self
            .api
            .set_kernel_arg_svm_pointer
            .ok_or_else(|| "clSetKernelArgSVMPointer unavailable in OpenCL ICD".to_string())?;
        let st = unsafe { set_svm(self.raw, index, svm.ptr as *const c_void) };
        check_cl(st, "clSetKernelArgSVMPointer")
    }

    /// Binds a plain value argument (`u32`, `i32`, `f32`, etc.) at `index`.
    pub fn set_arg_val<T: Copy>(&self, index: u32, val: T) -> Result<(), String> {
        let st = unsafe {
            (self.api.set_kernel_arg)(
                self.raw,
                index,
                size_of::<T>(),
                (&val as *const T) as *const c_void,
            )
        };
        check_cl(st, "clSetKernelArg(scalar)")
    }

    /// Allocates `byte_size` bytes of dynamic `__local` scratch memory for kernel argument `index`.
    pub fn set_arg_local(&self, index: u32, byte_size: usize) -> Result<(), String> {
        let st = unsafe { (self.api.set_kernel_arg)(self.raw, index, byte_size, null()) };
        check_cl(st, "clSetKernelArg(__local)")
    }
}

impl Drop for ClKernelGuard {
    fn drop(&mut self) {
        unsafe {
            if !self.raw.is_null() {
                let _ = (self.api.release_kernel)(self.raw);
                self.raw = null_mut();
            }
        }
    }
}

/// Safe RAII wrapper for `cl_event` supporting hardware nanosecond kernel profiling.
pub struct ClEventGuard {
    api: &'static OpenClApi,
    raw: ClEvent,
}

impl ClEventGuard {
    /// Raw underlying `cl_event` handle for passing in `wait_events` slices.
    #[inline]
    pub fn raw(&self) -> ClEvent {
        self.raw
    }

    #[inline]
    pub fn wait(&self) -> Result<(), String> {
        let st = unsafe { (self.api.wait_for_events)(1, &self.raw) };
        check_cl(st, "clWaitForEvents")
    }

    /// Queries exact hardware GPU execution duration (`END - START`) in nanoseconds
    /// using `CL_PROFILING_COMMAND_START` and `CL_PROFILING_COMMAND_END`.
    pub fn hardware_elapsed_ns(&self) -> Result<u64, String> {
        self.wait()?;
        unsafe {
            let mut start_ns: u64 = 0;
            let mut end_ns: u64 = 0;
            let st1 = (self.api.get_event_profiling_info)(
                self.raw,
                CL_PROFILING_COMMAND_START,
                size_of::<u64>(),
                (&mut start_ns as *mut u64) as *mut c_void,
                null_mut(),
            );
            check_cl(st1, "clGetEventProfilingInfo(START)")?;
            let st2 = (self.api.get_event_profiling_info)(
                self.raw,
                CL_PROFILING_COMMAND_END,
                size_of::<u64>(),
                (&mut end_ns as *mut u64) as *mut c_void,
                null_mut(),
            );
            check_cl(st2, "clGetEventProfilingInfo(END)")?;
            Ok(end_ns.saturating_sub(start_ns))
        }
    }
}

impl Drop for ClEventGuard {
    fn drop(&mut self) {
        unsafe {
            if !self.raw.is_null() {
                let _ = (self.api.release_event)(self.raw);
                self.raw = null_mut();
            }
        }
    }
}
