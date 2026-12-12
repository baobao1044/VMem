// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Dynamic Zero-Link `OpenCL.dll` / `libOpenCL.so.1` Runtime FFI & Safe RAII Wrappers (OpenCL 1.2).
//!
//! Loads `OpenCL.dll` (via Win32 `LoadLibraryA` + `GetProcAddress`) on Windows or `libOpenCL.so.1`
//! (via POSIX `dlopen` + `dlsym`) on Linux/Unix dynamically at runtime
//! with zero `.lib` link dependencies and zero external crates. Wraps all OpenCL handles
//! (`cl_context`, `cl_command_queue`, `cl_mem`, `cl_program`, `cl_kernel`, `cl_event`)
//! in deterministic `Drop` types so GPU VRAM is always released immediately.

use core::ffi::c_void;
use core::mem::{size_of, transmute_copy};
use core::ptr::{null, null_mut};
use std::sync::OnceLock;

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

// OpenCL 1.2 constants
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
pub const CL_DEVICE_HOST_UNIFIED_MEMORY: u32 = 0x1035;
pub const CL_DEVICE_OPENCL_C_VERSION: u32 = 0x103D;
pub const CL_DEVICE_BOARD_NAME_AMD: u32 = 0x4038;

// cl_context_properties
pub const CL_CONTEXT_PLATFORM: isize = 0x1084;

// cl_command_queue_properties
pub const CL_QUEUE_PROFILING_ENABLE: u64 = 1 << 1; // 2

// cl_mem_flags
pub const CL_MEM_READ_WRITE: u64 = 1 << 0;
pub const CL_MEM_WRITE_ONLY: u64 = 1 << 1;
pub const CL_MEM_READ_ONLY: u64 = 1 << 2;
pub const CL_MEM_COPY_HOST_PTR: u64 = 1 << 5;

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
type FnCreateProgramWithSource = unsafe extern "system" fn(
    ClContext,
    u32,
    *const *const u8,
    *const usize,
    *mut i32,
) -> ClProgram;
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

/// Dynamically resolved OpenCL 1.2 dispatch table (25 entry points) from `OpenCL.dll` / `libOpenCL.so.1`.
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
    pub create_program_with_source: FnCreateProgramWithSource,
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
}

#[cfg(any(windows, unix))]
unsafe fn load_sym<T: Copy>(module: HModule, nul_terminated_name: &[u8]) -> Result<T, String> {
    #[cfg(windows)]
    let sym = unsafe { GetProcAddress(module, nul_terminated_name.as_ptr()) };
    #[cfg(unix)]
    let sym = unsafe { dlsym(module, nul_terminated_name.as_ptr()) };

    if sym.is_null() {
        let printable = core::str::from_utf8(&nul_terminated_name[..nul_terminated_name.len() - 1])
            .unwrap_or("<unknown>");
        #[cfg(windows)]
        return Err(format!(
            "GetProcAddress failed for OpenCL symbol `{printable}`"
        ));
        #[cfg(unix)]
        return Err(format!("dlsym failed for OpenCL symbol `{printable}`"));
    }
    Ok(unsafe { transmute_copy(&sym) })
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
            create_program_with_source: load_sym(module, b"clCreateProgramWithSource\0")?,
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
        })
    }
}

static OPENCL_API: OnceLock<Result<OpenClApi, String>> = OnceLock::new();

/// Loads `OpenCL.dll` (Windows) or `libOpenCL.so.1` (Linux/Unix) once for the lifetime of the
/// process and resolves OpenCL 1.2 entry points.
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

/// Discovered OpenCL GPU hardware descriptor.
#[derive(Clone, Debug)]
pub struct GpuInfo {
    pub platform_name: String,
    pub device_name: String,
    pub vendor_name: String,
    pub opencl_c_version: String,
    pub driver_version: String,
    pub global_mem_bytes: u64,
    pub max_mem_alloc_bytes: u64,
    pub local_mem_bytes: u64,
    pub compute_units: u32,
    pub max_clock_mhz: u32,
    pub max_work_group_size: usize,
    pub is_discrete: bool,
    pub(crate) platform_id: usize,
    pub(crate) device_id: usize,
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

fn query_device_scalar<T: Copy + Default>(api: &OpenClApi, device: ClDeviceId, param: u32) -> T {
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
            val
        } else {
            T::default()
        }
    }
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
                let host_unified: u32 =
                    query_device_scalar(api, dev, CL_DEVICE_HOST_UNIFIED_MEMORY);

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

                let lower_dev = device_name.to_ascii_lowercase();
                let lower_ven = vendor_name.to_ascii_lowercase();
                let named_discrete = lower_ven.contains("nvidia")
                    || lower_dev.contains("nvidia")
                    || lower_dev.contains("tesla")
                    || lower_dev.contains("geforce")
                    || lower_dev.contains("rtx")
                    || lower_dev.contains("a100")
                    || lower_dev.contains("l4")
                    || lower_dev.contains("radeon")
                    || vendor_id == 0x10DE;

                let is_discrete = if named_discrete {
                    true
                } else if host_unified == CL_TRUE {
                    false
                } else if host_unified == CL_FALSE && vendor_id != 0x8086 {
                    true
                } else {
                    !lower_dev.contains("uhd") && !lower_dev.contains("hd graphics")
                };

                gpus.push(GpuInfo {
                    platform_name: platform_name.clone(),
                    device_name,
                    vendor_name,
                    opencl_c_version,
                    driver_version,
                    global_mem_bytes,
                    max_mem_alloc_bytes,
                    local_mem_bytes,
                    compute_units,
                    max_clock_mhz,
                    max_work_group_size,
                    is_discrete,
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

/// Safe RAII wrapper for `cl_context` + `cl_command_queue` (`CL_QUEUE_PROFILING_ENABLE`).
pub struct GpuContext {
    api: &'static OpenClApi,
    pub info: GpuInfo,
    device: ClDeviceId,
    context: ClContext,
    queue: ClCommandQueue,
}

impl GpuContext {
    /// Creates an isolated OpenCL context and hardware-profiled command queue on `gpu`.
    pub fn new(gpu: &GpuInfo) -> Result<Self, String> {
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
            let queue = (api.create_command_queue)(
                context,
                device,
                CL_QUEUE_PROFILING_ENABLE,
                &mut q_err,
            );
            if queue.is_null() || q_err != CL_SUCCESS {
                let _ = (api.release_context)(context);
                return Err(format!(
                    "clCreateCommandQueue(CL_QUEUE_PROFILING_ENABLE) failed on `{}`: {} ({q_err})",
                    gpu.device_name,
                    cl_error_name(q_err)
                ));
            }

            Ok(Self {
                api,
                info: gpu.clone(),
                device,
                context,
                queue,
            })
        }
    }

    #[inline]
    pub fn finish(&self) -> Result<(), String> {
        let st = unsafe { (self.api.finish)(self.queue) };
        check_cl(st, "clFinish")
    }

    #[inline]
    pub fn flush(&self) -> Result<(), String> {
        let st = unsafe { (self.api.flush)(self.queue) };
        check_cl(st, "clFlush")
    }

    /// Compiles strict OpenCL C 1.2 source code for this GPU, returning the full
    /// `CL_PROGRAM_BUILD_LOG` in `Err(String)` if compilation fails.
    pub fn build_program(&self, source: &str, options: &str) -> Result<ClProgramGuard, String> {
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

    /// Allocates a device VRAM buffer and uploads `data` immediately.
    pub fn upload_slice<T: Copy>(&self, flags: u64, data: &[T]) -> Result<ClBuffer<T>, String> {
        let buf = self.alloc_buffer::<T>(flags, data.len())?;
        if !data.is_empty() {
            self.write_buffer(&buf, data)?;
        }
        Ok(buf)
    }

    /// Blocking host-to-VRAM upload into an existing `ClBuffer<T>`.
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
        let st = unsafe {
            (self.api.enqueue_write_buffer)(
                self.queue,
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

    /// Blocking VRAM-to-host readback from `ClBuffer<T>`.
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
        let st = unsafe {
            (self.api.enqueue_read_buffer)(
                self.queue,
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

    /// Enqueues a 1D NDRange kernel and returns a RAII `ClEventGuard` for hardware GPU profiling.
    pub fn enqueue_1d(
        &self,
        kernel: &ClKernelGuard,
        global_work_size: usize,
        local_work_size: usize,
    ) -> Result<ClEventGuard, String> {
        let mut raw_event: ClEvent = null_mut();
        let st = unsafe {
            (self.api.enqueue_nd_range_kernel)(
                self.queue,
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

    /// Enqueues a 1D NDRange kernel on the in-order queue with zero `cl_event` allocation/profiling overhead.
    pub fn enqueue_1d_fast(
        &self,
        kernel: &ClKernelGuard,
        global_work_size: usize,
        local_work_size: usize,
    ) -> Result<(), String> {
        let st = unsafe {
            (self.api.enqueue_nd_range_kernel)(
                self.queue,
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

    /// Non-blocking (`CL_FALSE`) host-to-VRAM sub-buffer write pipelined onto this in-order command queue.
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
        let byte_offset = elem_offset * size_of::<T>();
        let st = (self.api.enqueue_write_buffer)(
            self.queue,
            buf.raw,
            0, // CL_FALSE: pipelined into in-order command buffer without WDDM round-trip stall!
            byte_offset,
            bytes,
            data.as_ptr() as *const c_void,
            0,
            null(),
            null_mut(),
        );
        if st != 0 {
            let _ = self.finish();
        }
        check_cl(st, "clEnqueueWriteBuffer(async)")
    }
}

impl Drop for GpuContext {
    fn drop(&mut self) {
        unsafe {
            if !self.queue.is_null() {
                let _ = (self.api.finish)(self.queue);
                let _ = (self.api.release_command_queue)(self.queue);
                self.queue = null_mut();
            }
            if !self.context.is_null() {
                let _ = (self.api.release_context)(self.context);
                self.context = null_mut();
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
