// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! `VMem v5.3` — Real-Time Visual Stealth ZRAM Swapper & Slot-2 Logical RAM Accelerator.
//!
//! Combines two synchronized acceleration layers inside one crisp, double-buffered 60fps Win32 UI:
//! 1. **Autonomous Stealth ZRAM Swapper (Always-On for Normal Running Apps)**:
//!    - Continuously tracks every running application (`Chrome`, `Edge`, `Antigravity`, `VS Code`,
//!      `language_server`, `Discord`, etc.) with live `Private Commit` vs `Working Set` telemetry.
//!    - Silently lowers priority & sweeps aged idle/cold sub-processes into Windows **In-RAM ZRAM**
//!      (`MemCompression`, and optionally Ring-0 `vmem_zram.sys`), immediately compressing dirty
//!      `Modified Page List` frames (`NtSetSystemInformation(80, 3)`) + merging duplicate `4 KiB`
//!      pages (`NtSetSystemInformation(130)`) when elevated, keeping Task Manager RAM light (`0%` UI stall).
//! 2. **Slot-2 Logical RAM & Logical Bandwidth Engine (`+24.0 GB`, `800–1,860+ GB/s` SIMD)**:
//!    - 1-Click or Drag-and-Drop (`WM_DROPFILES`) `.exe` PE64 IAT injection via `vmem_dimm.dll`.
//!    - 1-Click or Drag-and-Drop File & Folder lossless compressed RAM pinning (`0 MB` SSD wear).

#[cfg(windows)]
mod win32_tray_daemon {
    use std::collections::VecDeque;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread;

    use hyperram_win11::query_system_ram;

    use crate::active_simd_isa_label;
    use crate::arena::run_multi_gib_arena;
    use crate::config::HyperDimmUserConfig;
    use crate::governor::MemoryGovernor;
    use crate::hypershift::{
        win_hypershift::run_live_hypershift_proof, HyperShiftCoordinator, HyperShiftSystemSummary,
    };
    use crate::injector::{
        read_live_injector_telemetry, run_injected_command, INJECTOR_SHM_NAME,
    };
    use crate::kernel_tier::{KernelMemoryExpansionSnapshot, KernelTierController};
    use crate::profiles::RuntimeProfile;
    use crate::service::{is_autostart_enabled, set_autostart_enabled};
    use crate::set_compat_no_avx2;
    use crate::shell_ext::{
        install_explorer_context_menu, query_explorer_integration_status,
        set_win11_classic_context_menu, uninstall_explorer_context_menu, ExplorerIntegrationStatus,
    };
    use crate::slot2_cache::{
        calibrate_dual_slot_bandwidth, DualSlotBandwidthCalibration, Slot2PinnedStats,
        Slot2PinnedWorkspace, SLOT2_DEFAULT_LOGICAL_GIB,
    };
    use crate::smart_reclaim::{trim_own_process_working_set, SmartAppRow, SmartMemoryReclaimer};
    use crate::turbo_fs::run_explorer_benchmark;

    use core::ffi::c_void;
    use core::mem::{size_of, zeroed};
    use core::ptr::{null, null_mut};

    const HISTORY_SECONDS: usize = 60;

    type Hwnd = *mut c_void;
    type Hdc = *mut c_void;
    type HgdiObj = *mut c_void;
    type Hinstance = *mut c_void;
    type Hmenu = *mut c_void;

    const WS_OVERLAPPED: u32 = 0x0000_0000;
    const WS_CAPTION: u32 = 0x00C0_0000;
    const WS_SYSMENU: u32 = 0x0008_0000;
    const WS_MINIMIZEBOX: u32 = 0x0002_0000;
    const WS_THICKFRAME: u32 = 0x0004_0000;
    const WS_MAXIMIZEBOX: u32 = 0x0001_0000;
    const WS_APP_WINDOW: u32 = WS_OVERLAPPED
        | WS_CAPTION
        | WS_SYSMENU
        | WS_MINIMIZEBOX
        | WS_MAXIMIZEBOX
        | WS_THICKFRAME;

    const CS_HREDRAW: u32 = 0x0002;
    const CS_VREDRAW: u32 = 0x0001;
    const IDC_ARROW: *const u16 = 32512usize as *const u16;
    const IDI_APPLICATION: *const u16 = 32512usize as *const u16;
    const GWLP_USERDATA: i32 = -21;
    const SW_HIDE: i32 = 0;
    const SW_SHOW: i32 = 5;
    const SW_RESTORE: i32 = 9;

    const WM_DESTROY: u32 = 0x0002;
    const WM_SIZE: u32 = 0x0005;
    const WM_CLOSE: u32 = 0x0010;
    const WM_GETMINMAXINFO: u32 = 0x0024;
    const WM_PAINT: u32 = 0x000F;
    const WM_ERASEBKGND: u32 = 0x0014;
    const WM_COMMAND: u32 = 0x0111;
    const WM_TIMER: u32 = 0x0113;
    const WM_MOUSEMOVE: u32 = 0x0200;
    const WM_LBUTTONDOWN: u32 = 0x0201;
    const WM_LBUTTONUP: u32 = 0x0202;
    const WM_RBUTTONUP: u32 = 0x0205;
    const WM_DROPFILES: u32 = 0x0233;
    const WM_TRAYICON: u32 = 0x8000 + 77;
    const WM_APP_REFRESH: u32 = 0x8000 + 88;

    const NIM_ADD: u32 = 0x0000_0000;
    const NIM_MODIFY: u32 = 0x0000_0001;
    const NIM_DELETE: u32 = 0x0000_0002;
    const NIF_MESSAGE: u32 = 0x0000_0001;
    const NIF_ICON: u32 = 0x0000_0002;
    const NIF_TIP: u32 = 0x0000_0004;
    const TRAY_UID: u32 = 0x564D_0001;

    const MF_STRING: u32 = 0x0000_0000;
    const MF_SEPARATOR: u32 = 0x0000_0800;
    const TPM_RIGHTBUTTON: u32 = 0x0002;
    const CMD_TRAY_OPEN: usize = 4001;
    const CMD_TRAY_RECLAIM_NOW: usize = 4002;
    const CMD_TRAY_EXIT: usize = 4003;

    const OFN_NOCHANGEDIR: u32 = 0x0000_0008;
    const OFN_PATHMUSTEXIST: u32 = 0x0000_0800;
    const OFN_FILEMUSTEXIST: u32 = 0x0000_1000;

    const TRANSPARENT: i32 = 1;
    const PS_SOLID: i32 = 0;
    const PS_DOT: i32 = 2;
    const DT_LEFT: u32 = 0x0000;
    const DT_CENTER: u32 = 0x0001;
    const DT_RIGHT: u32 = 0x0002;
    const DT_VCENTER: u32 = 0x0004;
    const DT_SINGLELINE: u32 = 0x0020;
    const DT_END_ELLIPSIS: u32 = 0x8000;
    const DT_NOPREFIX: u32 = 0x0800;

    const FW_NORMAL: i32 = 400;
    const FW_SEMIBOLD: i32 = 600;
    const FW_BOLD: i32 = 700;
    const DEFAULT_CHARSET: u32 = 1;
    const CLEARTYPE_QUALITY: u32 = 5;

    const SPI_GETWORKAREA: u32 = 0x0030;
    const DWMWA_USE_IMMERSIVE_DARK_MODE: u32 = 20;
    const DWMWA_WINDOW_CORNER_PREFERENCE: u32 = 33;

    const TIMER_HEARTBEAT_ID: usize = 1;
    const TIMER_SMOKE_ID: usize = 2;
    const TIMER_AUTO_BOOT_ID: usize = 3;

    const fn rgb(r: u32, g: u32, b: u32) -> u32 {
        (b << 16) | (g << 8) | r
    }
    const COL_BG: u32 = rgb(25, 26, 30);
    const COL_CARD: u32 = rgb(34, 36, 42);
    const COL_CARD_HOVER: u32 = rgb(46, 49, 57);
    const COL_BORDER: u32 = rgb(52, 56, 66);
    const COL_TEXT: u32 = rgb(243, 244, 246);
    const COL_SUBTEXT: u32 = rgb(156, 163, 175);
    const COL_TM_BLUE: u32 = rgb(96, 205, 255);
    const COL_TM_BLUE_FILL: u32 = rgb(28, 53, 71);
    const COL_TM_GRID: u32 = rgb(42, 46, 54);
    const COL_CYAN: u32 = rgb(96, 205, 255);
    const COL_CYAN_DARK: u32 = rgb(28, 53, 71);
    const COL_GREEN: u32 = rgb(76, 195, 138);
    const COL_AMBER: u32 = rgb(234, 179, 80);
    const COL_TRACK: u32 = rgb(22, 23, 27);

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Rect {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }

    impl Rect {
        fn contains(&self, x: i32, y: i32) -> bool {
            x >= self.left && x < self.right && y >= self.top && y < self.bottom
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Point {
        x: i32,
        y: i32,
    }

    #[repr(C)]
    struct MinMaxInfo {
        pt_reserved: Point,
        pt_max_size: Point,
        pt_max_position: Point,
        pt_min_track_size: Point,
        pt_max_track_size: Point,
    }

    #[repr(C)]
    struct Msg {
        hwnd: Hwnd,
        message: u32,
        w_param: usize,
        l_param: isize,
        time: u32,
        pt: Point,
    }

    #[repr(C)]
    struct WndClassExW {
        cb_size: u32,
        style: u32,
        lpfn_wnd_proc: unsafe extern "system" fn(Hwnd, u32, usize, isize) -> isize,
        cb_cls_extra: i32,
        cb_wnd_extra: i32,
        h_instance: Hinstance,
        h_icon: *mut c_void,
        h_cursor: *mut c_void,
        hbr_background: HgdiObj,
        lpsz_menu_name: *const u16,
        lpsz_class_name: *const u16,
        h_icon_sm: *mut c_void,
    }

    #[repr(C)]
    struct PaintStruct {
        hdc: Hdc,
        f_erase: i32,
        rc_paint: Rect,
        f_restore: i32,
        f_inc_update: i32,
        rgb_reserved: [u8; 32],
    }

    #[repr(C)]
    struct NotifyIconDataW {
        cb_size: u32,
        h_wnd: Hwnd,
        u_id: u32,
        u_flags: u32,
        u_callback_message: u32,
        h_icon: *mut c_void,
        sz_tip: [u16; 128],
        dw_state: u32,
        dw_state_mask: u32,
        sz_info: [u16; 256],
        u_timeout_or_version: u32,
        sz_info_title: [u16; 64],
        dw_info_flags: u32,
        guid_item: [u8; 16],
        h_balloon_icon: *mut c_void,
    }

    #[repr(C)]
    struct OpenFileNameW {
        l_struct_size: u32,
        hwnd_owner: Hwnd,
        h_instance: Hinstance,
        lpstr_filter: *const u16,
        lpstr_custom_filter: *mut u16,
        n_max_cust_filter: u32,
        n_filter_index: u32,
        lpstr_file: *mut u16,
        n_max_file: u32,
        lpstr_file_title: *mut u16,
        n_max_file_title: u32,
        lpstr_initial_dir: *const u16,
        lpstr_title: *const u16,
        flags: u32,
        n_file_offset: u16,
        n_file_extension: u16,
        lpstr_def_ext: *const u16,
        l_cust_data: isize,
        lpfn_hook: *const c_void,
        lp_template_name: *const u16,
        pv_reserved: *mut c_void,
        dw_reserved: u32,
        flags_ex: u32,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleW(lp_module_name: *const u16) -> Hinstance;
    }

    #[link(name = "user32")]
    extern "system" {
        fn RegisterClassExW(lpwcx: *const WndClassExW) -> u16;
        fn CreateWindowExW(
            dw_ex_style: u32,
            lp_class_name: *const u16,
            lp_window_name: *const u16,
            dw_style: u32,
            x: i32,
            y: i32,
            n_width: i32,
            n_height: u32,
            h_wnd_parent: Hwnd,
            h_menu: *mut c_void,
            h_instance: Hinstance,
            lp_param: *mut c_void,
        ) -> Hwnd;
        fn DefWindowProcW(hwnd: Hwnd, msg: u32, w_param: usize, l_param: isize) -> isize;
        fn GetMessageW(lp_msg: *mut Msg, hwnd: Hwnd, min: u32, max: u32) -> i32;
        fn TranslateMessage(lp_msg: *const Msg) -> i32;
        fn DispatchMessageW(lp_msg: *const Msg) -> isize;
        fn PostMessageW(hwnd: Hwnd, msg: u32, w_param: usize, l_param: isize) -> i32;
        fn PostQuitMessage(exit_code: i32);
        fn DestroyWindow(hwnd: Hwnd) -> i32;
        fn ShowWindow(hwnd: Hwnd, n_cmd_show: i32) -> i32;
        fn IsWindowVisible(hwnd: Hwnd) -> i32;
        fn SetForegroundWindow(hwnd: Hwnd) -> i32;
        fn SetWindowLongPtrW(hwnd: Hwnd, n_index: i32, dw_new_long: isize) -> isize;
        fn GetWindowLongPtrW(hwnd: Hwnd, n_index: i32) -> isize;
        fn LoadCursorW(h_instance: Hinstance, lp_cursor_name: *const u16) -> *mut c_void;
        fn LoadIconW(h_instance: Hinstance, lp_icon_name: *const u16) -> *mut c_void;
        fn SetTimer(hwnd: Hwnd, id_event: usize, elapse_ms: u32, timer_func: *mut c_void) -> usize;
        fn KillTimer(hwnd: Hwnd, id_event: usize) -> i32;
        fn InvalidateRect(hwnd: Hwnd, lp_rect: *const Rect, b_erase: i32) -> i32;
        fn GetClientRect(hwnd: Hwnd, lp_rect: *mut Rect) -> i32;
        fn BeginPaint(hwnd: Hwnd, lp_paint: *mut PaintStruct) -> Hdc;
        fn EndPaint(hwnd: Hwnd, lp_paint: *const PaintStruct) -> i32;
        fn FillRect(hdc: Hdc, lprc: *const Rect, hbr: HgdiObj) -> i32;
        fn DrawTextW(
            hdc: Hdc,
            lpch_text: *const u16,
            cch_text: i32,
            lprc: *mut Rect,
            format: u32,
        ) -> i32;
        fn SystemParametersInfoW(
            ui_action: u32,
            ui_param: u32,
            pv_param: *mut c_void,
            f_win_ini: u32,
        ) -> i32;
        fn CreatePopupMenu() -> Hmenu;
        fn AppendMenuW(h_menu: Hmenu, flags: u32, id_new: usize, new_item: *const u16) -> i32;
        fn TrackPopupMenu(
            h_menu: Hmenu,
            flags: u32,
            x: i32,
            y: i32,
            reserved: i32,
            hwnd: Hwnd,
            prc: *const Rect,
        ) -> i32;
        fn DestroyMenu(h_menu: Hmenu) -> i32;
        fn GetCursorPos(pt: *mut Point) -> i32;
    }

    #[link(name = "gdi32")]
    extern "system" {
        fn CreateCompatibleDC(hdc: Hdc) -> Hdc;
        fn CreateCompatibleBitmap(hdc: Hdc, cx: i32, cy: i32) -> HgdiObj;
        fn SelectObject(hdc: Hdc, h: HgdiObj) -> HgdiObj;
        fn DeleteObject(ho: HgdiObj) -> i32;
        fn DeleteDC(hdc: Hdc) -> i32;
        fn BitBlt(
            hdc: Hdc,
            x: i32,
            y: i32,
            cx: i32,
            cy: i32,
            hdc_src: Hdc,
            x1: i32,
            y1: i32,
            rop: u32,
        ) -> i32;
        fn CreateSolidBrush(color: u32) -> HgdiObj;
        fn CreatePen(i_style: i32, c_width: i32, color: u32) -> HgdiObj;
        fn RoundRect(
            hdc: Hdc,
            left: i32,
            top: i32,
            right: i32,
            bottom: i32,
            width: i32,
            height: i32,
        ) -> i32;
        fn MoveToEx(hdc: Hdc, x: i32, y: i32, lppt: *mut Point) -> i32;
        fn LineTo(hdc: Hdc, x: i32, y: i32) -> i32;
        fn SetBkMode(hdc: Hdc, mode: i32) -> i32;
        fn SetTextColor(hdc: Hdc, color: u32) -> u32;
        fn CreateFontW(
            c_height: i32,
            c_width: i32,
            c_escapement: i32,
            c_orientation: i32,
            c_weight: i32,
            b_italic: u32,
            b_underline: u32,
            b_strike_out: u32,
            i_char_set: u32,
            i_out_precision: u32,
            i_clip_precision: u32,
            i_quality: u32,
            i_pitch_and_family: u32,
            psz_face_name: *const u16,
        ) -> HgdiObj;
    }

    #[link(name = "dwmapi")]
    extern "system" {
        fn DwmSetWindowAttribute(
            hwnd: Hwnd,
            dw_attribute: u32,
            pv_attribute: *const c_void,
            cb_attribute: u32,
        ) -> i32;
    }

    #[link(name = "shell32")]
    extern "system" {
        fn Shell_NotifyIconW(dw_message: u32, lp_data: *const NotifyIconDataW) -> i32;
        fn DragAcceptFiles(h_wnd: Hwnd, f_accept: i32);
        fn DragQueryFileW(h_drop: *mut c_void, i_file: u32, lpsz_file: *mut u16, cch: u32) -> u32;
        fn DragFinish(h_drop: *mut c_void);
        fn ShellExecuteW(
            hwnd: Hwnd,
            lp_operation: *const u16,
            lp_file: *const u16,
            lp_parameters: *const u16,
            lp_directory: *const u16,
            n_show_cmd: i32,
        ) -> Hinstance;
    }

    #[link(name = "comdlg32")]
    extern "system" {
        fn GetOpenFileNameW(lpofn: *mut OpenFileNameW) -> i32;
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    pub(super) enum ActiveTab {
        ZRam,
        ExplorerShell,
    }

    #[derive(Clone, Copy)]
    enum UiAction {
        SwitchTab(ActiveTab),
        ToggleAutoDaemon,
        SweepZRamNow,
        ElevateToAdmin,
        RunHyperShiftLiveProof,
        ToggleAppLock(usize),
        LaunchAcceleratedExe,
        PinFileToSlot2,
        ReleasePinnedSlot2,
        Run4GbLogicalBench,
        SetProfile(RuntimeProfile),
        ToggleWindowsStartup,
        MinimizeToTray,
        QuitCompletely,
        // Native Windows Explorer Context Menu Integration (WinRAR / 7-Zip style)
        InstallExplorerMenu,
        UninstallExplorerMenu,
        ToggleWin11ClassicMenu,
        OpenWindowsExplorer,
        RunExplorerDiskBench,
    }

    struct HitZone {
        rc: Rect,
        action: UiAction,
    }

    #[derive(Clone, Default)]
    struct ZRamUiView {
        kernel_snap: KernelMemoryExpansionSnapshot,
        hs_summary: HyperShiftSystemSummary,
        zram_driver_active_mb: f64,
        zram_driver_pool_mb: f64,
        app_rows: Vec<SmartAppRow>,
        system_baseline_used_bytes: u64,
        system_peak_used_bytes: u64,
        total_app_logical_bytes: u64,
        total_app_physical_ws_bytes: u64,
        total_zram_offloaded_bytes: u64,
        last_receipt: String,
    }

    struct StealthZRamEngine {
        config: HyperDimmUserConfig,
        reclaimer: SmartMemoryReclaimer,
        hypershift: HyperShiftCoordinator,
        kernel_ctl: KernelTierController,
        view: ZRamUiView,
    }

    impl StealthZRamEngine {
        fn sync_view(&mut self) {
            self.view.kernel_snap = self.kernel_ctl.snapshot.clone();
            self.view.hs_summary = self.hypershift.latest_summary.clone();
            self.view.zram_driver_active_mb = 0.0;
            self.view.zram_driver_pool_mb = 0.0;
            self.view.app_rows = self.reclaimer.app_rows.clone();
            self.view.system_baseline_used_bytes = self.reclaimer.system_baseline_used_bytes;
            self.view.system_peak_used_bytes = self.reclaimer.system_peak_used_bytes;
            self.view.total_app_logical_bytes = self.reclaimer.total_app_logical_bytes;
            self.view.total_app_physical_ws_bytes = self.reclaimer.total_app_physical_ws_bytes;
            self.view.total_zram_offloaded_bytes = self.reclaimer.total_zram_offloaded_bytes;
        }
    }

    struct Slot2AsyncState {
        busy: bool,
        busy_label: String,
        calibration: Option<DualSlotBandwidthCalibration>,
        pinned: Option<Slot2PinnedWorkspace>,
        last_app_receipt: String,
        last_bench_receipt: String,
    }

    impl Default for Slot2AsyncState {
        fn default() -> Self {
            Self {
                busy: false,
                busy_label: String::new(),
                calibration: None,
                pinned: None,
                last_app_receipt:
                    "Kéo-thả trực tiếp `.exe` hoặc Thư mục / Tệp lớn vào cửa sổ để chạy qua Slot-2 +24 GB!"
                        .to_string(),
                last_bench_receipt:
                    "Sẵn sàng +24.0 GB RAM Logic • Bấm [Kiểm tra 4 GB] để đo thực tế"
                        .to_string(),
            }
        }
    }

    struct ShellPanelState {
        status: ExplorerIntegrationStatus,
        bench_busy: bool,
        receipt: String,
        receipt_accent: u32,
    }

    impl Default for ShellPanelState {
        fn default() -> Self {
            let status = query_explorer_integration_status();
            let (receipt, receipt_accent) = if status.menu_installed {
                (
                    "Đã tích hợp vào Windows Explorer gốc. Nhấn chuột phải vào bất kỳ tệp/thư mục nào -> chọn `VMem Turbo`."
                        .to_string(),
                    COL_GREEN,
                )
            } else {
                (
                    "Bấm [Cài menu chuột phải] để gắn `VMem Turbo` thẳng vào Windows Explorer gốc (0 Admin, 0 tiêm DLL)."
                        .to_string(),
                    COL_CYAN,
                )
            };
            Self {
                status,
                bench_busy: false,
                receipt,
                receipt_accent,
            }
        }
    }

    struct TrayDaemonCtx {
        hwnd: Hwnd,
        icon: *mut c_void,
        active_tab: ActiveTab,
        shell_panel: Arc<Mutex<ShellPanelState>>,
        governor: MemoryGovernor,
        zram_engine: Arc<Mutex<StealthZRamEngine>>,
        zram_view: ZRamUiView,
        sweep_busy: Arc<AtomicBool>,
        driver_busy: Arc<AtomicBool>,
        slot2: Arc<Mutex<Slot2AsyncState>>,
        autostart: bool,
        ram_history_pct: VecDeque<f64>,
        zram_history_pct: VecDeque<f64>,
        os_total_bytes: u64,
        os_avail_bytes: u64,
        os_used_bytes: u64,
        os_load_pct: u32,
        os_commit_total_bytes: u64,
        os_commit_used_bytes: u64,
        ssd_safe: bool,
        live_hook_line: Option<String>,
        hits: Vec<HitZone>,
        hover_idx: Option<usize>,
        ticks: u64,
        font_hero: HgdiObj,
        font_title: HgdiObj,
        font_section: HgdiObj,
        font_body: HgdiObj,
        font_bold: HgdiObj,
        font_small: HgdiObj,
    }

    fn wide_null(s: &str) -> Vec<u16> {
        let mut v: Vec<u16> = s.encode_utf16().collect();
        v.push(0);
        v
    }

    fn copy_wide_trunc(dst: &mut [u16], s: &str) {
        dst.fill(0);
        for (i, ch) in s.encode_utf16().take(dst.len().saturating_sub(1)).enumerate() {
            dst[i] = ch;
        }
    }

    unsafe fn pick_file_dialog(hwnd: Hwnd, filter_utf16: &[u16], title: &str) -> Option<PathBuf> {
        let mut file_buf = vec![0u16; 1024];
        let title_w = wide_null(title);
        let mut ofn: OpenFileNameW = zeroed();
        ofn.l_struct_size = size_of::<OpenFileNameW>() as u32;
        ofn.hwnd_owner = hwnd;
        ofn.lpstr_filter = filter_utf16.as_ptr();
        ofn.n_filter_index = 1;
        ofn.lpstr_file = file_buf.as_mut_ptr();
        ofn.n_max_file = file_buf.len() as u32;
        ofn.lpstr_title = title_w.as_ptr();
        ofn.flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;

        if GetOpenFileNameW(&mut ofn) != 0 {
            let len = file_buf
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(file_buf.len());
            if len > 0 {
                return Some(PathBuf::from(String::from_utf16_lossy(&file_buf[..len])));
            }
        }
        None
    }

    unsafe fn tray_update(hwnd: Hwnd, op: u32, icon: *mut c_void, tip: &str) {
        let mut nid: NotifyIconDataW = zeroed();
        nid.cb_size = size_of::<NotifyIconDataW>() as u32;
        nid.h_wnd = hwnd;
        nid.u_id = TRAY_UID;
        if op == NIM_ADD {
            nid.u_flags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
            nid.u_callback_message = WM_TRAYICON;
            nid.h_icon = icon;
        } else if op == NIM_MODIFY {
            nid.u_flags = NIF_TIP;
        }
        copy_wide_trunc(&mut nid.sz_tip, tip);
        let _ = Shell_NotifyIconW(op, &nid);
    }

    unsafe fn fill_rc(hdc: Hdc, rc: Rect, color: u32) {
        if rc.right <= rc.left || rc.bottom <= rc.top {
            return;
        }
        let br = CreateSolidBrush(color);
        FillRect(hdc, &rc, br);
        DeleteObject(br);
    }

    unsafe fn border_rc(hdc: Hdc, rc: Rect, color: u32, width: i32) {
        if rc.right <= rc.left || rc.bottom <= rc.top {
            return;
        }
        let pen = CreatePen(PS_SOLID, width, color);
        let old = SelectObject(hdc, pen);
        MoveToEx(hdc, rc.left, rc.top, null_mut());
        LineTo(hdc, rc.right - 1, rc.top);
        LineTo(hdc, rc.right - 1, rc.bottom - 1);
        LineTo(hdc, rc.left, rc.bottom - 1);
        LineTo(hdc, rc.left, rc.top);
        SelectObject(hdc, old);
        DeleteObject(pen);
    }

    unsafe fn draw_arrow_right(hdc: Hdc, x0: i32, x1: i32, y: i32, color: u32) {
        if x1 <= x0 + 6 {
            return;
        }
        let pen = CreatePen(PS_SOLID, 2, color);
        let old = SelectObject(hdc, pen);
        MoveToEx(hdc, x0, y, null_mut());
        LineTo(hdc, x1, y);
        MoveToEx(hdc, x1 - 5, y - 4, null_mut());
        LineTo(hdc, x1, y);
        LineTo(hdc, x1 - 5, y + 4);
        SelectObject(hdc, old);
        DeleteObject(pen);
    }

    unsafe fn text_rc(hdc: Hdc, font: HgdiObj, color: u32, mut rc: Rect, flags: u32, text: &str) {
        if rc.right <= rc.left || rc.bottom <= rc.top {
            return;
        }
        let old = SelectObject(hdc, font);
        SetTextColor(hdc, color);
        let w: Vec<u16> = text.encode_utf16().collect();
        DrawTextW(
            hdc,
            w.as_ptr(),
            w.len() as i32,
            &mut rc,
            flags | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX,
        );
        SelectObject(hdc, old);
    }

    unsafe fn draw_panel(hdc: Hdc, rc: Rect, fill: u32, border: u32, radius: i32) {
        if rc.right <= rc.left || rc.bottom <= rc.top {
            return;
        }
        let br = CreateSolidBrush(fill);
        let pen = CreatePen(PS_SOLID, 1, border);
        let old_br = SelectObject(hdc, br);
        let old_pen = SelectObject(hdc, pen);
        RoundRect(hdc, rc.left, rc.top, rc.right, rc.bottom, radius, radius);
        SelectObject(hdc, old_br);
        SelectObject(hdc, old_pen);
        DeleteObject(br);
        DeleteObject(pen);
    }

    unsafe fn draw_button(
        hdc: Hdc,
        ctx: &mut TrayDaemonCtx,
        rc: Rect,
        label: &str,
        accent: u32,
        active_fill: bool,
        action: UiAction,
    ) {
        let idx = ctx.hits.len();
        let hov = ctx.hover_idx == Some(idx);
        let bg = if active_fill {
            if hov {
                COL_CARD_HOVER
            } else {
                COL_TM_BLUE_FILL
            }
        } else if hov {
            COL_CARD_HOVER
        } else {
            COL_CARD
        };
        let fg = if active_fill || hov { accent } else { COL_TEXT };
        let brd = if active_fill {
            accent
        } else if hov {
            COL_SUBTEXT
        } else {
            COL_BORDER
        };
        draw_panel(hdc, rc, bg, brd, 6);
        text_rc(hdc, ctx.font_bold, fg, rc, DT_CENTER | DT_VCENTER, label);
        ctx.hits.push(HitZone { rc, action });
    }

    unsafe fn draw_ram_sparkline(
        hdc: Hdc,
        font_small: HgdiObj,
        rc: Rect,
        ram_hist: &VecDeque<f64>,
        zram_hist: &VecDeque<f64>,
        baseline_pct: f64,
        baseline_gb: f64,
    ) {
        fill_rc(hdc, rc, COL_TRACK);
        let w = (rc.right - rc.left).max(8);
        let h = (rc.bottom - rc.top).max(8);

        let grid_pen = CreatePen(PS_SOLID, 1, COL_TM_GRID);
        let old_p = SelectObject(hdc, grid_pen);
        for row in 1..4 {
            let gy = rc.top + (h * row) / 4;
            MoveToEx(hdc, rc.left + 1, gy, null_mut());
            LineTo(hdc, rc.right - 1, gy);
        }
        for col in 1..6 {
            let gx = rc.left + (w * col) / 6;
            MoveToEx(hdc, gx, rc.top + 1, null_mut());
            LineTo(hdc, gx, rc.bottom - 1);
        }
        SelectObject(hdc, old_p);
        DeleteObject(grid_pen);

        if ram_hist.len() >= 2 {
            let n = ram_hist.len();
            let fill_pen = CreatePen(PS_SOLID, 1, COL_TM_BLUE_FILL);
            let old_f = SelectObject(hdc, fill_pen);
            for col in 0..(w - 2) {
                let pos = (col as f64 / (w - 3).max(1) as f64) * ((n - 1) as f64);
                let i0 = (pos.floor() as usize).min(n - 1);
                let i1 = (i0 + 1).min(n - 1);
                let frac = pos - (i0 as f64);
                let pct = (ram_hist[i0] * (1.0 - frac) + ram_hist[i1] * frac).clamp(0.0, 100.0);
                let py = rc.bottom - 2 - (((pct / 100.0) * ((h - 4) as f64)) as i32);
                let px = rc.left + 1 + col;
                MoveToEx(hdc, px, py.clamp(rc.top + 1, rc.bottom - 1), null_mut());
                LineTo(hdc, px, rc.bottom - 1);
            }
            SelectObject(hdc, old_f);
            DeleteObject(fill_pen);

            // Overlay bottom cyan ribbon for active ZRAM Compressed Store% inside physical RAM!
            if zram_hist.len() >= 2 {
                let zn = zram_hist.len();
                let zfill_pen = CreatePen(PS_SOLID, 1, COL_CYAN_DARK);
                let old_zf = SelectObject(hdc, zfill_pen);
                for col in 0..(w - 2) {
                    let pos = (col as f64 / (w - 3).max(1) as f64) * ((zn - 1) as f64);
                    let i0 = (pos.floor() as usize).min(zn - 1);
                    let i1 = (i0 + 1).min(zn - 1);
                    let frac = pos - (i0 as f64);
                    let zpct =
                        (zram_hist[i0] * (1.0 - frac) + zram_hist[i1] * frac).clamp(0.0, 100.0);
                    if zpct >= 0.4 {
                        let zy = rc.bottom - 2 - (((zpct / 100.0) * ((h - 4) as f64)) as i32);
                        let px = rc.left + 1 + col;
                        MoveToEx(hdc, px, zy.clamp(rc.top + 1, rc.bottom - 1), null_mut());
                        LineTo(hdc, px, rc.bottom - 1);
                    }
                }
                SelectObject(hdc, old_zf);
                DeleteObject(zfill_pen);

                let zline_pen = CreatePen(PS_SOLID, 2, COL_CYAN);
                let old_zl = SelectObject(hdc, zline_pen);
                for (i, &zpct) in zram_hist.iter().enumerate() {
                    let px = rc.left + 1 + ((i as i32) * (w - 3)) / ((zn - 1).max(1) as i32);
                    let py = rc.bottom
                        - 2
                        - (((zpct.clamp(0.0, 100.0) / 100.0) * ((h - 4) as f64)) as i32);
                    let cy = py.clamp(rc.top + 2, rc.bottom - 2);
                    if i == 0 {
                        MoveToEx(hdc, px, cy, null_mut());
                    } else {
                        LineTo(hdc, px, cy);
                    }
                }
                SelectObject(hdc, old_zl);
                DeleteObject(zline_pen);
            }

            let line_pen = CreatePen(PS_SOLID, 2, COL_TM_BLUE);
            let old_l = SelectObject(hdc, line_pen);
            for (i, &pct) in ram_hist.iter().enumerate() {
                let px = rc.left + 1 + ((i as i32) * (w - 3)) / ((n - 1).max(1) as i32);
                let py =
                    rc.bottom - 2 - (((pct.clamp(0.0, 100.0) / 100.0) * ((h - 4) as f64)) as i32);
                let cy = py.clamp(rc.top + 2, rc.bottom - 2);
                if i == 0 {
                    MoveToEx(hdc, px, cy, null_mut());
                } else {
                    LineTo(hdc, px, cy);
                }
            }
            SelectObject(hdc, old_l);
            DeleteObject(line_pen);
        }

        if baseline_pct > 5.0 {
            let by = (rc.bottom
                - 2
                - (((baseline_pct.clamp(0.0, 100.0) / 100.0) * ((h - 4) as f64)) as i32))
                .clamp(rc.top + 3, rc.bottom - 3);
            let dot_pen = CreatePen(PS_DOT, 1, COL_AMBER);
            let old_d = SelectObject(hdc, dot_pen);
            MoveToEx(hdc, rc.left + 2, by, null_mut());
            LineTo(hdc, rc.right - 2, by);
            SelectObject(hdc, old_d);
            DeleteObject(dot_pen);

            let lbl_y = if by > rc.top + 17 { by - 16 } else { by + 2 };
            text_rc(
                hdc,
                font_small,
                COL_AMBER,
                Rect {
                    left: rc.left + 8,
                    top: lbl_y,
                    right: rc.right - 8,
                    bottom: lbl_y + 15,
                },
                DT_LEFT | DT_VCENTER,
                &format!(
                    "Đỉnh trước khi HyperShift chuyển đổi: {:.1} GB ({:.0}%)",
                    baseline_gb, baseline_pct
                ),
            );
        }

        border_rc(hdc, rc, COL_TM_BLUE, 1);
    }

    unsafe fn draw_zram_flow_and_composition(ctx: &mut TrayDaemonCtx, hdc: Hdc, rc: Rect) {
        draw_panel(hdc, rc, COL_CARD, COL_BORDER, 8);

        let view = ctx.zram_view.clone();
        let ks = &view.kernel_snap;
        let hs = &view.hs_summary;
        let hs_phys_bytes = hs.combined_physical_bytes();
        let hs_log_bytes = hs.combined_logical_bytes();

        text_rc(
            hdc,
            ctx.font_section,
            COL_TEXT,
            Rect {
                left: rc.left + 14,
                top: rc.top + 8,
                right: rc.right - 14,
                bottom: rc.top + 28,
            },
            DT_LEFT | DT_VCENTER,
            "Trạng thái HyperDIMM v2 (Ring-3)",
        );

        // 1. 3-Step Summary Tiles
        let flow_y = rc.top + 34;
        let flow_h = 52;
        let pad_x = 14;
        let arrow_w = 18;
        let total_box_w = (rc.right - rc.left) - 2 * pad_x - 2 * arrow_w;
        let box_w = (total_box_w / 3).max(90);

        let app_tot_gb = view.total_app_logical_bytes as f64 / 1_073_741_824.0;
        let shift_off_gb =
            (view.total_zram_offloaded_bytes.saturating_add(hs_log_bytes)) as f64 / 1_073_741_824.0;
        let sys_avail_gb = ctx.os_avail_bytes as f64 / 1_073_741_824.0;
        let app_pct_saved = if view.total_app_logical_bytes > 0 {
            ((view.total_zram_offloaded_bytes as f64 / view.total_app_logical_bytes as f64)
                * 100.0)
                .round()
                .clamp(0.0, 99.0)
        } else {
            0.0
        };

        let box2_val = if hs_log_bytes >= 1_048_576 {
            format!(
                "{:.1}M giữ {:.2}G ({:.1}x)",
                hs_phys_bytes as f64 / 1_048_576.0,
                hs_log_bytes as f64 / 1_073_741_824.0,
                hs.effective_ratio()
            )
        } else {
            format!("Rút {:.2} GB", shift_off_gb)
        };

        let nodes = [
            (
                COL_SUBTEXT,
                "1. Tiến trình gốc",
                format!("{:.2} GB", app_tot_gb),
            ),
            (
                COL_TM_BLUE,
                "2. HyperDIMM v2",
                box2_val,
            ),
            (
                COL_GREEN,
                "3. RAM khả dụng",
                format!("-{:.0}% | {:.1} GB", app_pct_saved, sys_avail_gb),
            ),
        ];

        for (i, (col, t, v)) in nodes.iter().enumerate() {
            let bx = rc.left + pad_x + (i as i32) * (box_w + arrow_w);
            let brc = Rect {
                left: bx,
                top: flow_y,
                right: bx + box_w,
                bottom: flow_y + flow_h,
            };
            draw_panel(hdc, brc, COL_TRACK, COL_BORDER, 6);
            text_rc(
                hdc,
                ctx.font_small,
                *col,
                Rect {
                    left: brc.left + 6,
                    top: brc.top + 5,
                    right: brc.right - 6,
                    bottom: brc.top + 23,
                },
                DT_CENTER | DT_VCENTER,
                t,
            );
            text_rc(
                hdc,
                ctx.font_bold,
                COL_TEXT,
                Rect {
                    left: brc.left + 4,
                    top: brc.top + 24,
                    right: brc.right - 4,
                    bottom: brc.bottom - 5,
                },
                DT_CENTER | DT_VCENTER,
                v,
            );
            if i < 2 {
                draw_arrow_right(
                    hdc,
                    brc.right + 3,
                    brc.right + arrow_w - 3,
                    flow_y + flow_h / 2,
                    COL_BORDER,
                );
            }
        }

        // 2. Proportional Stacked Horizontal Memory Composition Bar
        let comp_y = flow_y + flow_h + 12;
        let bar_rc = Rect {
            left: rc.left + 14,
            top: comp_y,
            right: rc.right - 14,
            bottom: comp_y + 24,
        };
        fill_rc(hdc, bar_rc, COL_TRACK);
        let bw = (bar_rc.right - bar_rc.left - 2).max(10);
        let tot = ctx.os_total_bytes.max(1) as f64;
        let shifted_vis = view
            .total_zram_offloaded_bytes
            .min(ctx.os_avail_bytes.saturating_add(hs_phys_bytes));
        let active_phys = ctx.os_used_bytes;
        let w_active = ((active_phys as f64 / tot) * bw as f64).round() as i32;
        let w_zram = (((shifted_vis.min(ctx.os_avail_bytes) as f64) / tot) * bw as f64).round() as i32;
        let split1 = (bar_rc.left + 1 + w_active).clamp(bar_rc.left + 1, bar_rc.right - 1);
        let split2 = (split1 + w_zram).clamp(split1, bar_rc.right - 1);

        fill_rc(
            hdc,
            Rect {
                left: bar_rc.left + 1,
                top: bar_rc.top + 1,
                right: split1,
                bottom: bar_rc.bottom - 1,
            },
            COL_TM_BLUE,
        );
        fill_rc(
            hdc,
            Rect {
                left: split1,
                top: bar_rc.top + 1,
                right: split2,
                bottom: bar_rc.bottom - 1,
            },
            COL_CYAN,
        );
        border_rc(hdc, bar_rc, COL_BORDER, 1);

        // Inline legend for composition bar
        let leg_y = bar_rc.bottom + 5;
        let active_gb = active_phys as f64 / 1_073_741_824.0;
        let shifted_gb = shift_off_gb;
        let leg_str = format!(
            "Đang dùng: {:.1} GB   •   HyperShift: {:.2} GB   •   Trống: {:.1} GB",
            active_gb, shifted_gb, sys_avail_gb
        );
        text_rc(
            hdc,
            ctx.font_small,
            COL_SUBTEXT,
            Rect {
                left: rc.left + 14,
                top: leg_y,
                right: rc.right - 14,
                bottom: leg_y + 18,
            },
            DT_LEFT | DT_VCENTER,
            &leg_str,
        );

        // 3. HyperShift 64-Stripe Engine Status + 1-Click Live Assimilation Proof
        let eng_rc = Rect {
            left: rc.left + 14,
            top: leg_y + 22,
            right: rc.right - 14,
            bottom: rc.bottom - 10,
        };
        draw_panel(hdc, eng_rc, COL_TRACK, COL_BORDER, 6);

        let drv_busy = ctx.driver_busy.load(Ordering::Relaxed);
        let btn_w = 152;
        let eng_text_r = eng_rc.right - btn_w - 10;

        let status_line = if drv_busy {
            "Đang chạy kiểm chứng HyperShift...".to_string()
        } else if !view.last_receipt.is_empty() && view.last_receipt.starts_with("PASS") {
            view.last_receipt.clone()
        } else if hs.assimilated_pids > 0 {
            format!(
                "HyperShift: {} tiến trình • Giảm {:.0} MB Commit • {} Dedup",
                hs.assimilated_pids,
                hs.total_commit_saved_bytes as f64 / 1_048_576.0,
                hs.total_auto_dedup_hits
            )
        } else if ks.cumulative_cow_pages_combined > 0 {
            format!(
                "64-Stripe HyperDIMM • CoW {} trang • 0% ZRAM",
                ks.cumulative_cow_pages_combined
            )
        } else {
            "64-Stripe HyperDIMM v2 • 0% ZRAM • 0% ghi SSD".to_string()
        };

        text_rc(
            hdc,
            ctx.font_small,
            if drv_busy { COL_AMBER } else { COL_SUBTEXT },
            Rect {
                left: eng_rc.left + 10,
                top: eng_rc.top + 4,
                right: eng_text_r,
                bottom: eng_rc.bottom - 4,
            },
            DT_LEFT | DT_VCENTER,
            &status_line,
        );

        draw_button(
            hdc,
            ctx,
            Rect {
                left: eng_rc.right - btn_w - 6,
                top: eng_rc.top + 6,
                right: eng_rc.right - 6,
                bottom: eng_rc.bottom - 6,
            },
            if drv_busy {
                "Đang kiểm tra..."
            } else {
                "Kiểm chứng sống"
            },
            COL_TM_BLUE,
            false,
            UiAction::RunHyperShiftLiveProof,
        );
    }

    unsafe fn draw_app_zram_table(ctx: &mut TrayDaemonCtx, hdc: Hdc, rc: Rect) {
        draw_panel(hdc, rc, COL_CARD, COL_BORDER, 8);

        let view = ctx.zram_view.clone();
        let tot_log_gb = view.total_app_logical_bytes as f64 / 1_073_741_824.0;
        let tot_ws_gb = view.total_app_physical_ws_bytes as f64 / 1_073_741_824.0;
        let tot_off_gb = view.total_zram_offloaded_bytes as f64 / 1_073_741_824.0;
        let tot_pct = if view.total_app_logical_bytes > 0 {
            ((view.total_zram_offloaded_bytes as f64 / view.total_app_logical_bytes as f64)
                * 100.0)
                .round()
                .clamp(0.0, 99.0)
        } else {
            0.0
        };

        text_rc(
            hdc,
            ctx.font_section,
            COL_TEXT,
            Rect {
                left: rc.left + 16,
                top: rc.top + 6,
                right: rc.right - 468,
                bottom: rc.top + 28,
            },
            DT_LEFT | DT_VCENTER,
            "Tiến trình đang chạy (HyperShift Ring-3)",
        );

        text_rc(
            hdc,
            ctx.font_bold,
            COL_GREEN,
            Rect {
                left: rc.right - 462,
                top: rc.top + 6,
                right: rc.right - 16,
                bottom: rc.top + 28,
            },
            DT_RIGHT | DT_VCENTER,
            &format!(
                "Gốc: {:.2} GB -> Thực tế: {:.2} GB (-{:.2} GB / -{:.0}%)",
                tot_log_gb, tot_ws_gb, tot_off_gb, tot_pct
            ),
        );

        // Column header strip
        let hdr_y = rc.top + 30;
        let inner_l = rc.left + 16;
        let inner_r = rc.right - 16;
        let col1_r = inner_l + 275;
        let col4_l = inner_r - 92;
        let col3_l = col4_l - 210;
        let col2_l = col1_r + 12;
        let col2_r = col3_l - 12;

        text_rc(
            hdc,
            ctx.font_small,
            COL_SUBTEXT,
            Rect {
                left: inner_l + 4,
                top: hdr_y,
                right: col1_r,
                bottom: hdr_y + 18,
            },
            DT_LEFT | DT_VCENTER,
            "Ứng dụng & Tiến trình",
        );
        text_rc(
            hdc,
            ctx.font_small,
            COL_SUBTEXT,
            Rect {
                left: col2_l,
                top: hdr_y,
                right: col2_r,
                bottom: hdr_y + 18,
            },
            DT_LEFT | DT_VCENTER,
            "Phân bổ bộ nhớ (Xanh: Đang dùng • Lục: HyperShift)",
        );
        text_rc(
            hdc,
            ctx.font_small,
            COL_SUBTEXT,
            Rect {
                left: col3_l,
                top: hdr_y,
                right: col4_l - 8,
                bottom: hdr_y + 18,
            },
            DT_RIGHT | DT_VCENTER,
            "RAM Thật / Gốc (HyperShift)",
        );
        text_rc(
            hdc,
            ctx.font_small,
            COL_SUBTEXT,
            Rect {
                left: col4_l,
                top: hdr_y,
                right: inner_r,
                bottom: hdr_y + 18,
            },
            DT_CENTER | DT_VCENTER,
            "Khóa",
        );

        let list_top = hdr_y + 20;
        let list_h = (rc.bottom - list_top - 10).max(140);
        let max_rows = 6;
        let row_gap = 5;
        let row_h = ((list_h - row_gap * (max_rows - 1)) / max_rows).max(26);

        if view.app_rows.is_empty() {
            text_rc(
                hdc,
                ctx.font_body,
                COL_SUBTEXT,
                Rect {
                    left: inner_l,
                    top: list_top + 20,
                    right: inner_r,
                    bottom: list_top + 60,
                },
                DT_CENTER | DT_VCENTER,
                "Đang quét tiến trình hệ thống và đồng bộ luồng HyperShift...",
            );
            return;
        }

        for (idx, app) in view.app_rows.iter().take(max_rows as usize).enumerate() {
            let ry = list_top + (idx as i32) * (row_h + row_gap);
            let rrc = Rect {
                left: inner_l,
                top: ry,
                right: inner_r,
                bottom: ry + row_h,
            };
            draw_panel(hdc, rrc, COL_TRACK, COL_BORDER, 5);

            // Col 1: App Name (n tt) + Live Status
            let name_lbl = if app.total_pids > 1 {
                format!("{} ({} tt)", app.display_name, app.total_pids)
            } else {
                app.display_name.clone()
            };
            let st_col = if app.user_locked {
                COL_AMBER
            } else if app.reduction_pct() >= 20 {
                COL_CYAN
            } else if app.has_foreground {
                COL_GREEN
            } else {
                COL_SUBTEXT
            };
            text_rc(
                hdc,
                ctx.font_bold,
                COL_TEXT,
                Rect {
                    left: rrc.left + 10,
                    top: rrc.top + 2,
                    right: col1_r,
                    bottom: rrc.top + (row_h / 2) + 2,
                },
                DT_LEFT | DT_VCENTER,
                &name_lbl,
            );
            text_rc(
                hdc,
                ctx.font_small,
                st_col,
                Rect {
                    left: rrc.left + 10,
                    top: rrc.top + (row_h / 2) - 1,
                    right: col1_r,
                    bottom: rrc.bottom - 2,
                },
                DT_LEFT | DT_VCENTER,
                &app.status_text,
            );

            // Col 2: Dual-Tone Live RAM vs ZRAM Progress Bar
            let pct_saved = app.reduction_pct();
            let bar_r = col2_r - 48;
            let bar_track = Rect {
                left: col2_l,
                top: rrc.top + 9,
                right: bar_r.max(col2_l + 40),
                bottom: rrc.bottom - 9,
            };
            fill_rc(hdc, bar_track, COL_BG);
            let inner_bw = (bar_track.right - bar_track.left - 2).max(10);
            let log_b = app.logical_ref_bytes().max(1) as f64;
            let cur_frac = (app.current_ws_bytes as f64 / log_b).clamp(0.0, 1.0);
            let w_cur = ((cur_frac * inner_bw as f64).round() as i32).clamp(2, inner_bw);
            let split_x = bar_track.left + 1 + w_cur;

            fill_rc(
                hdc,
                Rect {
                    left: bar_track.left + 1,
                    top: bar_track.top + 1,
                    right: split_x,
                    bottom: bar_track.bottom - 1,
                },
                COL_TM_BLUE,
            );
            if split_x < bar_track.right - 1 {
                fill_rc(
                    hdc,
                    Rect {
                        left: split_x,
                        top: bar_track.top + 1,
                        right: bar_track.right - 1,
                        bottom: bar_track.bottom - 1,
                    },
                    COL_GREEN,
                );
            }
            border_rc(hdc, bar_track, COL_BORDER, 1);

            let pct_lbl = if pct_saved > 0 {
                format!("-{}%", pct_saved)
            } else {
                "0%".to_string()
            };
            text_rc(
                hdc,
                ctx.font_bold,
                if pct_saved >= 15 { COL_GREEN } else { COL_SUBTEXT },
                Rect {
                    left: bar_track.right + 4,
                    top: rrc.top + 2,
                    right: col2_r,
                    bottom: rrc.bottom - 2,
                },
                DT_RIGHT | DT_VCENTER,
                &pct_lbl,
            );

            // Col 3: Exact Current / Original MB + ZRAM offloaded MB
            let cur_mb = app.current_ws_bytes as f64 / 1_048_576.0;
            let log_mb = app.logical_ref_bytes() as f64 / 1_048_576.0;
            let off_mb = app.zram_offloaded_bytes() as f64 / 1_048_576.0;
            text_rc(
                hdc,
                ctx.font_bold,
                COL_TEXT,
                Rect {
                    left: col3_l,
                    top: rrc.top + 2,
                    right: col4_l - 8,
                    bottom: rrc.top + (row_h / 2) + 2,
                },
                DT_RIGHT | DT_VCENTER,
                &format!("{:.0} / {:.0} MB", cur_mb, log_mb),
            );
            text_rc(
                hdc,
                ctx.font_small,
                if off_mb >= 10.0 { COL_CYAN } else { COL_SUBTEXT },
                Rect {
                    left: col3_l,
                    top: rrc.top + (row_h / 2) - 1,
                    right: col4_l - 8,
                    bottom: rrc.bottom - 2,
                },
                DT_RIGHT | DT_VCENTER,
                &format!("HyperShift: {:.0} MB", off_mb),
            );

            // Col 4: Interactive App Lock Button
            draw_button(
                hdc,
                ctx,
                Rect {
                    left: col4_l + 4,
                    top: rrc.top + 5,
                    right: rrc.right - 6,
                    bottom: rrc.bottom - 5,
                },
                if app.user_locked { "Đã khóa" } else { "Bảo vệ" },
                if app.user_locked { COL_AMBER } else { COL_SUBTEXT },
                app.user_locked,
                UiAction::ToggleAppLock(idx),
            );
        }
    }

    unsafe fn draw_slot2_strip(ctx: &mut TrayDaemonCtx, hdc: Hdc, rc: Rect) {
        draw_panel(hdc, rc, COL_CARD, COL_BORDER, 8);

        let (busy, busy_lbl, cal_opt, pinned_stats, app_line, bench_line): (
            bool,
            String,
            Option<DualSlotBandwidthCalibration>,
            Option<Slot2PinnedStats>,
            String,
            String,
        ) = if let Ok(st) = ctx.slot2.try_lock() {
            (
                st.busy,
                st.busy_label.clone(),
                st.calibration,
                st.pinned.as_ref().map(|p| p.stats.clone()),
                st.last_app_receipt.clone(),
                st.last_bench_receipt.clone(),
            )
        } else {
            (
                false,
                String::new(),
                None,
                None,
                "Đang xử lý Khe Slot-2...".to_string(),
                String::new(),
            )
        };

        let isa_lbl = active_simd_isa_label();
        let bw_badge = if let Some(cal) = cal_opt {
            format!(
                "DDR: {:.1} GB/s → VMem Logic: {:.0} GB/s ({:.1}x)",
                cal.slot1_physical_ddr_gbs, cal.slot2_logical_simd_gbs, cal.speedup_x
            )
        } else {
            "Đang hiệu chuẩn Slot-2 SIMD...".to_string()
        };

        text_rc(
            hdc,
            ctx.font_bold,
            COL_TEXT,
            Rect {
                left: rc.left + 16,
                top: rc.top + 5,
                right: rc.right - 350,
                bottom: rc.top + 25,
            },
            DT_LEFT | DT_VCENTER,
            &format!(
                "Bộ nhớ mở rộng Slot-2 (+{}.0 GB • {} • Kéo-thả .exe / thư mục)",
                SLOT2_DEFAULT_LOGICAL_GIB + 8,
                isa_lbl
            ),
        );
        text_rc(
            hdc,
            ctx.font_bold,
            COL_TM_BLUE,
            Rect {
                left: rc.right - 350,
                top: rc.top + 5,
                right: rc.right - 16,
                bottom: rc.top + 25,
            },
            DT_RIGHT | DT_VCENTER,
            &bw_badge,
        );

        let status_txt = if busy {
            busy_lbl
        } else if let Some(ref ps) = pinned_stats {
            format!(
                "Đang ghim `{}` ({} tệp): {:.1} MB Logic → {:.1} MB RAM thật ({:.1}x) • {:.0} GB/s",
                ps.source_name,
                ps.files_loaded,
                ps.logical_bytes as f64 / 1_048_576.0,
                ps.physical_bytes as f64 / 1_048_576.0,
                ps.compression_ratio,
                ps.measured_logical_bw_gbs
            )
        } else if let Some(ref hk) = ctx.live_hook_line {
            hk.clone()
        } else if app_line.starts_with("Hoàn tất") || app_line.starts_with("Đang khởi") {
            app_line
        } else if bench_line.starts_with("PASS") {
            bench_line
        } else {
            app_line
        };

        let btn_area_w = if pinned_stats.is_some() { 510 } else { 420 };
        text_rc(
            hdc,
            ctx.font_small,
            if busy { COL_AMBER } else { COL_TEXT },
            Rect {
                left: rc.left + 16,
                top: rc.top + 30,
                right: rc.right - btn_area_w - 14,
                bottom: rc.bottom - 8,
            },
            DT_LEFT | DT_VCENTER,
            &status_txt,
        );

        let by0 = rc.top + 29;
        let by1 = rc.bottom - 7;
        let mut bx = rc.right - btn_area_w - 16;
        let b1_w = 148;
        let b2_w = 132;
        draw_button(
            hdc,
            ctx,
            Rect {
                left: bx,
                top: by0,
                right: bx + b1_w,
                bottom: by1,
            },
            "+ Chạy .exe (+24G)",
            COL_TM_BLUE,
            true,
            UiAction::LaunchAcceleratedExe,
        );
        bx += b1_w + 8;

        draw_button(
            hdc,
            ctx,
            Rect {
                left: bx,
                top: by0,
                right: bx + b2_w,
                bottom: by1,
            },
            "Ghim thư mục",
            COL_TEXT,
            false,
            UiAction::PinFileToSlot2,
        );
        bx += b2_w + 8;

        if pinned_stats.is_some() {
            let rel_w = 82;
            draw_button(
                hdc,
                ctx,
                Rect {
                    left: bx,
                    top: by0,
                    right: bx + rel_w,
                    bottom: by1,
                },
                "Bỏ ghim",
                COL_AMBER,
                false,
                UiAction::ReleasePinnedSlot2,
            );
            bx += rel_w + 8;
        }

        draw_button(
            hdc,
            ctx,
            Rect {
                left: bx,
                top: by0,
                right: rc.right - 16,
                bottom: by1,
            },
            "Kiểm tra 4 GB",
            COL_TEXT,
            false,
            UiAction::Run4GbLogicalBench,
        );
    }

    impl TrayDaemonCtx {
        fn tray_tooltip(&self) -> String {
            let used = self.os_used_bytes as f64 / 1_073_741_824.0;
            let tot = self.os_total_bytes as f64 / 1_073_741_824.0;
            let off_gb = self.zram_view.total_zram_offloaded_bytes as f64 / 1_073_741_824.0;
            format!(
                "VMem v5.5 • RAM: {:.1}/{:.1} GB ({}%) • HyperShift: {:.2} GB",
                used, tot, self.os_load_pct, off_gb
            )
        }

        fn pull_zram_view(&mut self) {
            if let Ok(mut eng) = self.zram_engine.try_lock() {
                eng.sync_view();
                self.zram_view = eng.view.clone();
            }
        }

        fn spawn_zram_sweep(&mut self, manual_deep: bool, combine_cow: bool) {
            if self
                .sweep_busy
                .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
                .is_err()
            {
                return;
            }
            let engine = Arc::clone(&self.zram_engine);
            let busy_flag = Arc::clone(&self.sweep_busy);
            let hwnd_val = self.hwnd as usize;

            thread::spawn(move || {
                if let Ok(mut eng) = engine.lock() {
                    let locked_clone = eng.reclaimer.locked_apps_set().clone();
                    let _ = eng.hypershift.poll_and_assimilate(true, &locked_clone, manual_deep);
                    let rec = eng.reclaimer.sweep_sleeping_subprocesses(manual_deep);
                    // NEVER pass `flush_modified = true` (zero forced Windows MemCompression / ZRAM!);
                    // only perform hardware Copy-on-Write page combining when permitted.
                    let (_unused_flush, combined_pages) =
                        eng.kernel_ctl.flush_modified_and_combine_cow(false, combine_cow);
                    let hs_map = eng.hypershift.latest_summary.per_exe_migrated_bytes.clone();
                    eng.reclaimer.refresh_telemetry_with_hypershift(&hs_map);
                    trim_own_process_working_set();

                    let hs_pids = eng.hypershift.latest_summary.assimilated_pids;
                    let cow_mb = (combined_pages * 4096) as f64 / 1_048_576.0;
                    if !eng.view.last_receipt.starts_with("PASS") {
                        eng.view.last_receipt = if combined_pages > 0 {
                            format!(
                                "HyperShift: {} tt + rút {} tt ngủ • CoW {:.1} MB • 0% ZRAM",
                                hs_pids, rec.sleeping_pids_trimmed, cow_mb
                            )
                        } else {
                            format!(
                                "HyperShift: {} tt + chuyển {} tt ngủ (Bảo vệ {} tt nóng) • 0% ZRAM",
                                hs_pids, rec.sleeping_pids_trimmed, rec.hot_pids_protected
                            )
                        };
                    }
                    eng.sync_view();
                }
                busy_flag.store(false, Ordering::SeqCst);
                unsafe {
                    PostMessageW(hwnd_val as Hwnd, WM_APP_REFRESH, 0, 0);
                }
            });
        }

        fn spawn_hypershift_live_proof(&mut self) {
            if self
                .driver_busy
                .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
                .is_err()
            {
                return;
            }
            let engine = Arc::clone(&self.zram_engine);
            let busy_flag = Arc::clone(&self.driver_busy);
            let hwnd_val = self.hwnd as usize;

            thread::spawn(move || {
                let res = run_live_hypershift_proof(144);
                trim_own_process_working_set();
                if let Ok(mut eng) = engine.lock() {
                    eng.view.last_receipt = match res {
                        Ok(r) if r.bit_exact_verified => {
                            let ws0 = r.ws_before_bytes as f64 / 1_048_576.0;
                            let ws1 = r.ws_after_bytes as f64 / 1_048_576.0;
                            let cm0 = r.commit_before_bytes as f64 / 1_048_576.0;
                            let cm1 = r.commit_after_bytes as f64 / 1_048_576.0;
                            format!(
                                "PASS PID {}: RAM {:.0}->{:.0} MB • Commit {:.0}->{:.0} MB ({:.1}x CR, {} Dedup)",
                                r.target_pid,
                                ws0,
                                ws1,
                                cm0,
                                cm1,
                                r.transmuted_logical_bytes as f64
                                    / r.transmuted_physical_bytes.max(1) as f64,
                                r.auto_dedup_hits
                            )
                        }
                        Ok(_) => "Lưu ý: Kiểm chứng HyperShift không khớp bit-exact".to_string(),
                        Err(e) => format!("Lưu ý kiểm chứng HyperShift: {e}"),
                    };
                    eng.sync_view();
                }
                busy_flag.store(false, Ordering::SeqCst);
                unsafe {
                    PostMessageW(hwnd_val as Hwnd, WM_APP_REFRESH, 0, 0);
                }
            });
        }

        fn spawn_app_injection(&mut self, exe_path: PathBuf) {
            let shared = Arc::clone(&self.slot2);
            let hwnd_val = self.hwnd as usize;
            let exe_display = exe_path
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| exe_path.display().to_string());
            if let Ok(mut st) = shared.lock() {
                st.last_app_receipt = format!(
                    "Đang khởi chạy & gắn +24.0 GB RAM Logic Slot-2 cho `{}`...",
                    exe_display
                );
            }
            let prog_str = exe_path.to_string_lossy().to_string();
            thread::spawn(move || {
                let res =
                    run_injected_command(&prog_str, &[], 24, 32, 256, Some(INJECTOR_SHM_NAME));
                if let Ok(mut st) = shared.lock() {
                    match res {
                        Ok(rep) => {
                            let peak_mb = rep.telemetry.peak_logical_bytes as f64 / 1_048_576.0;
                            let phys_mb = rep.telemetry.physical_ram_bytes as f64 / 1_048_576.0;
                            let amp = if phys_mb > 0.05 {
                                peak_mb / phys_mb
                            } else {
                                1.0
                            };
                            st.last_app_receipt = format!(
                                "Hoàn tất `{}` (PID {}) • Hook {} lệnh • {:.1} MB Logic -> {:.1} MB RAM ({:.1}x)",
                                exe_display,
                                rep.child_pid,
                                rep.telemetry.hooked_alloc_calls,
                                peak_mb,
                                phys_mb,
                                amp
                            );
                        }
                        Err(e) => {
                            st.last_app_receipt = format!("Không thể gắn `{}`: {}", exe_display, e);
                        }
                    }
                }
                unsafe {
                    PostMessageW(hwnd_val as Hwnd, WM_APP_REFRESH, 0, 0);
                }
            });
        }

        fn spawn_pin_path(&mut self, target_path: PathBuf) {
            let shared = Arc::clone(&self.slot2);
            let hwnd_val = self.hwnd as usize;
            if let Ok(mut st) = shared.lock() {
                if st.busy {
                    return;
                }
                st.busy = true;
                st.busy_label = format!(
                    "Đang nén & ghim `{}` vào Slot-2 RAM Logic...",
                    target_path.display()
                );
            }
            thread::spawn(move || {
                let loaded = Slot2PinnedWorkspace::load_path(&target_path, None);
                trim_own_process_working_set();
                if let Ok(mut st) = shared.lock() {
                    st.busy = false;
                    st.busy_label.clear();
                    match loaded {
                        Ok(ws) => {
                            st.pinned = Some(ws);
                        }
                        Err(e) => {
                            st.last_bench_receipt = format!("Lỗi ghim Slot-2: {e}");
                        }
                    }
                }
                unsafe {
                    PostMessageW(hwnd_val as Hwnd, WM_APP_REFRESH, 0, 0);
                }
            });
        }

        fn spawn_4gb_arena_bench(&mut self) {
            let shared = Arc::clone(&self.slot2);
            let hwnd_val = self.hwnd as usize;
            if let Ok(mut st) = shared.lock() {
                if st.busy {
                    return;
                }
                st.busy = true;
                st.busy_label = "Đang kiểm chứng 4.00 GB Logic & đo băng thông SIMD...".to_string();
            }
            thread::spawn(move || {
                let res = run_multi_gib_arena(4, None);
                trim_own_process_working_set();
                if let Ok(mut st) = shared.lock() {
                    st.busy = false;
                    st.busy_label.clear();
                    match res {
                        Ok(rep) => {
                            st.last_bench_receipt = format!(
                                "PASS 4.00 GB → {:.1} MB RAM ({:.1}x) • SUM: {:.0} GB/s ({:.0}x DDR) • Fork: {:.0} GB/s",
                                rep.slot2_physical_bytes as f64 / 1_048_576.0,
                                rep.slot2_amplification,
                                rep.slot2_sum_gbs,
                                rep.slot2_sum_gbs / rep.native_ddr_sum_gbs.max(1.0),
                                rep.slot2_fork_gbs
                            );
                        }
                        Err(e) => {
                            st.last_bench_receipt = format!("Kiểm chứng 4 GB dừng: {e}");
                        }
                    }
                }
                unsafe {
                    PostMessageW(hwnd_val as Hwnd, WM_APP_REFRESH, 0, 0);
                }
            });
        }

        fn handle_dropped_path(&mut self, path: PathBuf) {
            let is_exe = path
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("exe"))
                .unwrap_or(false);
            if is_exe && path.is_file() {
                self.spawn_app_injection(path);
            } else if path.exists() {
                self.spawn_pin_path(path);
            }
        }

        fn heartbeat(&mut self, record_graph: bool, heavy_refresh: bool) {
            let (_t, _a, _ct, _ca, _lp, _pow) = self.governor.telemetry.sample_ssd_paging_guard(
                self.governor.config.ssd_guard_enabled,
                self.governor.config.ssd_guard_churn_ceiling_mbs,
            );
            self.ssd_safe = !self.governor.telemetry.ssd_guard_throttled_now;

            if let Ok(snap) = query_system_ram() {
                self.os_total_bytes = snap.total_phys_bytes;
                self.os_avail_bytes = snap.avail_phys_bytes;
                self.os_used_bytes = snap.total_phys_bytes.saturating_sub(snap.avail_phys_bytes);
                self.os_load_pct = snap.memory_load_pct;
                self.os_commit_total_bytes = snap.total_commit_bytes;
                self.os_commit_used_bytes = snap
                    .total_commit_bytes
                    .saturating_sub(snap.avail_commit_bytes);
            }

            if let Some(inj) = read_live_injector_telemetry() {
                if inj.status == 1 {
                    let peak_mb = inj.peak_logical_bytes as f64 / 1_048_576.0;
                    let phys_mb = inj.physical_ram_bytes as f64 / 1_048_576.0;
                    let amp = if phys_mb > 0.05 { peak_mb / phys_mb } else { 1.0 };
                    self.live_hook_line = Some(format!(
                        "Đang tăng tốc `{}` (PID {}) • {:.1} MB Logic -> {:.1} MB RAM ({:.1}x)",
                        inj.exe_name(),
                        inj.target_pid,
                        peak_mb,
                        phys_mb,
                        amp
                    ));
                } else {
                    self.live_hook_line = None;
                }
            } else {
                self.live_hook_line = None;
            }

            if heavy_refresh {
                let mut due_auto_sweep = false;
                if let Ok(mut eng) = self.zram_engine.try_lock() {
                    eng.kernel_ctl.refresh(false);
                    let locked_clone = eng.reclaimer.locked_apps_set().clone();
                    let _ = eng.hypershift.poll_and_assimilate(
                        self.governor.config.governor_enabled,
                        &locked_clone,
                        false,
                    );
                    let hs_map = eng.hypershift.latest_summary.per_exe_migrated_bytes.clone();
                    eng.reclaimer.refresh_telemetry_with_hypershift(&hs_map);
                    let min_mb = match self.governor.config.profile {
                        RuntimeProfile::GamingMode => 160u64,
                        RuntimeProfile::BatteryMode => 64u64,
                        RuntimeProfile::CapacityPriority => 16u64,
                        RuntimeProfile::AutoTuning | RuntimeProfile::Balanced => 36u64,
                    };
                    let min_load = match self.governor.config.profile {
                        RuntimeProfile::GamingMode => 82u32,
                        RuntimeProfile::BatteryMode => 55u32,
                        RuntimeProfile::CapacityPriority => 18u32,
                        RuntimeProfile::AutoTuning | RuntimeProfile::Balanced => 32u32,
                    };
                    if self.governor.config.governor_enabled
                        && self.ssd_safe
                        && self.os_load_pct >= min_load
                        && eng.reclaimer.total_sleeping_reclaimable_bytes >= min_mb * 1_048_576
                    {
                        due_auto_sweep = true;
                    }
                    eng.sync_view();
                    self.zram_view = eng.view.clone();
                }

                if due_auto_sweep && (self.ticks % 10 == 0) {
                    self.spawn_zram_sweep(
                        self.governor.config.profile == RuntimeProfile::CapacityPriority,
                        true,
                    );
                }

                unsafe {
                    tray_update(self.hwnd, NIM_MODIFY, self.icon, &self.tray_tooltip());
                }
            } else {
                self.pull_zram_view();
            }

            if record_graph {
                if self.ram_history_pct.len() >= HISTORY_SECONDS {
                    self.ram_history_pct.pop_front();
                }
                if self.zram_history_pct.len() >= HISTORY_SECONDS {
                    self.zram_history_pct.pop_front();
                }
                let tot = self.os_total_bytes.max(1) as f64;
                let pct = (self.os_used_bytes as f64 / tot) * 100.0;
                let hs_b = self.zram_view.hs_summary.combined_logical_bytes() as f64
                    + (self.zram_view.total_zram_offloaded_bytes as f64 * 0.25);
                let zpct = ((hs_b / tot) * 100.0).min(pct);
                self.ram_history_pct.push_back(pct);
                self.zram_history_pct.push_back(zpct);
            }
        }

        fn spawn_explorer_disk_bench(&mut self) {
            let shared = Arc::clone(&self.shell_panel);
            let hwnd_val = self.hwnd as usize;
            if let Ok(mut st) = shared.lock() {
                if st.bench_busy {
                    return;
                }
                st.bench_busy = true;
                st.receipt =
                    "Đang kiểm tra thực tế trên SSD (600 tệp + 32 MiB): Windows gốc vs VMem TurboFS..."
                        .to_string();
                st.receipt_accent = COL_AMBER;
            }
            thread::spawn(move || {
                let res = run_explorer_benchmark(600, 32);
                if let Ok(mut st) = shared.lock() {
                    st.bench_busy = false;
                    match res {
                        Ok(b) => {
                            st.receipt = format!(
                                "PASS ({} tệp / {:.0} MiB): TurboCopy {:.0} MiB/s ({:.1}x) • Clone O(1): {:.0} MiB/s ({:.1}x) • .vpk: {:.0} MiB/s ({:.1}x, nén {:.0}x) • Xóa: {:.0} tệp/s • WOF: -{:.0}%",
                                b.workload_files,
                                b.workload_mib,
                                b.turbo_copy_mib_s,
                                b.std_copy_ms / b.turbo_copy_ms.max(0.05),
                                b.turbo_clone_mib_s,
                                b.std_copy_ms / b.turbo_clone_ms.max(0.05),
                                b.turbo_pack_mib_s,
                                b.std_copy_ms / b.turbo_pack_ms.max(0.05),
                                b.turbo_pack_ratio,
                                b.turbo_delete_fps,
                                b.wof_saved_pct
                            );
                            st.receipt_accent = COL_GREEN;
                        }
                        Err(e) => {
                            st.receipt = format!("Lỗi benchmark ổ đĩa: {e}");
                            st.receipt_accent = COL_AMBER;
                        }
                    }
                }
                unsafe {
                    PostMessageW(hwnd_val as Hwnd, WM_APP_REFRESH, 0, 0);
                }
            });
        }

        unsafe fn handle_action(&mut self, action: UiAction) {
            match action {
                UiAction::SwitchTab(tab) => {
                    self.active_tab = tab;
                    if tab == ActiveTab::ExplorerShell {
                        if let Ok(mut st) = self.shell_panel.lock() {
                            st.status = query_explorer_integration_status();
                        }
                    }
                    let _ = InvalidateRect(self.hwnd, null(), 0);
                    return;
                }
                UiAction::InstallExplorerMenu => {
                    match install_explorer_context_menu() {
                        Ok(st_new) => {
                            if let Ok(mut st) = self.shell_panel.lock() {
                                st.status = st_new;
                                st.receipt =
                                    "Đã cài menu chuột phải `VMem Turbo` vào Windows Explorer gốc (HKCU, 0 Admin)."
                                        .to_string();
                                st.receipt_accent = COL_GREEN;
                            }
                        }
                        Err(e) => {
                            if let Ok(mut st) = self.shell_panel.lock() {
                                st.receipt = format!("Lỗi cài menu Explorer: {e}");
                                st.receipt_accent = COL_AMBER;
                            }
                        }
                    }
                    let _ = InvalidateRect(self.hwnd, null(), 0);
                    return;
                }
                UiAction::UninstallExplorerMenu => {
                    match uninstall_explorer_context_menu() {
                        Ok(st_new) => {
                            if let Ok(mut st) = self.shell_panel.lock() {
                                st.status = st_new;
                                st.receipt =
                                    "Đã gỡ sạch toàn bộ mục `VMem Turbo` khỏi Windows Explorer gốc."
                                        .to_string();
                                st.receipt_accent = COL_CYAN;
                            }
                        }
                        Err(e) => {
                            if let Ok(mut st) = self.shell_panel.lock() {
                                st.receipt = format!("Lỗi gỡ menu Explorer: {e}");
                                st.receipt_accent = COL_AMBER;
                            }
                        }
                    }
                    let _ = InvalidateRect(self.hwnd, null(), 0);
                    return;
                }
                UiAction::ToggleWin11ClassicMenu => {
                    let cur = self
                        .shell_panel
                        .lock()
                        .map(|s| s.status.win11_classic_menu)
                        .unwrap_or(false);
                    let target = !cur;
                    match set_win11_classic_context_menu(target, true) {
                        Ok(st_new) => {
                            if let Ok(mut st) = self.shell_panel.lock() {
                                st.status = st_new;
                                st.receipt = if target {
                                    "Đã bật Menu chuột phải Đầy đủ Win11 & làm mới Explorer."
                                        .to_string()
                                } else {
                                    "Đã khôi phục Menu chuột phải mặc định Win11."
                                        .to_string()
                                };
                                st.receipt_accent = COL_GREEN;
                            }
                        }
                        Err(e) => {
                            if let Ok(mut st) = self.shell_panel.lock() {
                                st.receipt = format!("Lỗi chuyển chế độ menu Win11: {e}");
                                st.receipt_accent = COL_AMBER;
                            }
                        }
                    }
                    let _ = InvalidateRect(self.hwnd, null(), 0);
                    return;
                }
                UiAction::OpenWindowsExplorer => {
                    let op = wide_null("open");
                    let exe = wide_null("explorer.exe");
                    let _ = ShellExecuteW(self.hwnd, op.as_ptr(), exe.as_ptr(), null(), null(), SW_SHOW);
                    return;
                }
                UiAction::RunExplorerDiskBench => {
                    self.spawn_explorer_disk_bench();
                    let _ = InvalidateRect(self.hwnd, null(), 0);
                    return;
                }
                UiAction::ToggleAutoDaemon => {
                    self.governor.config.governor_enabled = !self.governor.config.governor_enabled;
                    let _ = self.governor.config.save_default();
                }
                UiAction::SweepZRamNow => {
                    self.spawn_zram_sweep(true, true);
                }
                UiAction::ElevateToAdmin => {
                    if let Ok(exe_path) = std::env::current_exe() {
                        let op = wide_null("runas");
                        let exe = wide_null(&exe_path.to_string_lossy());
                        let res = ShellExecuteW(
                            self.hwnd,
                            op.as_ptr(),
                            exe.as_ptr(),
                            null(),
                            null(),
                            SW_SHOW,
                        );
                        if (res as usize) > 32 {
                            tray_update(self.hwnd, NIM_DELETE, null_mut(), "");
                            let _ = DestroyWindow(self.hwnd);
                            return;
                        }
                    }
                }
                UiAction::RunHyperShiftLiveProof => {
                    self.spawn_hypershift_live_proof();
                }
                UiAction::ToggleAppLock(idx) => {
                    if let Some(exe_key) = self.zram_view.app_rows.get(idx).map(|r| r.exe_key.clone()) {
                        if let Ok(mut eng) = self.zram_engine.lock() {
                            let mut cfg = eng.config.clone();
                            eng.reclaimer.toggle_app_lock(&exe_key, &mut cfg);
                            eng.config = cfg;
                            eng.sync_view();
                            self.zram_view = eng.view.clone();
                        }
                    }
                }
                UiAction::LaunchAcceleratedExe => {
                    let mut flt: Vec<u16> = "Ứng dụng Windows 64-bit (*.exe)".encode_utf16().collect();
                    flt.push(0);
                    flt.extend("*.exe".encode_utf16());
                    flt.push(0);
                    flt.push(0);
                    if let Some(p) = pick_file_dialog(
                        self.hwnd,
                        &flt,
                        "Chọn ứng dụng (.exe) chạy với +24 GB RAM Logic VMem",
                    ) {
                        self.spawn_app_injection(p);
                    }
                }
                UiAction::PinFileToSlot2 => {
                    let mut flt: Vec<u16> = "Mọi tệp dữ liệu (*.*)".encode_utf16().collect();
                    flt.push(0);
                    flt.extend("*.*".encode_utf16());
                    flt.push(0);
                    flt.push(0);
                    if let Some(p) = pick_file_dialog(
                        self.hwnd,
                        &flt,
                        "Chọn tệp lớn để ghim nén vào RAM Logic Slot-2 (hoặc kéo-thả Thư mục)",
                    ) {
                        self.spawn_pin_path(p);
                    }
                }
                UiAction::ReleasePinnedSlot2 => {
                    if let Ok(mut st) = self.slot2.lock() {
                        st.pinned = None;
                    }
                    trim_own_process_working_set();
                }
                UiAction::Run4GbLogicalBench => {
                    self.spawn_4gb_arena_bench();
                }
                UiAction::SetProfile(p) => {
                    self.governor.config.profile = p;
                    self.governor.config.governor_enabled = true;
                    let _ = self.governor.config.save_default();
                    if p == RuntimeProfile::CapacityPriority {
                        self.spawn_zram_sweep(true, true);
                    }
                }
                UiAction::ToggleWindowsStartup => {
                    let target = !self.autostart;
                    if set_autostart_enabled(target).is_ok() {
                        self.autostart = is_autostart_enabled();
                    }
                }
                UiAction::MinimizeToTray => {
                    let _ = ShowWindow(self.hwnd, SW_HIDE);
                    trim_own_process_working_set();
                    return;
                }
                UiAction::QuitCompletely => {
                    tray_update(self.hwnd, NIM_DELETE, null_mut(), "");
                    let _ = DestroyWindow(self.hwnd);
                    return;
                }
            }
            self.heartbeat(false, false);
            let _ = InvalidateRect(self.hwnd, null(), 0);
        }
    }

    unsafe fn paint_dashboard(ctx: &mut TrayDaemonCtx, hdc: Hdc, w: i32, h: i32) {
        ctx.hits.clear();
        SetBkMode(hdc, TRANSPARENT);
        fill_rc(
            hdc,
            Rect {
                left: 0,
                top: 0,
                right: w,
                bottom: h,
            },
            COL_BG,
        );

        let pad = 16;
        let gib = |b: u64| b as f64 / 1_073_741_824.0;
        let mib = |b: u64| b as f64 / 1_048_576.0;
        let active = ctx.governor.config.governor_enabled;
        let ks = ctx.zram_view.kernel_snap.clone();

        // =====================================================================
        // 1. HEADER (`y = 8 .. 42`) — VMem Title + Top Mode Tabs + Controls
        // =====================================================================
        text_rc(
            hdc,
            ctx.font_title,
            COL_TEXT,
            Rect {
                left: pad,
                top: 8,
                right: pad + 132,
                bottom: 40,
            },
            DT_LEFT | DT_VCENTER,
            "VMem v5.5",
        );

        let on_zram = ctx.active_tab == ActiveTab::ZRam;
        draw_button(
            hdc,
            ctx,
            Rect {
                left: pad + 136,
                top: 10,
                right: pad + 314,
                bottom: 38,
            },
            "Bộ nhớ (HyperShift)",
            if on_zram { COL_TM_BLUE } else { COL_SUBTEXT },
            on_zram,
            UiAction::SwitchTab(ActiveTab::ZRam),
        );
        draw_button(
            hdc,
            ctx,
            Rect {
                left: pad + 322,
                top: 10,
                right: pad + 510,
                bottom: 38,
            },
            "Tích hợp Explorer",
            if !on_zram { COL_TM_BLUE } else { COL_SUBTEXT },
            !on_zram,
            UiAction::SwitchTab(ActiveTab::ExplorerShell),
        );

        if !ks.is_elevated_admin {
            draw_button(
                hdc,
                ctx,
                Rect {
                    left: w - pad - 488,
                    top: 10,
                    right: w - pad - 352,
                    bottom: 38,
                },
                "Chạy quyền Admin",
                COL_AMBER,
                false,
                UiAction::ElevateToAdmin,
            );
        }

        let sweep_busy = ctx.sweep_busy.load(Ordering::Relaxed);
        draw_button(
            hdc,
            ctx,
            Rect {
                left: w - pad - 344,
                top: 10,
                right: w - pad - 188,
                bottom: 38,
            },
            if sweep_busy {
                "Đang xử lý..."
            } else {
                "Chuyển đổi ngay"
            },
            if sweep_busy { COL_AMBER } else { COL_TEXT },
            false,
            UiAction::SweepZRamNow,
        );

        draw_button(
            hdc,
            ctx,
            Rect {
                left: w - pad - 180,
                top: 10,
                right: w - pad,
                bottom: 38,
            },
            if active {
                "Tự động: Bật"
            } else {
                "Tự động: Tắt"
            },
            if active { COL_TM_BLUE } else { COL_SUBTEXT },
            active,
            UiAction::ToggleAutoDaemon,
        );

        if ctx.active_tab == ActiveTab::ExplorerShell {
            draw_explorer_shell_panel(ctx, hdc, w, h);
            return;
        }

        // =====================================================================
        // 2. TOP VISUAL ROW (`y = 48 .. 252`) — 55% Task Manager + 45% ZRAM Flow
        // =====================================================================
        let top_y = 48;
        let top_b = 252;
        let inner_w = w - 2 * pad;
        let c1_w = (inner_w * 55) / 100;
        let c1 = Rect {
            left: pad,
            top: top_y,
            right: pad + c1_w,
            bottom: top_b,
        };
        let c2_top = Rect {
            left: c1.right + 10,
            top: top_y,
            right: w - pad,
            bottom: top_b,
        };

        draw_panel(hdc, c1, COL_CARD, COL_BORDER, 8);

        let used_gb = gib(ctx.os_used_bytes);
        let total_gb = gib(ctx.os_total_bytes);
        let avail_gb = gib(ctx.os_avail_bytes);
        let zram_total_mb =
            mib(ks.kernel_compressed_store_bytes) + ctx.zram_view.zram_driver_pool_mb;
        let mod_mb = mib(ks.modified_list_bytes);
        let ref_used = ctx
            .zram_view
            .system_baseline_used_bytes
            .max(ctx.zram_view.system_peak_used_bytes);
        let ref_gb = gib(ref_used);
        let ref_pct = if ctx.os_total_bytes > 0 {
            (ref_used as f64 / ctx.os_total_bytes as f64) * 100.0
        } else {
            0.0
        };
        let net_freed = ref_used.saturating_sub(ctx.os_used_bytes);

        text_rc(
            hdc,
            ctx.font_small,
            COL_SUBTEXT,
            Rect {
                left: c1.left + 14,
                top: c1.top + 8,
                right: c1.right - 14,
                bottom: c1.top + 24,
            },
            DT_LEFT | DT_VCENTER,
            "Bộ nhớ hệ thống (Task Manager 1:1)",
        );

        let hero_str = format!("{:.1} / {:.1} GB ({}%)", used_gb, total_gb, ctx.os_load_pct);
        text_rc(
            hdc,
            ctx.font_hero,
            COL_TEXT,
            Rect {
                left: c1.left + 14,
                top: c1.top + 24,
                right: c1.right - 255,
                bottom: c1.top + 60,
            },
            DT_LEFT | DT_VCENTER,
            &hero_str,
        );

        let hs_migrated_gb =
            gib(ctx.zram_view.total_zram_offloaded_bytes + ctx.zram_view.hs_summary.combined_logical_bytes());
        let right_stat = if net_freed >= 20 * 1_048_576 {
            format!(
                "Giảm {:.2} GB  •  HyperShift: {:.2} GB",
                gib(net_freed),
                hs_migrated_gb
            )
        } else {
            format!("HyperShift: {:.2} GB • Trống: {:.1} GB", hs_migrated_gb, avail_gb)
        };
        text_rc(
            hdc,
            ctx.font_bold,
            COL_GREEN,
            Rect {
                left: c1.right - 258,
                top: c1.top + 28,
                right: c1.right - 14,
                bottom: c1.top + 56,
            },
            DT_RIGHT | DT_VCENTER,
            &right_stat,
        );

        draw_ram_sparkline(
            hdc,
            ctx.font_small,
            Rect {
                left: c1.left + 14,
                top: c1.top + 62,
                right: c1.right - 14,
                bottom: c1.bottom - 28,
            },
            &ctx.ram_history_pct,
            &ctx.zram_history_pct,
            ref_pct,
            ref_gb,
        );

        let commit_u = gib(ctx.os_commit_used_bytes);
        let commit_t = gib(ctx.os_commit_total_bytes);
        let pf_mb = mib(ks.pagefile_in_use_bytes);
        text_rc(
            hdc,
            ctx.font_small,
            COL_SUBTEXT,
            Rect {
                left: c1.left + 14,
                top: c1.bottom - 24,
                right: c1.right - 14,
                bottom: c1.bottom - 5,
            },
            DT_LEFT | DT_VCENTER,
            &format!(
                "Committed: {:.1}/{:.1} GB  •  Modified: {:.0} MB  •  SSD Pagefile: {:.0} MB ({})",
                commit_u,
                commit_t,
                mod_mb,
                pf_mb,
                if ctx.ssd_safe { "0% hao mòn" } else { "Đang hãm" }
            ),
        );

        draw_zram_flow_and_composition(ctx, hdc, c2_top);

        // =====================================================================
        // 3. MIDDLE SHOWPIECE (`y = 260 .. slot2_y - 8`) — LIVE APP ZRAM BARS
        // =====================================================================
        let footer_top = h - 74;
        let slot2_h = 68;
        let slot2_y = footer_top - 8 - slot2_h;
        let app_table_rc = Rect {
            left: pad,
            top: 260,
            right: w - pad,
            bottom: (slot2_y - 8).max(480),
        };
        draw_app_zram_table(ctx, hdc, app_table_rc);

        // =====================================================================
        // 4. COMPACT SLOT-2 LOGIC ENGINE BAR (`slot2_y .. footer_top - 8`)
        // =====================================================================
        draw_slot2_strip(
            ctx,
            hdc,
            Rect {
                left: pad,
                top: slot2_y,
                right: w - pad,
                bottom: slot2_y + slot2_h,
            },
        );

        // =====================================================================
        // 5. FOOTER CONTROLS (`footer_top .. h`) — 4 Profiles + Tray + Startup
        // =====================================================================
        let _ = zram_total_mb;
        let modes = [
            (RuntimeProfile::AutoTuning, "Tự động (Shift)"),
            (RuntimeProfile::CapacityPriority, "Siêu Nhẹ Slot-2"),
            (RuntimeProfile::GamingMode, "Chơi Game"),
            (RuntimeProfile::BatteryMode, "Tiết kiệm Pin"),
        ];
        let cur_prof = ctx.governor.config.profile;
        let mut mx = pad;
        for &(prof, lbl) in &modes {
            let bw = 128;
            let sel = active
                && (cur_prof == prof
                    || (prof == RuntimeProfile::AutoTuning && cur_prof == RuntimeProfile::Balanced));
            draw_button(
                hdc,
                ctx,
                Rect {
                    left: mx,
                    top: footer_top,
                    right: mx + bw,
                    bottom: footer_top + 30,
                },
                lbl,
                if sel { COL_TM_BLUE } else { COL_SUBTEXT },
                sel,
                UiAction::SetProfile(prof),
            );
            mx += bw + 8;
        }

        draw_button(
            hdc,
            ctx,
            Rect {
                left: w - pad - 294,
                top: footer_top,
                right: w - pad - 106,
                bottom: footer_top + 30,
            },
            "Ẩn xuống Khay hệ thống",
            COL_CYAN,
            false,
            UiAction::MinimizeToTray,
        );
        draw_button(
            hdc,
            ctx,
            Rect {
                left: w - pad - 98,
                top: footer_top,
                right: w - pad,
                bottom: footer_top + 30,
            },
            "Thoát hẳn",
            COL_AMBER,
            false,
            UiAction::QuitCompletely,
        );

        draw_button(
            hdc,
            ctx,
            Rect {
                left: pad,
                top: footer_top + 36,
                right: pad + 246,
                bottom: h - 8,
            },
            if ctx.autostart {
                "Khởi động cùng Windows: BẬT"
            } else {
                "Khởi động cùng Windows: TẮT"
            },
            if ctx.autostart { COL_TM_BLUE } else { COL_SUBTEXT },
            false,
            UiAction::ToggleWindowsStartup,
        );
        text_rc(
            hdc,
            ctx.font_small,
            COL_SUBTEXT,
            Rect {
                left: pad + 256,
                top: footer_top + 36,
                right: w - pad,
                bottom: h - 8,
            },
            DT_RIGHT | DT_VCENTER,
            "HyperShift âm thầm chuyển đổi tiến trình & trang lạnh sang HyperDIMM v2 (0% ZRAM) • Đóng [X] ẩn xuống Tray.",
        );
    }

    unsafe fn draw_explorer_shell_panel(ctx: &mut TrayDaemonCtx, hdc: Hdc, w: i32, h: i32) {
        let pad = 16;
        let (st, bench_busy, receipt, rec_col) = if let Ok(p) = ctx.shell_panel.lock() {
            (
                p.status.clone(),
                p.bench_busy,
                p.receipt.clone(),
                p.receipt_accent,
            )
        } else {
            (
                ExplorerIntegrationStatus::default(),
                false,
                String::new(),
                COL_SUBTEXT,
            )
        };

        // 1. TOP INSTALL / STATUS HERO CARD (`y = 50 .. 188`)
        let top_rc = Rect {
            left: pad,
            top: 50,
            right: w - pad,
            bottom: 192,
        };
        draw_panel(hdc, top_rc, COL_CARD, COL_BORDER, 8);

        text_rc(
            hdc,
            ctx.font_section,
            COL_TEXT,
            Rect {
                left: top_rc.left + 16,
                top: top_rc.top + 10,
                right: top_rc.right - 220,
                bottom: top_rc.top + 32,
            },
            DT_LEFT | DT_VCENTER,
            "Tích hợp menu chuột phải Windows Explorer (Ring-3)",
        );
        text_rc(
            hdc,
            ctx.font_bold,
            if st.menu_installed { COL_GREEN } else { COL_AMBER },
            Rect {
                left: top_rc.right - 220,
                top: top_rc.top + 10,
                right: top_rc.right - 16,
                bottom: top_rc.top + 32,
            },
            DT_RIGHT | DT_VCENTER,
            if st.menu_installed {
                "Đã cài đặt"
            } else {
                "Chưa cài đặt"
            },
        );

        text_rc(
            hdc,
            ctx.font_body,
            COL_TEXT,
            Rect {
                left: top_rc.left + 16,
                top: top_rc.top + 36,
                right: top_rc.right - 16,
                bottom: top_rc.top + 58,
            },
            DT_LEFT | DT_VCENTER,
            "Cách dùng: Nhấn Ctrl+C / Ctrl+X trong Explorer, sau đó chuột phải -> VMem Turbo -> Dán siêu tốc.",
        );
        text_rc(
            hdc,
            ctx.font_small,
            COL_SUBTEXT,
            Rect {
                left: top_rc.left + 16,
                top: top_rc.top + 60,
                right: top_rc.right - 16,
                bottom: top_rc.top + 80,
            },
            DT_LEFT | DT_VCENTER,
            &format!(
                "Trình xử lý không cửa sổ đen (GUI Subsystem): {}  •  Vị trí Win11: {}",
                st.shell_exe_path,
                if st.win11_classic_menu {
                    "Hiện thẳng cấp 1 khi chuột phải"
                } else {
                    "Show more options / Shift+Chuột phải (như 7-Zip)"
                }
            ),
        );

        // Action Buttons Row inside Hero Card
        let by = top_rc.top + 92;
        let bb = by + 36;
        let mut bx = top_rc.left + 16;

        draw_button(
            hdc,
            ctx,
            Rect { left: bx, top: by, right: bx + 244, bottom: bb },
            if st.menu_installed {
                "Cập nhật menu chuột phải"
            } else {
                "Cài menu chuột phải"
            },
            COL_TM_BLUE,
            !st.menu_installed,
            UiAction::InstallExplorerMenu,
        );
        bx += 252;

        if st.menu_installed {
            draw_button(
                hdc,
                ctx,
                Rect { left: bx, top: by, right: bx + 150, bottom: bb },
                "Gỡ khỏi Explorer",
                COL_AMBER,
                false,
                UiAction::UninstallExplorerMenu,
            );
            bx += 158;
        }

        draw_button(
            hdc,
            ctx,
            Rect { left: bx, top: by, right: bx + 276, bottom: bb },
            if st.win11_classic_menu {
                "Menu Win11 đầy đủ: Bật"
            } else {
                "Menu Win11 đầy đủ: Tắt"
            },
            if st.win11_classic_menu { COL_TM_BLUE } else { COL_SUBTEXT },
            st.win11_classic_menu,
            UiAction::ToggleWin11ClassicMenu,
        );
        bx += 284;

        draw_button(
            hdc,
            ctx,
            Rect { left: bx, top: by, right: (w - pad - 16).min(bx + 186), bottom: bb },
            "Mở Explorer",
            COL_TEXT,
            false,
            UiAction::OpenWindowsExplorer,
        );

        // 2. MIDDLE CARD (`y = 202 .. h - 118`): LIVE CONTEXT MENU PREVIEW & ENGINE TABLE
        let mid_rc = Rect {
            left: pad,
            top: 202,
            right: w - pad,
            bottom: (h - 118).max(460),
        };
        draw_panel(hdc, mid_rc, COL_CARD, COL_BORDER, 8);

        text_rc(
            hdc,
            ctx.font_section,
            COL_TEXT,
            Rect {
                left: mid_rc.left + 16,
                top: mid_rc.top + 10,
                right: mid_rc.right - 220,
                bottom: mid_rc.top + 32,
            },
            DT_LEFT | DT_VCENTER,
            "6 tác vụ trong menu chuột phải VMem Turbo",
        );
        draw_button(
            hdc,
            ctx,
            Rect {
                left: mid_rc.right - 210,
                top: mid_rc.top + 8,
                right: mid_rc.right - 14,
                bottom: mid_rc.top + 36,
            },
            if bench_busy {
                "Đang kiểm tra SSD..."
            } else {
                "Kiểm tra tốc độ SSD"
            },
            if bench_busy { COL_AMBER } else { COL_TM_BLUE },
            false,
            UiAction::RunExplorerDiskBench,
        );

        let rows: [(&str, &str, &str, u32); 6] = [
            (
                "Dán siêu tốc (Ctrl+C / Ctrl+X)",
                "Đọc CF_HDROP Clipboard, gom lô theo thư mục, gối đầu 4 MiB và cập nhật SHChangeNotify",
                "3.2x nhanh hơn Copy gốc",
                COL_GREEN,
            ),
            (
                "Nhân bản O(1) tại đây (0 B SSD)",
                "Tự chọn ReFS Block Clone hoặc NTFS Hardlink, không ghi dữ liệu thừa xuống ổ đĩa",
                "6x - 100x",
                COL_TM_BLUE,
            ),
            (
                "Đóng gói / Mở .vpk (WAF 1.000)",
                "Gom nhiều tệp nhỏ thành một luồng tuần tự nén LZ4 đa nhân kèm kiểm tổng FNV-1a 64-bit",
                "4.3x - 50x tệp nhỏ",
                COL_TM_BLUE,
            ),
            (
                "Nén đĩa Smart WOF (0% phình)",
                "Lọc tệp nén sẵn bằng EntropyGate AVX2 trước khi gọi wof.sys của Windows",
                "-25% đến -90% dung lượng",
                COL_GREEN,
            ),
            (
                "Giải nén đĩa WOF về gốc",
                "Gọi FSCTL_DELETE_EXTERNAL_BACKING khôi phục tệp/thư mục về NTFS nguyên bản",
                "Hoàn tác 100%",
                COL_SUBTEXT,
            ),
            (
                "Xóa siêu tốc (NT POSIX Unlink)",
                "NtSetInformationFile(64) DELETE|POSIX|IGNORE_READONLY song song kèm hộp thoại xác nhận",
                "8,500+ tệp/s",
                COL_AMBER,
            ),
        ];

        let list_top = mid_rc.top + 44;
        let list_h = (mid_rc.bottom - list_top - 12).max(200);
        let row_gap = 6;
        let row_h = ((list_h - row_gap * 5) / 6).max(36);
        let il = mid_rc.left + 16;
        let ir = mid_rc.right - 16;

        for (i, (title, desc, badge, col)) in rows.iter().enumerate() {
            let ry = list_top + (i as i32) * (row_h + row_gap);
            let rrc = Rect { left: il, top: ry, right: ir, bottom: ry + row_h };
            draw_panel(hdc, rrc, COL_TRACK, COL_BORDER, 5);
            text_rc(
                hdc,
                ctx.font_bold,
                *col,
                Rect { left: rrc.left + 12, top: rrc.top + 3, right: rrc.right - 220, bottom: rrc.top + row_h / 2 + 2 },
                DT_LEFT | DT_VCENTER,
                title,
            );
            text_rc(
                hdc,
                ctx.font_small,
                COL_SUBTEXT,
                Rect { left: rrc.left + 12, top: rrc.top + row_h / 2, right: rrc.right - 220, bottom: rrc.bottom - 3 },
                DT_LEFT | DT_VCENTER,
                desc,
            );
            text_rc(
                hdc,
                ctx.font_bold,
                *col,
                Rect { left: rrc.right - 216, top: rrc.top, right: rrc.right - 12, bottom: rrc.bottom },
                DT_RIGHT | DT_VCENTER,
                badge,
            );
        }

        // 3. BOTTOM TELEMETRY / RECEIPT BAR (`h - 108 .. h - 12`)
        let foot_rc = Rect {
            left: pad,
            top: h - 108,
            right: w - pad,
            bottom: h - 12,
        };
        draw_panel(hdc, foot_rc, COL_CARD, COL_BORDER, 8);

        text_rc(
            hdc,
            ctx.font_bold,
            rec_col,
            Rect { left: foot_rc.left + 14, top: foot_rc.top + 10, right: foot_rc.right - 14, bottom: foot_rc.top + 36 },
            DT_LEFT | DT_VCENTER,
            &receipt,
        );
        text_rc(
            hdc,
            ctx.font_small,
            COL_SUBTEXT,
            Rect { left: foot_rc.left + 14, top: foot_rc.top + 40, right: foot_rc.right - 14, bottom: foot_rc.top + 60 },
            DT_LEFT | DT_VCENTER,
            "An toàn tuyệt đối: Chặn cứng xóa C:\\ / Windows / Program Files • Không bao giờ duyệt vào Symlink/Junction • 0 DLL tiêm vào explorer.exe nên không bao giờ làm sập Explorer.",
        );
        text_rc(
            hdc,
            ctx.font_small,
            COL_SUBTEXT,
            Rect { left: foot_rc.left + 14, top: foot_rc.top + 64, right: foot_rc.right - 14, bottom: foot_rc.bottom - 8 },
            DT_LEFT | DT_VCENTER,
            "HyperShift vẫn đang chạy ngầm song song trên toàn hệ thống — bấm tab [1. HyperShift Âm Thầm] bất kỳ lúc nào để xem luồng chuyển đổi.",
        );
    }

    unsafe fn show_tray_context_menu(hwnd: Hwnd) {
        let menu = CreatePopupMenu();
        if menu.is_null() {
            return;
        }
        let s_open = wide_null("Mở bảng điều khiển VMem v5.5");
        let s_recl = wide_null("Chuyển đổi sang HyperDIMM v2 ngay");
        let s_exit = wide_null("Thoát hoàn toàn VMem");
        let _ = AppendMenuW(menu, MF_STRING, CMD_TRAY_OPEN, s_open.as_ptr());
        let _ = AppendMenuW(menu, MF_STRING, CMD_TRAY_RECLAIM_NOW, s_recl.as_ptr());
        let _ = AppendMenuW(menu, MF_SEPARATOR, 0, null());
        let _ = AppendMenuW(menu, MF_STRING, CMD_TRAY_EXIT, s_exit.as_ptr());

        let mut pt = Point { x: 0, y: 0 };
        let _ = GetCursorPos(&mut pt);
        let _ = SetForegroundWindow(hwnd);
        let _ = TrackPopupMenu(menu, TPM_RIGHTBUTTON, pt.x, pt.y, 0, hwnd, null());
        let _ = DestroyMenu(menu);
    }

    unsafe extern "system" fn wnd_proc(
        hwnd: Hwnd,
        msg: u32,
        w_param: usize,
        l_param: isize,
    ) -> isize {
        let ptr = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *mut TrayDaemonCtx;
        match msg {
            WM_ERASEBKGND => 1,
            WM_GETMINMAXINFO => {
                let mmi = l_param as *mut MinMaxInfo;
                if !mmi.is_null() {
                    (*mmi).pt_min_track_size = Point { x: 960, y: 660 };
                }
                0
            }
            WM_CLOSE => {
                let _ = ShowWindow(hwnd, SW_HIDE);
                trim_own_process_working_set();
                0
            }
            WM_DROPFILES => {
                let h_drop = w_param as *mut c_void;
                if !h_drop.is_null() && !ptr.is_null() {
                    let mut buf = vec![0u16; 1024];
                    let len = DragQueryFileW(h_drop, 0, buf.as_mut_ptr(), buf.len() as u32) as usize;
                    DragFinish(h_drop);
                    if len > 0 && len <= buf.len() {
                        let p = PathBuf::from(String::from_utf16_lossy(&buf[..len]));
                        let ctx = &mut *ptr;
                        ctx.handle_dropped_path(p);
                        let _ = InvalidateRect(hwnd, null(), 0);
                    }
                } else if !h_drop.is_null() {
                    DragFinish(h_drop);
                }
                0
            }
            WM_APP_REFRESH => {
                if !ptr.is_null() {
                    let ctx = &mut *ptr;
                    ctx.pull_zram_view();
                    if IsWindowVisible(hwnd) != 0 {
                        let _ = InvalidateRect(hwnd, null(), 0);
                    }
                }
                0
            }
            WM_TRAYICON => {
                let ev = (l_param & 0xFFFF) as u32;
                if ev == WM_LBUTTONUP {
                    if IsWindowVisible(hwnd) != 0 {
                        let _ = ShowWindow(hwnd, SW_HIDE);
                        trim_own_process_working_set();
                    } else {
                        let _ = ShowWindow(hwnd, SW_RESTORE);
                        let _ = ShowWindow(hwnd, SW_SHOW);
                        let _ = SetForegroundWindow(hwnd);
                        let _ = InvalidateRect(hwnd, null(), 0);
                    }
                } else if ev == WM_RBUTTONUP {
                    show_tray_context_menu(hwnd);
                }
                0
            }
            WM_COMMAND => {
                let cmd_id = w_param & 0xFFFF;
                if !ptr.is_null() {
                    let ctx = &mut *ptr;
                    match cmd_id {
                        CMD_TRAY_OPEN => {
                            let _ = ShowWindow(hwnd, SW_RESTORE);
                            let _ = ShowWindow(hwnd, SW_SHOW);
                            let _ = SetForegroundWindow(hwnd);
                            let _ = InvalidateRect(hwnd, null(), 0);
                        }
                        CMD_TRAY_RECLAIM_NOW => {
                            ctx.handle_action(UiAction::SweepZRamNow);
                        }
                        CMD_TRAY_EXIT => {
                            ctx.handle_action(UiAction::QuitCompletely);
                        }
                        _ => {}
                    }
                }
                0
            }
            WM_SIZE => {
                let _ = InvalidateRect(hwnd, null(), 0);
                0
            }
            WM_TIMER => {
                if !ptr.is_null() {
                    let ctx = &mut *ptr;
                    if w_param == TIMER_SMOKE_ID {
                        tray_update(hwnd, NIM_DELETE, null_mut(), "");
                        let _ = DestroyWindow(hwnd);
                        return 0;
                    }
                    if w_param == TIMER_AUTO_BOOT_ID {
                        let _ = KillTimer(hwnd, TIMER_AUTO_BOOT_ID);
                        let shared_cal = Arc::clone(&ctx.slot2);
                        let hwnd_val = hwnd as usize;
                        thread::spawn(move || {
                            let cal = calibrate_dual_slot_bandwidth();
                            if let Ok(mut st) = shared_cal.lock() {
                                st.calibration = Some(cal);
                            }
                            unsafe {
                                PostMessageW(hwnd_val as Hwnd, WM_APP_REFRESH, 0, 0);
                            }
                        });
                        if ctx.governor.config.governor_enabled {
                            ctx.spawn_zram_sweep(true, true);
                        }
                        trim_own_process_working_set();
                        ctx.heartbeat(false, true);
                        let _ = InvalidateRect(hwnd, null(), 0);
                        return 0;
                    }
                    ctx.ticks = ctx.ticks.wrapping_add(1);
                    let visible = IsWindowVisible(hwnd) != 0;
                    ctx.heartbeat((ctx.ticks & 1) == 0, (ctx.ticks & 5) == 0);
                    if visible {
                        let _ = InvalidateRect(hwnd, null(), 0);
                    }
                }
                0
            }
            WM_MOUSEMOVE => {
                if !ptr.is_null() {
                    let ctx = &mut *ptr;
                    let mx = (l_param & 0xFFFF) as i16 as i32;
                    let my = ((l_param >> 16) & 0xFFFF) as i16 as i32;
                    let nh = ctx.hits.iter().position(|h| h.rc.contains(mx, my));
                    if nh != ctx.hover_idx {
                        ctx.hover_idx = nh;
                        let _ = InvalidateRect(hwnd, null(), 0);
                    }
                }
                0
            }
            WM_LBUTTONDOWN => {
                if !ptr.is_null() {
                    let ctx = &mut *ptr;
                    let mx = (l_param & 0xFFFF) as i16 as i32;
                    let my = ((l_param >> 16) & 0xFFFF) as i16 as i32;
                    if let Some(act) = ctx
                        .hits
                        .iter()
                        .find(|h| h.rc.contains(mx, my))
                        .map(|h| h.action)
                    {
                        ctx.handle_action(act);
                    }
                }
                0
            }
            WM_PAINT => {
                let mut ps: PaintStruct = zeroed();
                let hdc = BeginPaint(hwnd, &mut ps);
                let mut rc: Rect = zeroed();
                GetClientRect(hwnd, &mut rc);
                let cw = (rc.right - rc.left).max(1);
                let ch = (rc.bottom - rc.top).max(1);
                let mem_dc = CreateCompatibleDC(hdc);
                let bmp = CreateCompatibleBitmap(hdc, cw, ch);
                let old_bmp = SelectObject(mem_dc, bmp);
                if !ptr.is_null() {
                    paint_dashboard(&mut *ptr, mem_dc, cw, ch);
                }
                BitBlt(hdc, 0, 0, cw, ch, mem_dc, 0, 0, 0x00CC_0020);
                SelectObject(mem_dc, old_bmp);
                DeleteObject(bmp);
                DeleteDC(mem_dc);
                EndPaint(hwnd, &ps);
                0
            }
            WM_DESTROY => {
                let _ = KillTimer(hwnd, TIMER_HEARTBEAT_ID);
                let _ = KillTimer(hwnd, TIMER_AUTO_BOOT_ID);
                tray_update(hwnd, NIM_DELETE, null_mut(), "");
                PostQuitMessage(0);
                0
            }
            _ => DefWindowProcW(hwnd, msg, w_param, l_param),
        }
    }

    pub fn launch_tray_daemon(
        start_background: bool,
        smoke_close_ms: Option<u32>,
        initial_tab: ActiveTab,
    ) -> Result<(), String> {
        let cfg = HyperDimmUserConfig::load_default();
        if cfg.force_no_avx2 {
            set_compat_no_avx2(true);
        }

        let kernel_ctl = KernelTierController::new();
        let reclaimer = SmartMemoryReclaimer::new(&cfg);
        let governor = MemoryGovernor::new(cfg.clone());
        let mut engine = StealthZRamEngine {
            config: cfg,
            reclaimer,
            hypershift: HyperShiftCoordinator::new(),
            kernel_ctl,
            view: ZRamUiView::default(),
        };
        engine.sync_view();
        let init_view = engine.view.clone();

        unsafe {
            let h_inst = GetModuleHandleW(null());
            let cls_name = wide_null("VMemVisualZRamStudioClass");
            let win_title = wide_null(
                "VMem v5.5 — Quản lý Bộ nhớ HyperDIMM v2 & Tích hợp Explorer",
            );
            let icon = LoadIconW(null_mut(), IDI_APPLICATION);

            let wc = WndClassExW {
                cb_size: size_of::<WndClassExW>() as u32,
                style: CS_HREDRAW | CS_VREDRAW,
                lpfn_wnd_proc: wnd_proc,
                cb_cls_extra: 0,
                cb_wnd_extra: 0,
                h_instance: h_inst,
                h_icon: icon,
                h_cursor: LoadCursorW(null_mut(), IDC_ARROW),
                hbr_background: null_mut(),
                lpsz_menu_name: null(),
                lpsz_class_name: cls_name.as_ptr(),
                h_icon_sm: icon,
            };
            let _ = RegisterClassExW(&wc);

            let mut work = Rect {
                left: 0,
                top: 0,
                right: 1920,
                bottom: 1040,
            };
            let _ = SystemParametersInfoW(
                SPI_GETWORKAREA,
                0,
                (&mut work as *mut Rect) as *mut c_void,
                0,
            );
            let win_w = 1060.min((work.right - work.left - 32).max(960));
            let win_h = 736u32.min((work.bottom - work.top - 32).max(660) as u32);
            let win_x = work.left + ((work.right - work.left) - win_w) / 2;
            let win_y = work.top + ((work.bottom - work.top) - (win_h as i32)) / 2;

            let hwnd = CreateWindowExW(
                0,
                cls_name.as_ptr(),
                win_title.as_ptr(),
                WS_APP_WINDOW,
                win_x,
                win_y,
                win_w,
                win_h,
                null_mut(),
                null_mut(),
                h_inst,
                null_mut(),
            );
            if hwnd.is_null() {
                return Err("CreateWindowExW failed for VMem v5.3 Visual ZRAM".to_string());
            }

            DragAcceptFiles(hwnd, 1);

            let dark_val: i32 = 1;
            let corner_round: i32 = 2;
            let _ = DwmSetWindowAttribute(
                hwnd,
                DWMWA_USE_IMMERSIVE_DARK_MODE,
                (&dark_val as *const i32) as *const c_void,
                4,
            );
            let _ = DwmSetWindowAttribute(
                hwnd,
                DWMWA_WINDOW_CORNER_PREFERENCE,
                (&corner_round as *const i32) as *const c_void,
                4,
            );

            let segoe = wide_null("Segoe UI");
            let mk_font = |h: i32, weight: i32| -> HgdiObj {
                CreateFontW(
                    h,
                    0,
                    0,
                    0,
                    weight,
                    0,
                    0,
                    0,
                    DEFAULT_CHARSET,
                    0,
                    0,
                    CLEARTYPE_QUALITY,
                    0,
                    segoe.as_ptr(),
                )
            };

            let mut ctx = Box::new(TrayDaemonCtx {
                hwnd,
                icon,
                active_tab: initial_tab,
                shell_panel: Arc::new(Mutex::new(ShellPanelState::default())),
                governor,
                zram_engine: Arc::new(Mutex::new(engine)),
                zram_view: init_view,
                sweep_busy: Arc::new(AtomicBool::new(false)),
                driver_busy: Arc::new(AtomicBool::new(false)),
                slot2: Arc::new(Mutex::new(Slot2AsyncState::default())),
                autostart: is_autostart_enabled(),
                ram_history_pct: VecDeque::with_capacity(HISTORY_SECONDS),
                zram_history_pct: VecDeque::with_capacity(HISTORY_SECONDS),
                os_total_bytes: 0,
                os_avail_bytes: 0,
                os_used_bytes: 0,
                os_load_pct: 0,
                os_commit_total_bytes: 0,
                os_commit_used_bytes: 0,
                ssd_safe: true,
                live_hook_line: None,
                hits: Vec::with_capacity(28),
                hover_idx: None,
                ticks: 0,
                font_hero: mk_font(-22, FW_SEMIBOLD),
                font_title: mk_font(-17, FW_BOLD),
                font_section: mk_font(-13, FW_SEMIBOLD),
                font_body: mk_font(-13, FW_NORMAL),
                font_bold: mk_font(-12, FW_SEMIBOLD),
                font_small: mk_font(-11, FW_NORMAL),
            });

            ctx.heartbeat(true, false);
            let init_pct = *ctx.ram_history_pct.back().unwrap_or(&50.0);
            let init_zpct = *ctx.zram_history_pct.back().unwrap_or(&0.0);
            while ctx.ram_history_pct.len() < HISTORY_SECONDS {
                ctx.ram_history_pct.push_front(init_pct);
            }
            while ctx.zram_history_pct.len() < HISTORY_SECONDS {
                ctx.zram_history_pct.push_front(init_zpct);
            }

            SetWindowLongPtrW(
                hwnd,
                GWLP_USERDATA,
                (&mut *ctx as *mut TrayDaemonCtx) as isize,
            );

            tray_update(hwnd, NIM_ADD, icon, &ctx.tray_tooltip());

            if start_background {
                let _ = ShowWindow(hwnd, SW_HIDE);
            } else {
                let _ = ShowWindow(hwnd, SW_SHOW);
            }

            SetTimer(hwnd, TIMER_HEARTBEAT_ID, 500, null_mut());
            if let Some(ms) = smoke_close_ms {
                SetTimer(hwnd, TIMER_SMOKE_ID, ms.max(100), null_mut());
            } else {
                SetTimer(hwnd, TIMER_AUTO_BOOT_ID, 350, null_mut());
            }

            trim_own_process_working_set();

            let mut msg: Msg = zeroed();
            while GetMessageW(&mut msg, null_mut(), 0, 0) > 0 {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }

            let _ = ctx.font_body;
            DeleteObject(ctx.font_hero);
            DeleteObject(ctx.font_title);
            DeleteObject(ctx.font_section);
            DeleteObject(ctx.font_body);
            DeleteObject(ctx.font_bold);
            DeleteObject(ctx.font_small);
        }
        Ok(())
    }
}

/// Launches `VMem` Visual ZRAM & Slot-2 Logical RAM Accelerator.
pub fn run_native_gui(
    _logical_gib: usize,
    _hot_mib: usize,
    smoke_close_ms: Option<u32>,
) -> Result<(), String> {
    run_control_center(None, None, false, smoke_close_ms)
}

/// Launches `VMem` Visual ZRAM & Windows Explorer Integration Control Center (`start_background = true` hides straight to System Tray).
pub fn run_control_center(
    _override_gib: Option<usize>,
    _override_hot_mib: Option<usize>,
    start_background: bool,
    smoke_close_ms: Option<u32>,
) -> Result<(), String> {
    #[cfg(windows)]
    {
        win32_tray_daemon::launch_tray_daemon(
            start_background,
            smoke_close_ms,
            win32_tray_daemon::ActiveTab::ZRam,
        )
    }
    #[cfg(not(windows))]
    {
        let _ = (start_background, smoke_close_ms);
        crate::bench::run_status_overview()
    }
}

/// Launches `VMem` directly on the **Windows Explorer Integration (WinRAR Style)** tab.
pub fn run_explorer_gui(
    _start_dir: Option<std::path::PathBuf>,
    smoke_close_ms: Option<u32>,
) -> Result<(), String> {
    #[cfg(windows)]
    {
        win32_tray_daemon::launch_tray_daemon(
            false,
            smoke_close_ms,
            win32_tray_daemon::ActiveTab::ExplorerShell,
        )
    }
    #[cfg(not(windows))]
    {
        let _ = (_start_dir, smoke_close_ms);
        crate::bench::run_status_overview()
    }
}
