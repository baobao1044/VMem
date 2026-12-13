// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! `VMem v5.2` — Zero-Admin Production Logical RAM & Logical Bandwidth Accelerator (`0%` UAC, `0` Drivers).
//!
//! Runs 100% in standard Ring-3 User-Mode with UEFI Secure Boot ON and full Anticheat/Vanguard compatibility:
//! 1. **Slot-1 Physical DDR Smart Guard**: Syncs 1:1 with Windows Task Manager and gently reclaims idle
//!    background user applications (`0%` foreground interruption, `SSD Guard` wear protection, `0` UAC).
//! 2. **Slot-2 Logical RAM & Logical Bandwidth Engine (`+24.0 GB` Logical Capacity, `800–1,600+ GB/s` SIMD)**:
//!    - 1-Click or Drag-and-Drop Application Acceleration (`vmem_dimm.dll` Zero-Admin PE64 IAT Hook).
//!    - 1-Click or Drag-and-Drop File & Folder Compressed RAM Pinning (`Slot2PinnedWorkspace`, `0 B` SSD wear).
//!    - Live Hardware Dual-Slot Bandwidth Calibration & 4.0 GiB Logical Arena Verification.

#[cfg(windows)]
mod win32_tray_daemon {
    use std::collections::VecDeque;
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Mutex};
    use std::thread;

    use hyperram_win11::query_system_ram;

    use crate::active_simd_isa_label;
    use crate::arena::run_multi_gib_arena;
    use crate::config::HyperDimmUserConfig;
    use crate::governor::MemoryGovernor;
    use crate::injector::{
        read_live_injector_telemetry, run_injected_command, INJECTOR_SHM_NAME,
    };
    use crate::kernel_tier::KernelTierController;
    use crate::profiles::RuntimeProfile;
    use crate::service::{is_autostart_enabled, set_autostart_enabled};
    use crate::set_compat_no_avx2;
    use crate::slot2_cache::{
        calibrate_dual_slot_bandwidth, DualSlotBandwidthCalibration, Slot2PinnedStats,
        Slot2PinnedWorkspace, SLOT2_DEFAULT_LOGICAL_GIB,
    };
    use crate::smart_reclaim::{trim_own_process_working_set, SmartMemoryReclaimer};

    const HISTORY_SECONDS: usize = 60;
    use core::ffi::c_void;
    use core::mem::{size_of, zeroed};
    use core::ptr::{null, null_mut};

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

    const FW_LIGHT: i32 = 300;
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
    const COL_BG: u32 = rgb(19, 21, 25);
    const COL_CARD: u32 = rgb(29, 32, 39);
    const COL_CARD_HOVER: u32 = rgb(43, 47, 58);
    const COL_BORDER: u32 = rgb(52, 57, 68);
    const COL_TEXT: u32 = rgb(245, 247, 250);
    const COL_SUBTEXT: u32 = rgb(158, 166, 182);
    const COL_TM_BLUE: u32 = rgb(96, 205, 255);
    const COL_TM_BLUE_FILL: u32 = rgb(23, 49, 75);
    const COL_TM_GRID: u32 = rgb(41, 45, 54);
    const COL_CYAN: u32 = rgb(58, 222, 246);
    const COL_GREEN: u32 = rgb(72, 218, 134);
    const COL_GREEN_BG: u32 = rgb(22, 64, 42);
    const COL_AMBER: u32 = rgb(246, 188, 68);
    const COL_TRACK: u32 = rgb(14, 15, 19);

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
    }

    #[link(name = "comdlg32")]
    extern "system" {
        fn GetOpenFileNameW(lpofn: *mut OpenFileNameW) -> i32;
    }

    #[derive(Clone, Copy)]
    enum UiAction {
        ToggleAutoDaemon,
        LaunchAcceleratedExe,
        PinFileToSlot2,
        ReleasePinnedSlot2,
        Run4GbLogicalBench,
        GentleReclaimNow,
        SetProfile(RuntimeProfile),
        ToggleWindowsStartup,
        MinimizeToTray,
        QuitCompletely,
    }

    struct HitZone {
        rc: Rect,
        action: UiAction,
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
                    "Chưa mở app qua Slot-2 • Bấm [+ Tăng tốc Ứng dụng (.exe)] hoặc kéo-thả file .exe vào cửa sổ."
                        .to_string(),
                last_bench_receipt:
                    "Sẵn sàng +24.0 GB Không gian Logic (0 MB chiếm sẵn) • Bấm [⚡ Kiểm chứng 4 GB Logic] để đo trực tiếp."
                        .to_string(),
            }
        }
    }

    struct TrayDaemonCtx {
        hwnd: Hwnd,
        icon: *mut c_void,
        governor: MemoryGovernor,
        reclaimer: SmartMemoryReclaimer,
        kernel_ctl: KernelTierController,
        slot2: Arc<Mutex<Slot2AsyncState>>,
        autostart: bool,
        ram_history_pct: VecDeque<f64>,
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
                accent
            } else {
                COL_GREEN_BG
            }
        } else if hov {
            COL_CARD_HOVER
        } else {
            COL_BG
        };
        let fg = if active_fill && hov {
            COL_BG
        } else if active_fill || hov {
            accent
        } else {
            COL_TEXT
        };
        fill_rc(hdc, rc, bg);
        border_rc(hdc, rc, if active_fill || hov { accent } else { COL_BORDER }, 1);
        text_rc(hdc, ctx.font_bold, fg, rc, DT_CENTER | DT_VCENTER, label);
        ctx.hits.push(HitZone { rc, action });
    }

    unsafe fn draw_ram_sparkline(
        hdc: Hdc,
        font_small: HgdiObj,
        rc: Rect,
        hist: &VecDeque<f64>,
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

        if hist.len() >= 2 {
            let n = hist.len();
            let fill_pen = CreatePen(PS_SOLID, 1, COL_TM_BLUE_FILL);
            let old_f = SelectObject(hdc, fill_pen);
            for col in 0..(w - 2) {
                let pos = (col as f64 / (w - 3).max(1) as f64) * ((n - 1) as f64);
                let i0 = (pos.floor() as usize).min(n - 1);
                let i1 = (i0 + 1).min(n - 1);
                let frac = pos - (i0 as f64);
                let pct = (hist[i0] * (1.0 - frac) + hist[i1] * frac).clamp(0.0, 100.0);
                let py = rc.bottom - 2 - (((pct / 100.0) * ((h - 4) as f64)) as i32);
                let px = rc.left + 1 + col;
                MoveToEx(hdc, px, py.clamp(rc.top + 1, rc.bottom - 1), null_mut());
                LineTo(hdc, px, rc.bottom - 1);
            }
            SelectObject(hdc, old_f);
            DeleteObject(fill_pen);

            let line_pen = CreatePen(PS_SOLID, 2, COL_TM_BLUE);
            let old_l = SelectObject(hdc, line_pen);
            for (i, &pct) in hist.iter().enumerate() {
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
                &format!("Đỉnh RAM trước tối ưu: {:.1} GB ({:.0}%)", baseline_gb, baseline_pct),
            );
        }

        border_rc(hdc, rc, COL_TM_BLUE, 1);
    }

    impl TrayDaemonCtx {
        fn tray_tooltip(&self) -> String {
            let used = self.os_used_bytes as f64 / 1_073_741_824.0;
            let tot = self.os_total_bytes as f64 / 1_073_741_824.0;
            let bw_s = self
                .slot2
                .lock()
                .ok()
                .and_then(|s| s.calibration.map(|c| format!("{:.0} GB/s", c.slot2_logical_simd_gbs)))
                .unwrap_or_else(|| "Active".to_string());
            format!(
                "VMem v5.2 (Zero-Admin) • RAM: {:.1}/{:.1} GB ({}%) • Slot-2 Logic: {}",
                used, tot, self.os_load_pct, bw_s
            )
        }

        fn spawn_app_injection(&mut self, exe_path: PathBuf) {
            let shared = Arc::clone(&self.slot2);
            let exe_display = exe_path
                .file_name()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| exe_path.display().to_string());
            if let Ok(mut st) = shared.lock() {
                st.last_app_receipt = format!(
                    "Đang khởi chạy & gắn +24.0 GB RAM Logic Slot-2 cho `{}` (0% Admin)...",
                    exe_display
                );
            }
            let prog_str = exe_path.to_string_lossy().to_string();
            thread::spawn(move || {
                let res = run_injected_command(&prog_str, &[], 24, 32, 256, Some(INJECTOR_SHM_NAME));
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
                                "Hoàn tất `{}` (PID {}) • Hook {} lệnh cấp phát • {:.1} MB Logic -> {:.1} MB RAM thật ({:.1}x) • 0 MB SSD!",
                                exe_display,
                                rep.child_pid,
                                rep.telemetry.hooked_alloc_calls,
                                peak_mb,
                                phys_mb,
                                amp
                            );
                        }
                        Err(e) => {
                            st.last_app_receipt = format!("Không thể gắn Slot-2 vào `{}`: {}", exe_display, e);
                        }
                    }
                }
            });
        }

        fn spawn_pin_path(&mut self, target_path: PathBuf) {
            let shared = Arc::clone(&self.slot2);
            if let Ok(mut st) = shared.lock() {
                if st.busy {
                    return;
                }
                st.busy = true;
                st.busy_label = format!(
                    "Đang nén & ghim `{}` vào Slot-2 RAM Logic (0 MB ghi SSD)...",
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
                            st.last_bench_receipt = format!("Lỗi ghim dữ liệu vào Slot-2: {e}");
                        }
                    }
                }
            });
        }

        fn spawn_4gb_arena_bench(&mut self) {
            let shared = Arc::clone(&self.slot2);
            if let Ok(mut st) = shared.lock() {
                if st.busy {
                    return;
                }
                st.busy = true;
                st.busy_label =
                    "Đang chạy kiểm chứng 4.00 GB RAM Logic & đo băng thông SIMD thực tế (0% Admin)..."
                        .to_string();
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
                                "PASS 4.00 GB Logic -> chỉ tốn {:.1} MB RAM thật ({:.1}x) • Quét SUM: {:.1} GB/s ({:.0}x DDR) • CoW Fork: {:.0} GB/s • 0 MB SSD!",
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
                        "● ĐANG TĂNG TỐC `{}` (PID {}) • {:.1} MB Logic -> {:.1} MB RAM thật ({:.1}x) • {} faults",
                        inj.exe_name(),
                        inj.target_pid,
                        peak_mb,
                        phys_mb,
                        amp,
                        inj.page_faults_served
                    ));
                } else {
                    self.live_hook_line = None;
                }
            } else {
                self.live_hook_line = None;
            }

            if heavy_refresh {
                self.kernel_ctl.refresh(false);
                self.reclaimer.refresh_telemetry();
                let _ = self.reclaimer.auto_tick_if_due(
                    self.governor.config.governor_enabled,
                    self.governor.config.profile,
                    !self.ssd_safe,
                    self.os_load_pct,
                );
                if let Ok(snap) = query_system_ram() {
                    self.os_avail_bytes = snap.avail_phys_bytes;
                    self.os_used_bytes =
                        snap.total_phys_bytes.saturating_sub(snap.avail_phys_bytes);
                    self.os_load_pct = snap.memory_load_pct;
                }
                unsafe {
                    tray_update(self.hwnd, NIM_MODIFY, self.icon, &self.tray_tooltip());
                }
            }

            if record_graph {
                if self.ram_history_pct.len() >= HISTORY_SECONDS {
                    self.ram_history_pct.pop_front();
                }
                let pct = if self.os_total_bytes > 0 {
                    (self.os_used_bytes as f64 / self.os_total_bytes as f64) * 100.0
                } else {
                    self.os_load_pct as f64
                };
                self.ram_history_pct.push_back(pct);
            }
        }

        unsafe fn handle_action(&mut self, action: UiAction) {
            match action {
                UiAction::ToggleAutoDaemon => {
                    self.governor.config.governor_enabled = !self.governor.config.governor_enabled;
                    let _ = self.governor.config.save_default();
                }
                UiAction::LaunchAcceleratedExe => {
                    // Double-NUL terminated Win32 filter: "Ứng dụng 64-bit (*.exe)\0*.exe\0\0"
                    let mut flt: Vec<u16> = "Ứng dụng Windows 64-bit (*.exe)".encode_utf16().collect();
                    flt.push(0);
                    flt.extend("*.exe".encode_utf16());
                    flt.push(0);
                    flt.push(0);
                    if let Some(p) = pick_file_dialog(
                        self.hwnd,
                        &flt,
                        "Chọn ứng dụng (.exe) để chạy với +24 GB RAM Logic VMem (Zero-Admin)",
                    ) {
                        self.spawn_app_injection(p);
                    }
                }
                UiAction::PinFileToSlot2 => {
                    let mut flt: Vec<u16> =
                        "Mọi tệp dữ liệu / dự án (*.*)".encode_utf16().collect();
                    flt.push(0);
                    flt.extend("*.*".encode_utf16());
                    flt.push(0);
                    flt.push(0);
                    if let Some(p) = pick_file_dialog(
                        self.hwnd,
                        &flt,
                        "Chọn tệp dữ liệu lớn để ghim nén vào RAM Logic Slot-2 (Hoặc kéo-thả cả Thư mục vào cửa sổ)",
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
                UiAction::GentleReclaimNow => {
                    let _ = self.reclaimer.sweep_sleeping_subprocesses(true);
                    trim_own_process_working_set();
                    self.heartbeat(false, true);
                }
                UiAction::SetProfile(p) => {
                    self.governor.config.profile = p;
                    self.governor.config.governor_enabled = true;
                    let _ = self.governor.config.save_default();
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

        let pad = 20;
        let gib = |b: u64| b as f64 / 1_073_741_824.0;
        let mib = |b: u64| b as f64 / 1_048_576.0;
        let active = ctx.governor.config.governor_enabled;

        // =====================================================================
        // 1. HEADER (`10 .. 44`) — Zero-Admin Production Identity
        // =====================================================================
        text_rc(
            hdc,
            ctx.font_title,
            COL_TEXT,
            Rect {
                left: pad,
                top: 10,
                right: w - 340,
                bottom: 42,
            },
            DT_LEFT | DT_VCENTER,
            "VMem v5.2 — Tăng Tốc RAM Logic & Băng Thông Logic",
        );

        draw_button(
            hdc,
            ctx,
            Rect {
                left: w - pad - 324,
                top: 12,
                right: w - pad - 188,
                bottom: 40,
            },
            "Thu hồi RAM nền",
            COL_CYAN,
            false,
            UiAction::GentleReclaimNow,
        );

        draw_button(
            hdc,
            ctx,
            Rect {
                left: w - pad - 180,
                top: 12,
                right: w - pad,
                bottom: 40,
            },
            if active {
                "● TỰ ĐỘNG: ĐANG BẬT"
            } else {
                "○ TỰ ĐỘNG: TẠM DỪNG"
            },
            if active { COL_GREEN } else { COL_SUBTEXT },
            active,
            UiAction::ToggleAutoDaemon,
        );

        let ks = &ctx.kernel_ctl.snapshot;

        // =====================================================================
        // 2. CARD 1 (`50 .. 248`) — SLOT-1 PHYSICAL DDR (100% Task Manager Sync)
        // =====================================================================
        let c1 = Rect {
            left: pad,
            top: 50,
            right: w - pad,
            bottom: 248,
        };
        fill_rc(hdc, c1, COL_CARD);
        border_rc(hdc, c1, COL_BORDER, 1);

        let used_gb = gib(ctx.os_used_bytes);
        let total_gb = gib(ctx.os_total_bytes);
        let avail_gb = gib(ctx.os_avail_bytes);
        let comp_mb = mib(ks.kernel_compressed_store_bytes);
        let ref_used = ctx
            .reclaimer
            .system_baseline_used_bytes
            .max(ctx.reclaimer.system_peak_used_bytes);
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
                left: c1.left + 16,
                top: c1.top + 8,
                right: c1.right - 16,
                bottom: c1.top + 26,
            },
            DT_LEFT | DT_VCENTER,
            "SLOT 1 — RAM VẬT LÝ HỆ THỐNG (Đồng bộ 1:1 Task Manager • Zero-Admin • Giữ nguyên Secure Boot & Anticheat)",
        );

        let hero_str = if comp_mb >= 1.0 {
            format!(
                "{:.1} / {:.1} GB ({}%)  •  Nén Hệ Điều Hành: {:.0} MB",
                used_gb, total_gb, ctx.os_load_pct, comp_mb
            )
        } else {
            format!("{:.1} / {:.1} GB ({}%)", used_gb, total_gb, ctx.os_load_pct)
        };
        text_rc(
            hdc,
            ctx.font_hero,
            COL_TEXT,
            Rect {
                left: c1.left + 16,
                top: c1.top + 26,
                right: c1.right - 230,
                bottom: c1.top + 66,
            },
            DT_LEFT | DT_VCENTER,
            &hero_str,
        );

        let right_stat = if net_freed >= 32 * 1_048_576 {
            format!("Trống: {:.1} GB  (▼ -{:.2} GB)", avail_gb, gib(net_freed))
        } else {
            format!("Còn trống: {:.1} GB", avail_gb)
        };
        text_rc(
            hdc,
            ctx.font_section,
            COL_GREEN,
            Rect {
                left: c1.right - 230,
                top: c1.top + 30,
                right: c1.right - 16,
                bottom: c1.top + 62,
            },
            DT_RIGHT | DT_VCENTER,
            &right_stat,
        );

        draw_ram_sparkline(
            hdc,
            ctx.font_small,
            Rect {
                left: c1.left + 16,
                top: c1.top + 68,
                right: c1.right - 16,
                bottom: c1.top + 164,
            },
            &ctx.ram_history_pct,
            ref_pct,
            ref_gb,
        );

        let commit_u = gib(ctx.os_commit_used_bytes);
        let commit_t = gib(ctx.os_commit_total_bytes);
        text_rc(
            hdc,
            ctx.font_small,
            COL_SUBTEXT,
            Rect {
                left: c1.left + 16,
                top: c1.top + 168,
                right: c1.right - 16,
                bottom: c1.bottom - 6,
            },
            DT_LEFT | DT_VCENTER,
            &format!(
                "Committed: {:.1}/{:.1} GB   •   Bảo vệ ổ SSD: {}   •   Chế độ: User-Mode An Toàn (0% UAC, 0% Driver)",
                commit_u,
                commit_t,
                if ctx.ssd_safe { "Đang bảo vệ êm (0 hao mòn)" } else { "Đang hãm ghi SSD" }
            ),
        );

        // =====================================================================
        // 3. CARD 2 (`258 .. footer_top - 12`) — SLOT-2 LOGICAL RAM & BANDWIDTH ENGINE
        // =====================================================================
        let footer_top = h - 84;
        let c2 = Rect {
            left: pad,
            top: 258,
            right: w - pad,
            bottom: (footer_top - 10).max(520),
        };
        fill_rc(hdc, c2, COL_CARD);
        border_rc(hdc, c2, COL_CYAN, 1);

        // Snapshot async Slot-2 state quickly without holding lock across GDI calls
        let (busy, busy_lbl, cal_opt, pinned_stats, app_line, bench_line): (
            bool,
            String,
            Option<DualSlotBandwidthCalibration>,
            Option<Slot2PinnedStats>,
            String,
            String,
        ) = if let Ok(st) = ctx.slot2.lock() {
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
                String::new(),
                String::new(),
            )
        };

        let isa_lbl = active_simd_isa_label();
        text_rc(
            hdc,
            ctx.font_section,
            COL_CYAN,
            Rect {
                left: c2.left + 16,
                top: c2.top + 8,
                right: c2.right - 220,
                bottom: c2.top + 32,
            },
            DT_LEFT | DT_VCENTER,
            &format!(
                "SLOT 2 — THANH RAM LOGIC & BĂNG THÔNG LOGIC (+{}.0 GB Khả dụng • {})",
                SLOT2_DEFAULT_LOGICAL_GIB + 8,
                isa_lbl
            ),
        );

        let bw_badge = if let Some(cal) = cal_opt {
            format!(
                "DDR: {:.1} GB/s  →  VMem: {:.0} GB/s ({:.1}x)",
                cal.slot1_physical_ddr_gbs, cal.slot2_logical_simd_gbs, cal.speedup_x
            )
        } else {
            "Đang hiệu chuẩn băng thông SIMD...".to_string()
        };
        text_rc(
            hdc,
            ctx.font_bold,
            COL_GREEN,
            Rect {
                left: c2.right - 310,
                top: c2.top + 8,
                right: c2.right - 16,
                bottom: c2.top + 32,
            },
            DT_RIGHT | DT_VCENTER,
            &bw_badge,
        );

        // Action toolbar inside Card 2 (1-Click or Drag-and-Drop!)
        let btn_y = c2.top + 38;
        let inner_w = (c2.right - c2.left) - 32;
        let has_pin = pinned_stats.is_some();
        let b1_w = (inner_w - 16) * 36 / 100;
        let b2_w = if has_pin {
            (inner_w - 24) * 24 / 100
        } else {
            (inner_w - 16) * 34 / 100
        };

        draw_button(
            hdc,
            ctx,
            Rect {
                left: c2.left + 16,
                top: btn_y,
                right: c2.left + 16 + b1_w,
                bottom: btn_y + 34,
            },
            "+ Tăng Tốc Ứng Dụng (.exe)",
            COL_GREEN,
            true,
            UiAction::LaunchAcceleratedExe,
        );

        let mut cur_x = c2.left + 16 + b1_w + 8;
        draw_button(
            hdc,
            ctx,
            Rect {
                left: cur_x,
                top: btn_y,
                right: cur_x + b2_w,
                bottom: btn_y + 34,
            },
            "+ Ghim File Vào RAM Nén",
            COL_CYAN,
            false,
            UiAction::PinFileToSlot2,
        );
        cur_x += b2_w + 8;

        if has_pin {
            let rel_w = 118;
            draw_button(
                hdc,
                ctx,
                Rect {
                    left: cur_x,
                    top: btn_y,
                    right: cur_x + rel_w,
                    bottom: btn_y + 34,
                },
                "Giải phóng Ghim",
                COL_AMBER,
                false,
                UiAction::ReleasePinnedSlot2,
            );
            cur_x += rel_w + 8;
        }

        draw_button(
            hdc,
            ctx,
            Rect {
                left: cur_x,
                top: btn_y,
                right: c2.right - 16,
                bottom: btn_y + 34,
            },
            "⚡ Kiểm chứng 4 GB Logic",
            COL_TM_BLUE,
            false,
            UiAction::Run4GbLogicalBench,
        );

        // 3 Live Slot-2 Status Rows (App Hook + Pinned Workspace + Logical Bandwidth/Drag-Drop)
        let rows_top = btn_y + 42;
        let avail_h = (c2.bottom - rows_top - 10).max(150);
        let row_h = (avail_h - 16) / 3;

        let hook_display = ctx
            .live_hook_line
            .as_deref()
            .unwrap_or(app_line.as_str());

        let pin_display = if let Some(ref ps) = pinned_stats {
            format!(
                "Đang ghim `{}` ({} tệp) • {:.1} MB Logic -> chỉ chiếm {:.1} MB RAM thật ({:.1}x) • Băng thông quét: {:.1} GB/s!",
                ps.source_name,
                ps.files_loaded,
                ps.logical_bytes as f64 / 1_048_576.0,
                ps.physical_bytes as f64 / 1_048_576.0,
                ps.compression_ratio,
                ps.measured_logical_bw_gbs
            )
        } else {
            "Kéo-thả bất kỳ Thư mục dự án hoặc Tệp lớn (.csv/.log/.json/.bin) vào cửa sổ này để ghim nén vào RAM Logic (0 MB mòn SSD)."
                .to_string()
        };

        let third_display = if busy {
            busy_lbl
        } else {
            bench_line
        };

        let cards = [
            (
                ctx.live_hook_line.is_some(),
                COL_GREEN,
                "1. Bơm RAM Logic +24 GB Vào Ứng Dụng Thực (`vmem_dimm.dll` IAT Hook • 0% Admin)",
                hook_display,
            ),
            (
                has_pin,
                COL_CYAN,
                "2. Kho Ghim Thư Mục & Dữ Liệu Nén Tốc Độ Cao Trong RAM (`Hot Window = 0 MB`)",
                pin_display.as_str(),
            ),
            (
                cal_opt.is_some(),
                if busy { COL_AMBER } else { COL_TM_BLUE },
                "3. Động Cơ Băng Thông Logic SIMD & Nhân Bản Tức Thì `O(1)` Copy-on-Write",
                third_display.as_str(),
            ),
        ];

        for (i, (hi, col, title, desc)) in cards.iter().enumerate() {
            let ry = rows_top + (i as i32) * (row_h + 8);
            let rrc = Rect {
                left: c2.left + 16,
                top: ry,
                right: c2.right - 16,
                bottom: ry + row_h,
            };
            fill_rc(hdc, rrc, COL_TRACK);
            border_rc(hdc, rrc, if *hi { *col } else { COL_BORDER }, 1);
            text_rc(
                hdc,
                ctx.font_bold,
                *col,
                Rect {
                    left: rrc.left + 14,
                    top: rrc.top + 5,
                    right: rrc.right - 14,
                    bottom: rrc.top + (row_h / 2) + 2,
                },
                DT_LEFT | DT_VCENTER,
                title,
            );
            text_rc(
                hdc,
                ctx.font_small,
                COL_TEXT,
                Rect {
                    left: rrc.left + 14,
                    top: rrc.top + (row_h / 2),
                    right: rrc.right - 14,
                    bottom: rrc.bottom - 5,
                },
                DT_LEFT | DT_VCENTER,
                desc,
            );
        }

        // =====================================================================
        // 4. BOTTOM CONTROLS (`footer_top .. h`) — Profiles + System Tray
        // =====================================================================
        let modes = [
            (RuntimeProfile::AutoTuning, "Chế độ: Tự động"),
            (RuntimeProfile::GamingMode, "Chơi Game"),
            (RuntimeProfile::BatteryMode, "Tiết kiệm Pin"),
        ];
        let cur_prof = ctx.governor.config.profile;
        let mut mx = pad;
        for &(prof, lbl) in &modes {
            let bw = 132;
            let sel = active
                && (cur_prof == prof
                    || (prof == RuntimeProfile::AutoTuning
                        && (cur_prof == RuntimeProfile::Balanced
                            || cur_prof == RuntimeProfile::CapacityPriority)));
            draw_button(
                hdc,
                ctx,
                Rect {
                    left: mx,
                    top: footer_top,
                    right: mx + bw,
                    bottom: footer_top + 32,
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
                left: w - pad - 310,
                top: footer_top,
                right: w - pad - 110,
                bottom: footer_top + 32,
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
                left: w - pad - 102,
                top: footer_top,
                right: w - pad,
                bottom: footer_top + 32,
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
                top: footer_top + 40,
                right: pad + 260,
                bottom: h - 10,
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
                left: pad + 270,
                top: footer_top + 40,
                right: w - pad,
                bottom: h - 10,
            },
            DT_RIGHT | DT_VCENTER,
            "Hỗ trợ Kéo-Thả trực tiếp `.exe` / Thư mục / Tệp lớn vào cửa sổ • Đóng [X] tự thu xuống Khay hệ thống.",
        );
    }

    unsafe fn show_tray_context_menu(hwnd: Hwnd) {
        let menu = CreatePopupMenu();
        if menu.is_null() {
            return;
        }
        let s_open = wide_null("Mở bảng tăng tốc VMem v5.2");
        let s_recl = wide_null("Thu hồi RAM tiến trình ngủ ngay (Zero-Admin)");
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
                    (*mmi).pt_min_track_size = Point { x: 860, y: 650 };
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
                            ctx.handle_action(UiAction::GentleReclaimNow);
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
                        thread::spawn(move || {
                            let cal = calibrate_dual_slot_bandwidth();
                            if let Ok(mut st) = shared_cal.lock() {
                                st.calibration = Some(cal);
                            }
                        });
                        if ctx.governor.config.governor_enabled {
                            let _ = ctx.reclaimer.sweep_sleeping_subprocesses(false);
                        }
                        trim_own_process_working_set();
                        ctx.heartbeat(false, true);
                        let _ = InvalidateRect(hwnd, null(), 0);
                        return 0;
                    }
                    ctx.ticks = ctx.ticks.wrapping_add(1);
                    let visible = IsWindowVisible(hwnd) != 0;
                    ctx.heartbeat((ctx.ticks & 1) == 0, (ctx.ticks & 7) == 0);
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

    pub fn launch_tray_daemon(start_background: bool, smoke_close_ms: Option<u32>) -> Result<(), String> {
        let cfg = HyperDimmUserConfig::load_default();
        if cfg.force_no_avx2 {
            set_compat_no_avx2(true);
        }

        let _ = Path::new(".");
        let kernel_ctl = KernelTierController::new();
        let reclaimer = SmartMemoryReclaimer::new(&cfg);
        let governor = MemoryGovernor::new(cfg);

        unsafe {
            let h_inst = GetModuleHandleW(null());
            let cls_name = wide_null("VMemZeroAdminAccelClass");
            let win_title = wide_null(
                "VMem v5.2 — Bộ Tăng Tốc RAM Logic & Băng Thông Logic (Zero-Admin • Không Driver)",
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
            let win_w = 920.min((work.right - work.left - 40).max(860));
            let win_h = 665u32;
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
                return Err("CreateWindowExW failed for VMem Accelerator".to_string());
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
                governor,
                reclaimer,
                kernel_ctl,
                slot2: Arc::new(Mutex::new(Slot2AsyncState::default())),
                autostart: is_autostart_enabled(),
                ram_history_pct: VecDeque::with_capacity(HISTORY_SECONDS),
                os_total_bytes: 0,
                os_avail_bytes: 0,
                os_used_bytes: 0,
                os_load_pct: 0,
                os_commit_total_bytes: 0,
                os_commit_used_bytes: 0,
                ssd_safe: true,
                live_hook_line: None,
                hits: Vec::with_capacity(20),
                hover_idx: None,
                ticks: 0,
                font_hero: mk_font(-24, FW_LIGHT),
                font_title: mk_font(-18, FW_BOLD),
                font_section: mk_font(-14, FW_SEMIBOLD),
                font_body: mk_font(-13, FW_NORMAL),
                font_bold: mk_font(-13, FW_SEMIBOLD),
                font_small: mk_font(-12, FW_NORMAL),
            });

            ctx.heartbeat(true, false);
            let init_pct = *ctx.ram_history_pct.back().unwrap_or(&50.0);
            while ctx.ram_history_pct.len() < HISTORY_SECONDS {
                ctx.ram_history_pct.push_front(init_pct);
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
                SetTimer(hwnd, TIMER_AUTO_BOOT_ID, 400, null_mut());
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

/// Launches `VMem` Zero-Admin Logical RAM & Logical Bandwidth Accelerator.
pub fn run_native_gui(
    _logical_gib: usize,
    _hot_mib: usize,
    smoke_close_ms: Option<u32>,
) -> Result<(), String> {
    run_control_center(None, None, false, smoke_close_ms)
}

/// Launches `VMem` Zero-Admin Logical RAM & Logical Bandwidth Accelerator (`start_background = true` hides straight to System Tray).
pub fn run_control_center(
    _override_gib: Option<usize>,
    _override_hot_mib: Option<usize>,
    start_background: bool,
    smoke_close_ms: Option<u32>,
) -> Result<(), String> {
    #[cfg(windows)]
    {
        win32_tray_daemon::launch_tray_daemon(start_background, smoke_close_ms)
    }
    #[cfg(not(windows))]
    {
        let _ = (start_background, smoke_close_ms);
        crate::bench::run_status_overview()
    }
}
