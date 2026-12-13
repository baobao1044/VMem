// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! `VMem` — Autonomous System-Wide RAM Expansion & Silent System-Tray Daemon (`0%` interruption).
//!
//! Operates 100% automatically in the background under the Windows System Tray without requiring
//! the user to press any buttons:
//! 1. **Ring-0 Kernel Memory Compression (`MemCompression`)**: Keeps aged pages compressed inside
//!    physical RAM (reflected directly in Windows Task Manager's `In use (Compressed)` counter)
//!    rather than spilling onto slow SATA/NVMe SSD `pagefile.sys`.
//! 2. **Ring-0 Cross-Process CoW Page Combining (`MiCombineIdenticalPages`)**: Deduplicates identical
//!    4 KiB physical frames across Chrome, IDEs, and Windows services in-place inside hardware page
//!    tables (`0` page eviction, `0` app pause, `0%` interruption).
//! 3. **Ring-0 WDM Swap Block Driver Monitor (`vmem_zram.sys`)**: Tracks live status of the `8.0 GiB`
//!    `#![no_std]` pure-Rust compressed RAM virtual swap driver (`\Device\VMemZRam0`).

#[cfg(windows)]
mod win32_tray_daemon {
    use std::collections::VecDeque;

    use hyperram_win11::query_system_ram;

    use crate::config::HyperDimmUserConfig;
    use crate::driver_ctl::{
        query_live_zram_driver_stats, query_riot_vanguard_running, query_zram_service_running,
    };
    use crate::governor::MemoryGovernor;
    use crate::kernel_tier::KernelTierController;
    use crate::profiles::RuntimeProfile;
    use crate::service::{is_autostart_enabled, set_autostart_enabled};
    use crate::set_compat_no_avx2;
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
    const IDI_SHIELD: *const u16 = 32518usize as *const u16;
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
    const CMD_TRAY_COMBINE_NOW: usize = 4002;
    const CMD_TRAY_EXIT: usize = 4003;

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
    }

    #[derive(Clone, Copy)]
    enum UiAction {
        ToggleAutoDaemon,
        SetProfile(RuntimeProfile),
        ToggleWindowsStartup,
        MinimizeToTray,
        QuitCompletely,
    }

    struct HitZone {
        rc: Rect,
        action: UiAction,
    }

    struct TrayDaemonCtx {
        hwnd: Hwnd,
        icon: *mut c_void,
        governor: MemoryGovernor,
        reclaimer: SmartMemoryReclaimer,
        kernel_ctl: KernelTierController,
        zram_service_running: bool,
        autostart: bool,
        ram_history_pct: VecDeque<f64>,
        os_total_bytes: u64,
        os_avail_bytes: u64,
        os_used_bytes: u64,
        os_load_pct: u32,
        os_commit_total_bytes: u64,
        os_commit_used_bytes: u64,
        ssd_safe: bool,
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
                &format!("Mức RAM trước khi mở rộng: {:.1} GB ({:.0}%)", baseline_gb, baseline_pct),
            );
        }

        border_rc(hdc, rc, COL_TM_BLUE, 1);
    }

    impl TrayDaemonCtx {
        fn tray_tooltip(&self) -> String {
            let used = self.os_used_bytes as f64 / 1_073_741_824.0;
            let tot = self.os_total_bytes as f64 / 1_073_741_824.0;
            let comp_mb = self.kernel_ctl.snapshot.kernel_compressed_store_bytes as f64 / 1_048_576.0;
            format!(
                "VMem (Tự động chạy ngầm) • RAM: {:.1}/{:.1} GB ({}%) • Kho nén Ring-0: {:.0} MB",
                used, tot, self.os_load_pct, comp_mb
            )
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

            if heavy_refresh {
                // Refresh Ring-0 MemoryCompression + periodic zero-interruption CoW Page Combining!
                self.kernel_ctl.refresh(false);
                if (self.ticks % 24) == 0 {
                    self.zram_service_running = query_zram_service_running();
                }

                // Seamless cold-page feeder into Ring-0 MemoryCompression (0% interruption, active PIDs untouched!)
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
        // 1. HEADER (`12 .. 46`) — Autonomous Status (Zero Manual Buttons Needed!)
        // =====================================================================
        text_rc(
            hdc,
            ctx.font_title,
            COL_TEXT,
            Rect {
                left: pad,
                top: 10,
                right: w - 210,
                bottom: 42,
            },
            DT_LEFT | DT_VCENTER,
            "VMem — Mở rộng RAM Toàn Hệ thống (Tự động chạy ngầm)",
        );

        draw_button(
            hdc,
            ctx,
            Rect {
                left: w - pad - 184,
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
        // 2. CARD 1 (`54 .. 264`) — SYSTEM RAM & RING-0 COMPRESSED STORE (100% Task Manager Sync)
        // =====================================================================
        let c1 = Rect {
            left: pad,
            top: 54,
            right: w - pad,
            bottom: 264,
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
                bottom: c1.top + 28,
            },
            DT_LEFT | DT_VCENTER,
            "RAM HỆ THỐNG WINDOWS (Đồng bộ 1:1 Task Manager • Mọi ứng dụng chạy liền mạch 0% gián đoạn)",
        );

        let hero_str = if comp_mb >= 1.0 {
            format!(
                "{:.1} / {:.1} GB ({}%)  •  Kho Nén Ring-0: {:.0} MB",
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
                top: c1.top + 28,
                right: c1.right - 230,
                bottom: c1.top + 70,
            },
            DT_LEFT | DT_VCENTER,
            &hero_str,
        );

        let right_stat = if net_freed >= 32 * 1_048_576 {
            format!(
                "Trống: {:.1} GB  (▼ -{:.2} GB)",
                avail_gb,
                gib(net_freed)
            )
        } else {
            format!("Còn trống: {:.1} GB", avail_gb)
        };
        text_rc(
            hdc,
            ctx.font_section,
            COL_GREEN,
            Rect {
                left: c1.right - 230,
                top: c1.top + 34,
                right: c1.right - 16,
                bottom: c1.top + 66,
            },
            DT_RIGHT | DT_VCENTER,
            &right_stat,
        );

        draw_ram_sparkline(
            hdc,
            ctx.font_small,
            Rect {
                left: c1.left + 16,
                top: c1.top + 74,
                right: c1.right - 16,
                bottom: c1.top + 174,
            },
            &ctx.ram_history_pct,
            ref_pct,
            ref_gb,
        );

        let commit_u = gib(ctx.os_commit_used_bytes);
        let commit_t = gib(ctx.os_commit_total_bytes);
        let pf_u = gib(ks.pagefile_in_use_bytes);
        let pf_t = gib(ks.pagefile_allocated_bytes);
        text_rc(
            hdc,
            ctx.font_small,
            COL_SUBTEXT,
            Rect {
                left: c1.left + 16,
                top: c1.top + 180,
                right: c1.right - 16,
                bottom: c1.bottom - 8,
            },
            DT_LEFT | DT_VCENTER,
            &format!(
                "Cam kết (Committed): {:.1}/{:.1} GB   •   Swap ổ SSD (pagefile.sys): {:.2}/{:.2} GB   •   Bảo vệ ổ SSD: {}",
                commit_u,
                commit_t,
                pf_u,
                pf_t,
                if ctx.ssd_safe { "Đang bảo vệ êm" } else { "Đang hãm ghi SSD" }
            ),
        );

        // =====================================================================
        // 3. CARD 2 (`276 .. h - 98`) — 3 RING-0 / SYSTEM-WIDE EXPANSION LAYERS
        // =====================================================================
        let footer_top = h - 86;
        let c2 = Rect {
            left: pad,
            top: 276,
            right: w - pad,
            bottom: (footer_top - 12).max(500),
        };
        fill_rc(hdc, c2, COL_CARD);
        border_rc(hdc, c2, COL_BORDER, 1);

        text_rc(
            hdc,
            ctx.font_section,
            COL_CYAN,
            Rect {
                left: c2.left + 16,
                top: c2.top + 10,
                right: c2.right - 16,
                bottom: c2.top + 34,
            },
            DT_LEFT | DT_VCENTER,
            "3 TẦNG MỞ RỘNG BỘ NHỚ NHÂN WINDOWS (TỰ ĐỘNG • 0% ĐÓNG BĂNG ỨNG DỤNG)",
        );

        let inner_top = c2.top + 40;
        let inner_h = (c2.bottom - inner_top - 12).max(165);
        let row_h = (inner_h - 16) / 3;

        let zram_desc = if ctx.zram_service_running {
            if let Some(zs) = query_live_zram_driver_stats() {
                let log_mb = (zs.active_non_zero_pages * 4096) as f64 / 1_048_576.0;
                let pool_mb = zs.compressed_pool_bytes as f64 / 1_048_576.0;
                let ratio = if pool_mb > 0.1 { log_mb / pool_mb } else { 1.0 };
                format!(
                    "ĐANG CHẠY TRONG RING-0 (`\\Device\\VMemZRam0`) • Đang nén {:.1} MB -> {:.1} MB RAM ({:.2}x) • R/W: {}/{}",
                    log_mb, pool_mb, ratio, zs.total_read_requests, zs.total_write_requests
                )
            } else {
                "ĐANG CHẠY TRONG RING-0 (`\\Device\\VMemZRam0` — 8.0 GB Swap Nén BDI-16 + LZ4K ưu tiên trước ổ SSD)!".to_string()
            }
        } else if ks.zram_driver_sys_built && ks.secure_boot_enabled {
            "Đã biên dịch & ký số `vmem_zram.sys` • Đang bật Secure Boot (tắt Secure Boot + bật TestSigning để nạp Ring-0).".to_string()
        } else if ks.zram_driver_sys_built && !ks.test_signing_enabled {
            if query_riot_vanguard_running() {
                "Riot Vanguard (`vgk.sys`) tự xóa cờ TestSigning lúc boot • Tạm chuyển `vgk` sang `demand` nếu muốn nạp `vmem_zram.sys`.".to_string()
            } else {
                "Secure Boot đã TẮT & `vmem_zram.sys` đã ký SHA-256 • Bật `bcdedit /set testsigning on` + Restart để nạp +8.0 GB Ring-0.".to_string()
            }
        } else if ks.zram_driver_sys_built {
            "Sẵn sàng nạp ngay! Chạy `vmem-dimm driver install` để gắn +7.0 GB Swap Nén Ring-0 vào Windows Commit.".to_string()
        } else {
            "Chưa thấy file `vmem_zram.sys` (Chạy `vmem-dimm driver build` để biên dịch từ crates/vmem-zram).".to_string()
        };

        let layers = [
            (
                ks.kernel_compression_active,
                COL_GREEN,
                "● Tầng 1 — Kho Nén RAM Nhân Windows (Ring-0 Memory Compression)",
                if ks.kernel_compression_active {
                    format!(
                        "Đang bật trực tiếp trong nhân Windows • Đang nén giữ {:.1} MB ngay trong RAM thay vì đẩy xuống ổ SSD SATA.",
                        comp_mb
                    )
                } else {
                    "Chưa bật — hãy chạy VMem với quyền Administrator để kích hoạt kho nén nhân Ring-0.".to_string()
                },
            ),
            (
                ks.is_elevated_admin,
                COL_CYAN,
                "● Tầng 2 — Gộp Trang Trùng Lặp Liên Tiến Trình (Ring-0 CoW Page Combining)",
                if ks.is_elevated_admin {
                    format!(
                        "Đang quét định kỳ ngầm • Đã gộp {} trang 4 KiB trùng nhau ({:.1} MB) giữa Chrome/IDE/Windows với 0% gián đoạn.",
                        ks.cumulative_cow_pages_combined,
                        (ks.cumulative_cow_pages_combined * 4096) as f64 / 1_048_576.0
                    )
                } else {
                    "Cần quyền Administrator (`SeProfileSingleProcessPrivilege`) để gộp trang CoW toàn hệ thống.".to_string()
                },
            ),
            (
                ctx.zram_service_running,
                if ctx.zram_service_running {
                    COL_GREEN
                } else {
                    COL_AMBER
                },
                "● Tầng 3 — Thiết Bị Swap Nén Nhân `vmem_zram.sys` (8.0 GB Ring-0 WDM zram)",
                zram_desc,
            ),
        ];

        for (i, (is_on, col, title, desc)) in layers.iter().enumerate() {
            let ly = inner_top + (i as i32) * (row_h + 8);
            let lrc = Rect {
                left: c2.left + 16,
                top: ly,
                right: c2.right - 16,
                bottom: ly + row_h,
            };
            fill_rc(hdc, lrc, COL_TRACK);
            border_rc(hdc, lrc, if *is_on { *col } else { COL_BORDER }, 1);
            text_rc(
                hdc,
                ctx.font_bold,
                *col,
                Rect {
                    left: lrc.left + 14,
                    top: lrc.top + 6,
                    right: lrc.right - 14,
                    bottom: lrc.top + (row_h / 2) + 2,
                },
                DT_LEFT | DT_VCENTER,
                title,
            );
            text_rc(
                hdc,
                ctx.font_small,
                COL_TEXT,
                Rect {
                    left: lrc.left + 14,
                    top: lrc.top + (row_h / 2),
                    right: lrc.right - 14,
                    bottom: lrc.bottom - 6,
                },
                DT_LEFT | DT_VCENTER,
                desc,
            );
        }

        // =====================================================================
        // 4. BOTTOM CONTROLS (`footer_top .. h`) — Profiles + Hide to System Tray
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
                "Khởi động ngầm cùng Windows: BẬT"
            } else {
                "Khởi động ngầm cùng Windows: TẮT"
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
            "Bấm dấu [X] cửa sổ sẽ tự thu gọn xuống Khay hệ thống (System Tray) để tiếp tục mở rộng RAM ngầm.",
        );
    }

    unsafe fn show_tray_context_menu(hwnd: Hwnd) {
        let menu = CreatePopupMenu();
        if menu.is_null() {
            return;
        }
        let s_open = wide_null("Mở bảng trạng thái VMem");
        let s_comb = wide_null("Gộp trang trùng lặp CoW ngay (0% gián đoạn)");
        let s_exit = wide_null("Thoát hoàn toàn VMem");
        let _ = AppendMenuW(menu, MF_STRING, CMD_TRAY_OPEN, s_open.as_ptr());
        let _ = AppendMenuW(menu, MF_STRING, CMD_TRAY_COMBINE_NOW, s_comb.as_ptr());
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
                    (*mmi).pt_min_track_size = Point { x: 820, y: 610 };
                }
                0
            }
            WM_CLOSE => {
                // Hide cleanly to System Tray so VMem keeps expanding system RAM silently!
                let _ = ShowWindow(hwnd, SW_HIDE);
                trim_own_process_working_set();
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
                        CMD_TRAY_COMBINE_NOW => {
                            ctx.kernel_ctl.refresh(true);
                            ctx.heartbeat(false, true);
                            let _ = InvalidateRect(hwnd, null(), 0);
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
                        // Run initial zero-interruption Ring-0 CoW page combining + gentle cold-page feeder
                        ctx.kernel_ctl.refresh(true);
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

        let kernel_ctl = KernelTierController::new();
        let zram_service_running = query_zram_service_running();
        let reclaimer = SmartMemoryReclaimer::new(&cfg);
        let governor = MemoryGovernor::new(cfg);

        unsafe {
            let h_inst = GetModuleHandleW(null());
            let cls_name = wide_null("VMemRing0TrayDaemonClass");
            let win_title = wide_null("VMem — Mở rộng RAM Toàn Hệ thống (System Tray Service)");
            let icon = LoadIconW(null_mut(), IDI_SHIELD);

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
            let win_w = 880.min((work.right - work.left - 40).max(820));
            let win_h = 635u32;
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
                return Err("CreateWindowExW failed for VMem Tray Service".to_string());
            }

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
                zram_service_running,
                autostart: is_autostart_enabled(),
                ram_history_pct: VecDeque::with_capacity(HISTORY_SECONDS),
                os_total_bytes: 0,
                os_avail_bytes: 0,
                os_used_bytes: 0,
                os_load_pct: 0,
                os_commit_total_bytes: 0,
                os_commit_used_bytes: 0,
                ssd_safe: true,
                hits: Vec::with_capacity(16),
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

            // Always register in Windows System Tray!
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
                SetTimer(hwnd, TIMER_AUTO_BOOT_ID, 700, null_mut());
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

/// Launches `VMem` System RAM Expansion & System-Tray Service.
pub fn run_native_gui(
    _logical_gib: usize,
    _hot_mib: usize,
    smoke_close_ms: Option<u32>,
) -> Result<(), String> {
    run_control_center(None, None, false, smoke_close_ms)
}

/// Launches `VMem` System RAM Expansion & System-Tray Service (`start_background = true` hides straight to System Tray).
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
