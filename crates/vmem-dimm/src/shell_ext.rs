// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! `VMem Shell Integration` — Native Windows Explorer Context Menu (WinRAR / 7-Zip style).
//!
//! Zero Admin, Zero DLL injection into `explorer.exe`, Zero external crates:
//! - Registers a cascading `VMem Turbo` right-click submenu under `HKCU\Software\Classes` for
//!   Files (`*`), Folders (`Directory`), and Folder Backgrounds (`Directory\Background`).
//! - Reads Windows Explorer's native `Ctrl+C` / `Ctrl+X` clipboard (`CF_HDROP` + `Preferred DropEffect`)
//!   directly so users copy/cut normally in Windows Explorer and right-click -> `VMem Turbo` -> `Dán Siêu Tốc`.
//! - Renders a lightweight, zero-console dark-mode Win32 progress & confirmation popup (WinRAR/TeraCopy style)
//!   and notifies Windows Explorer immediately via `SHChangeNotify(SHCNE_UPDATEDIR)`.

use std::path::{Path, PathBuf};

/// Summary of the current Explorer shell integration status.
#[derive(Debug, Clone, Default)]
pub struct ExplorerIntegrationStatus {
    pub menu_installed: bool,
    pub win11_classic_menu: bool,
    pub shell_exe_path: String,
}

#[cfg(windows)]
mod win_shell {
    use super::*;
    use crate::turbo_fs::{
        smart_wof_compress, turbo_copy, turbo_delete, turbo_move, turbo_pack_vpk, turbo_unpack_vpk,
        validate_safe_delete_target, CopyMode, FsOpReport, FsProgress, WofAlgo,
    };

    use core::ffi::c_void;
    use core::mem::{size_of, zeroed};
    use core::ptr::{null, null_mut};
    use std::sync::atomic::Ordering;
    use std::sync::{Arc, Mutex};
    use std::thread;
    use std::time::Instant;

    type Hkey = *mut c_void;
    type Hwnd = *mut c_void;
    type Hdc = *mut c_void;
    type HgdiObj = *mut c_void;
    type Hinstance = *mut c_void;

    const HKEY_CURRENT_USER: Hkey = 0x8000_0001usize as Hkey;
    const KEY_READ: u32 = 0x0002_0019;
    const KEY_WRITE: u32 = 0x0002_0006;
    const REG_SZ: u32 = 1;
    const ERROR_SUCCESS: i32 = 0;

    const CF_HDROP: u32 = 15;
    const DROPEFFECT_MOVE: u32 = 2;

    const SHCNE_UPDATEDIR: i32 = 0x0000_1000;
    const SHCNE_ASSOCCHANGED: i32 = 0x0800_0000;
    const SHCNF_IDLIST: u32 = 0x0000;
    const SHCNF_PATHW: u32 = 0x0005;

    const WS_OVERLAPPED: u32 = 0x0000_0000;
    const WS_CAPTION: u32 = 0x00C0_0000;
    const WS_SYSMENU: u32 = 0x0008_0000;
    const WS_MINIMIZEBOX: u32 = 0x0002_0000;
    const WS_POPUP_DIALOG: u32 = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;

    const CS_HREDRAW: u32 = 0x0002;
    const CS_VREDRAW: u32 = 0x0001;
    const IDC_ARROW: *const u16 = 32512usize as *const u16;
    const IDI_APPLICATION: *const u16 = 32512usize as *const u16;
    const GWLP_USERDATA: i32 = -21;
    const SW_SHOW: i32 = 5;

    const WM_DESTROY: u32 = 0x0002;
    const WM_CLOSE: u32 = 0x0010;
    const WM_PAINT: u32 = 0x000F;
    const WM_ERASEBKGND: u32 = 0x0014;
    const WM_TIMER: u32 = 0x0113;
    const WM_MOUSEMOVE: u32 = 0x0200;
    const WM_LBUTTONDOWN: u32 = 0x0201;
    const WM_KEYDOWN: u32 = 0x0100;
    const WM_APP_DONE: u32 = 0x8000 + 91;

    const VK_RETURN: usize = 0x0D;
    const VK_ESCAPE: usize = 0x1B;

    const TRANSPARENT: i32 = 1;
    const PS_SOLID: i32 = 0;
    const DT_LEFT: u32 = 0x0000;
    const DT_CENTER: u32 = 0x0001;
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

    const fn rgb(r: u32, g: u32, b: u32) -> u32 {
        (b << 16) | (g << 8) | r
    }
    const COL_BG: u32 = rgb(16, 18, 22);
    const COL_CARD: u32 = rgb(25, 28, 35);
    const COL_HOVER: u32 = rgb(40, 45, 56);
    const COL_BORDER: u32 = rgb(50, 56, 68);
    const COL_TEXT: u32 = rgb(245, 247, 250);
    const COL_SUBTEXT: u32 = rgb(156, 165, 182);
    const COL_CYAN: u32 = rgb(52, 224, 246);
    const COL_GREEN: u32 = rgb(72, 218, 134);
    const COL_GREEN_BG: u32 = rgb(20, 62, 42);
    const COL_AMBER: u32 = rgb(246, 188, 68);
    const COL_RED: u32 = rgb(246, 92, 102);
    const COL_RED_BG: u32 = rgb(72, 22, 28);
    const COL_TRACK: u32 = rgb(12, 14, 18);

    const WIN11_CLASSIC_CLSID: &str =
        r"Software\Classes\CLSID\{86ca1aa0-34aa-4e8b-a509-50c905bae2a2}\InprocServer32";
    const WIN11_CLASSIC_CLSID_ROOT: &str =
        r"Software\Classes\CLSID\{86ca1aa0-34aa-4e8b-a509-50c905bae2a2}";

    const MENU_ROOTS: [&str; 3] = [
        r"Software\Classes\*\shell\VMemTurbo",
        r"Software\Classes\Directory\shell\VMemTurbo",
        r"Software\Classes\Directory\Background\shell\VMemTurbo",
    ];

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
    struct Msg {
        hwnd: Hwnd,
        message: u32,
        w_param: usize,
        l_param: isize,
        time: u32,
        pt: Point,
        l_private: u32,
    }

    #[link(name = "advapi32")]
    extern "system" {
        fn RegCreateKeyExW(
            h_key: Hkey,
            lp_sub_key: *const u16,
            reserved: u32,
            lp_class: *mut u16,
            dw_options: u32,
            sam_desired: u32,
            lp_security_attributes: *const c_void,
            phk_result: *mut Hkey,
            lpdw_disposition: *mut u32,
        ) -> i32;
        fn RegOpenKeyExW(
            h_key: Hkey,
            lp_sub_key: *const u16,
            ul_options: u32,
            sam_desired: u32,
            phk_result: *mut Hkey,
        ) -> i32;
        fn RegSetValueExW(
            h_key: Hkey,
            lp_value_name: *const u16,
            reserved: u32,
            dw_type: u32,
            lp_data: *const u8,
            cb_data: u32,
        ) -> i32;
        fn RegDeleteTreeW(h_key: Hkey, lp_sub_key: *const u16) -> i32;
        fn RegCloseKey(h_key: Hkey) -> i32;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleW(lp_module_name: *const u16) -> Hinstance;
        fn GlobalLock(h_mem: *mut c_void) -> *const c_void;
        fn GlobalUnlock(h_mem: *mut c_void) -> i32;
    }

    #[link(name = "shell32")]
    extern "system" {
        fn SHChangeNotify(
            w_event_id: i32,
            u_flags: u32,
            dw_item1: *const c_void,
            dw_item2: *const c_void,
        );
        fn DragQueryFileW(h_drop: *mut c_void, i_file: u32, lpsz_file: *mut u16, cch: u32) -> u32;
    }

    #[allow(clashing_extern_declarations)]
    #[link(name = "user32")]
    extern "system" {
        fn OpenClipboard(h_wnd_new_owner: Hwnd) -> i32;
        fn CloseClipboard() -> i32;
        fn IsClipboardFormatAvailable(format: u32) -> i32;
        fn GetClipboardData(u_format: u32) -> *mut c_void;
        fn RegisterClipboardFormatW(lpsz_format: *const u16) -> u32;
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
    }

    #[allow(clashing_extern_declarations)]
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

    fn wide_null(s: &str) -> Vec<u16> {
        let mut v: Vec<u16> = s.encode_utf16().collect();
        v.push(0);
        v
    }

    fn reg_key_exists(subkey: &str) -> bool {
        let w = wide_null(subkey);
        let mut hk: Hkey = null_mut();
        unsafe {
            if RegOpenKeyExW(HKEY_CURRENT_USER, w.as_ptr(), 0, KEY_READ, &mut hk) == ERROR_SUCCESS {
                RegCloseKey(hk);
                true
            } else {
                false
            }
        }
    }

    fn reg_set_sz(subkey: &str, name: Option<&str>, value: &str) -> Result<(), String> {
        let wsub = wide_null(subkey);
        let mut hk: Hkey = null_mut();
        let mut disp = 0u32;
        unsafe {
            let st = RegCreateKeyExW(
                HKEY_CURRENT_USER,
                wsub.as_ptr(),
                0,
                null_mut(),
                0,
                KEY_WRITE,
                null(),
                &mut hk,
                &mut disp,
            );
            if st != ERROR_SUCCESS {
                return Err(format!("RegCreateKeyExW({subkey}) error {st}"));
            }
            let wname = name.map(wide_null);
            let wval = wide_null(value);
            let st2 = RegSetValueExW(
                hk,
                wname.as_ref().map(|v| v.as_ptr()).unwrap_or(null()),
                0,
                REG_SZ,
                wval.as_ptr() as *const u8,
                (wval.len() * 2) as u32,
            );
            RegCloseKey(hk);
            if st2 != ERROR_SUCCESS {
                return Err(format!("RegSetValueExW({subkey}) error {st2}"));
            }
        }
        Ok(())
    }

    fn reg_delete_tree(subkey: &str) {
        let w = wide_null(subkey);
        unsafe {
            let _ = RegDeleteTreeW(HKEY_CURRENT_USER, w.as_ptr());
        }
    }

    /// Resolves `vmem-shell.exe` beside `current_exe()`, falling back to `current_exe()`.
    pub fn resolve_shell_binaries() -> (PathBuf, PathBuf) {
        let cur = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("vmem-dimm.exe"));
        let dir = cur.parent().unwrap_or_else(|| Path::new("."));
        let shell_candidate = dir.join("vmem-shell.exe");
        let gui_candidate = dir.join("vmem-dimm.exe");
        let shell_exe = if shell_candidate.exists() {
            shell_candidate
        } else {
            cur.clone()
        };
        let gui_exe = if gui_candidate.exists() {
            gui_candidate
        } else {
            cur
        };
        (shell_exe, gui_exe)
    }

    pub fn notify_explorer_dir(path: &Path) {
        let dir = if path.is_dir() {
            path
        } else {
            path.parent().unwrap_or(path)
        };
        let w = wide_null(&dir.to_string_lossy());
        unsafe {
            SHChangeNotify(SHCNE_UPDATEDIR, SHCNF_PATHW, w.as_ptr() as *const c_void, null());
        }
    }

    fn write_cascade_verb(
        root_key: &str,
        icon: &str,
        items: &[(&str, &str, String)],
    ) -> Result<(), String> {
        reg_delete_tree(root_key);
        reg_set_sz(root_key, Some("MUIVerb"), "VMem Turbo")?;
        reg_set_sz(root_key, Some("SubCommands"), "")?;
        reg_set_sz(root_key, Some("Icon"), icon)?;
        for (id, label, cmd) in items {
            let item_key = format!(r"{root_key}\shell\{id}");
            let cmd_key = format!(r"{item_key}\command");
            reg_set_sz(&item_key, Some("MUIVerb"), label)?;
            reg_set_sz(&item_key, Some("Icon"), icon)?;
            reg_set_sz(&cmd_key, None, cmd)?;
        }
        Ok(())
    }

    pub fn query_status() -> ExplorerIntegrationStatus {
        let (shell_exe, _) = resolve_shell_binaries();
        ExplorerIntegrationStatus {
            menu_installed: reg_key_exists(MENU_ROOTS[2]),
            win11_classic_menu: reg_key_exists(WIN11_CLASSIC_CLSID),
            shell_exe_path: shell_exe.to_string_lossy().to_string(),
        }
    }

    /// Installs the cascading `VMem Turbo` context menu into `HKCU\Software\Classes` (0 Admin, instant!).
    pub fn install_menu() -> Result<ExplorerIntegrationStatus, String> {
        let (shell_exe, gui_exe) = resolve_shell_binaries();
        let sh = shell_exe.to_string_lossy().to_string();
        let gu = gui_exe.to_string_lossy().to_string();
        let icon = format!("{sh},0");
        let shell_cmd = |op: &str, arg: &str| {
            if shell_exe
                .file_name()
                .map(|n| n.to_string_lossy().eq_ignore_ascii_case("vmem-shell.exe"))
                .unwrap_or(false)
            {
                format!("\"{sh}\" {op} \"{arg}\"")
            } else {
                format!("\"{sh}\" shell-op {op} \"{arg}\"")
            }
        };

        // 1. Right-click any FILE (*)
        write_cascade_verb(
            MENU_ROOTS[0],
            &icon,
            &[
                ("01_clone", "⚡ Nhân bản O(1) tại đây (0B SSD)", shell_cmd("clone", "%1")),
                ("02_vpk", "📦 Đóng gói / Giải nén .vpk siêu tốc", shell_cmd("vpk", "%1")),
                ("03_wof", "🗜 Nén đĩa Smart WOF (0% phình khi mở)", shell_cmd("wof", "%1")),
                ("04_unwof", "🗜 Giải nén đĩa WOF về gốc", shell_cmd("unwof", "%1")),
                ("05_delete", "🗑 Xóa Siêu Tốc (NT POSIX)", shell_cmd("delete", "%1")),
            ],
        )?;

        // 2. Right-click any FOLDER (Directory)
        write_cascade_verb(
            MENU_ROOTS[1],
            &icon,
            &[
                ("01_paste", "⚡ Dán Siêu Tốc vào thư mục này (từ Ctrl+C/X)", shell_cmd("paste", "%1")),
                ("02_clone", "⚡ Nhân bản O(1) thư mục tại đây", shell_cmd("clone", "%1")),
                ("03_vpk", "📦 Đóng gói thư mục thành .vpk (WAF 1.0)", shell_cmd("vpk", "%1")),
                ("04_wof", "🗜 Nén cả thư mục Smart WOF (0% phình)", shell_cmd("wof", "%1")),
                ("05_unwof", "🗜 Giải nén WOF cả thư mục", shell_cmd("unwof", "%1")),
                ("06_delete", "🗑 Xóa Siêu Tốc cả thư mục (NT POSIX)", shell_cmd("delete", "%1")),
            ],
        )?;

        // 3. Right-click EMPTY BACKGROUND inside any Explorer folder (Directory\Background)
        write_cascade_verb(
            MENU_ROOTS[2],
            &icon,
            &[
                ("01_paste", "⚡ Dán Siêu Tốc tại đây (từ Ctrl+C/X)", shell_cmd("paste", "%V")),
                ("02_clone_clip", "⚡ Nhân bản O(1) từ Clipboard tại đây", shell_cmd("paste-clone", "%V")),
                ("03_wof_dir", "🗜 Nén thư mục này bằng Smart WOF", shell_cmd("wof", "%V")),
                ("04_open_vmem", "🚀 Mở VMem ZRAM Control Center", format!("\"{gu}\" gui")),
            ],
        )?;

        unsafe {
            SHChangeNotify(SHCNE_ASSOCCHANGED, SHCNF_IDLIST, null(), null());
        }
        Ok(query_status())
    }

    pub fn uninstall_menu() -> Result<ExplorerIntegrationStatus, String> {
        for root in MENU_ROOTS {
            reg_delete_tree(root);
        }
        unsafe {
            SHChangeNotify(SHCNE_ASSOCCHANGED, SHCNF_IDLIST, null(), null());
        }
        Ok(query_status())
    }

    /// Toggles Windows 11 full top-level context menu (so `VMem Turbo` appears directly on right-click
    /// without clicking "Show more options", pure `HKCU`, reversible in 1 click).
    pub fn set_win11_classic_menu(enable: bool, restart_explorer: bool) -> Result<ExplorerIntegrationStatus, String> {
        if enable {
            reg_set_sz(WIN11_CLASSIC_CLSID, None, "")?;
        } else {
            reg_delete_tree(WIN11_CLASSIC_CLSID_ROOT);
        }
        if restart_explorer {
            let _ = std::process::Command::new("taskkill")
                .args(["/F", "/IM", "explorer.exe"])
                .status();
            let _ = std::process::Command::new("explorer.exe").spawn();
        }
        Ok(query_status())
    }

    /// Reads native Windows Explorer `Ctrl+C` / `Ctrl+X` file list (`CF_HDROP`) + `Preferred DropEffect`.
    /// Returns `(paths, is_cut_move)`.
    pub fn read_explorer_clipboard() -> Result<(Vec<PathBuf>, bool), String> {
        unsafe {
            if IsClipboardFormatAvailable(CF_HDROP) == 0 {
                return Err(
                    "Clipboard Windows đang trống! Hãy nhấn Ctrl+C hoặc Ctrl+X trên tệp/thư mục trong Explorer rồi bấm Dán Siêu Tốc."
                        .to_string(),
                );
            }
            if OpenClipboard(null_mut()) == 0 {
                return Err("Không thể mở Clipboard Windows (đang bị ứng dụng khác khóa).".to_string());
            }

            let mut paths = Vec::new();
            let h_drop = GetClipboardData(CF_HDROP);
            if !h_drop.is_null() {
                let count = DragQueryFileW(h_drop, 0xFFFF_FFFF, null_mut(), 0);
                for i in 0..count {
                    let needed = DragQueryFileW(h_drop, i, null_mut(), 0) as usize;
                    if needed > 0 {
                        let mut buf = vec![0u16; needed + 1];
                        let copied = DragQueryFileW(h_drop, i, buf.as_mut_ptr(), buf.len() as u32) as usize;
                        if copied > 0 {
                            paths.push(PathBuf::from(String::from_utf16_lossy(&buf[..copied])));
                        }
                    }
                }
            }

            let mut is_cut = false;
            let fmt_name = wide_null("Preferred DropEffect");
            let fmt_id = RegisterClipboardFormatW(fmt_name.as_ptr());
            if fmt_id != 0 && IsClipboardFormatAvailable(fmt_id) != 0 {
                let h_eff = GetClipboardData(fmt_id);
                if !h_eff.is_null() {
                    let ptr = GlobalLock(h_eff) as *const u32;
                    if !ptr.is_null() {
                        is_cut = (*ptr & DROPEFFECT_MOVE) != 0;
                        GlobalUnlock(h_eff);
                    }
                }
            }

            CloseClipboard();
            if paths.is_empty() {
                return Err("Không có tệp/thư mục nào trong Clipboard Windows.".to_string());
            }
            Ok((paths, is_cut))
        }
    }

    fn unique_dst(dst_dir: &Path, src: &Path, suffix: &str) -> PathBuf {
        let fname = src
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "item".to_string());
        let direct = dst_dir.join(&fname);
        if !direct.exists() {
            return direct;
        }
        let stem = src
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| fname.clone());
        let ext = src
            .extension()
            .map(|s| format!(".{}", s.to_string_lossy()))
            .unwrap_or_default();
        for n in 1..=999 {
            let cand = if n == 1 {
                dst_dir.join(format!("{} - {}{}", stem, suffix, ext))
            } else {
                dst_dir.join(format!("{} - {} ({}){}", stem, suffix, n, ext))
            };
            if !cand.exists() {
                return cand;
            }
        }
        dst_dir.join(format!("{}_{}{}", stem, suffix, ext))
    }

    // =========================================================================
    // Sleek WinRAR / TeraCopy-Style Dark-Mode Progress & Confirm Popup
    // =========================================================================

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum PopupPhase {
        ConfirmDelete,
        Running,
        FinishedOk,
        FinishedErr,
    }

    #[derive(Clone, Copy)]
    enum PopupBtn {
        ConfirmDelete,
        CancelOrClose,
    }

    struct PopupShared {
        phase: PopupPhase,
        headline: String,
        subline: String,
        receipt: String,
        progress: Arc<FsProgress>,
        started_at: Instant,
        finished_at: Option<Instant>,
    }

    struct PopupCtx {
        hwnd: Hwnd,
        op: String,
        target: PathBuf,
        shared: Arc<Mutex<PopupShared>>,
        hits: Vec<(Rect, PopupBtn)>,
        hover: Option<usize>,
        font_title: HgdiObj,
        font_bold: HgdiObj,
        font_body: HgdiObj,
        font_small: HgdiObj,
    }

    impl PopupCtx {
        fn start_worker(&mut self) {
            let op = self.op.clone();
            let target = self.target.clone();
            let shared = Arc::clone(&self.shared);
            let hwnd_val = self.hwnd as usize;
            let prog = Arc::new(FsProgress::default());

            if let Ok(mut st) = shared.lock() {
                st.phase = PopupPhase::Running;
                st.progress = Arc::clone(&prog);
                st.started_at = Instant::now();
                st.finished_at = None;
            }

            thread::spawn(move || {
                let outcome = execute_shell_op(&op, &target, Arc::clone(&prog));
                notify_explorer_dir(&target);
                if let Ok(mut st) = shared.lock() {
                    st.finished_at = Some(Instant::now());
                    match outcome {
                        Ok(msg) => {
                            st.phase = PopupPhase::FinishedOk;
                            st.receipt = msg;
                        }
                        Err(e) => {
                            st.phase = PopupPhase::FinishedErr;
                            st.receipt = e;
                        }
                    }
                }
                unsafe {
                    PostMessageW(hwnd_val as Hwnd, WM_APP_DONE, 0, 0);
                }
            });
        }
    }

    fn execute_shell_op(op: &str, target: &Path, prog: Arc<FsProgress>) -> Result<String, String> {
        match op {
            "paste" | "paste-clone" => {
                let (sources, is_cut) = read_explorer_clipboard()?;
                let dst_dir = if target.is_dir() {
                    target.to_path_buf()
                } else {
                    target
                        .parent()
                        .unwrap_or_else(|| Path::new("."))
                        .to_path_buf()
                };
                let t0 = Instant::now();
                let mut total_files = 0u64;
                let mut total_bytes = 0u64;
                let mut total_clones = 0u64;
                let mut total_errs = 0u64;
                let force_clone = op == "paste-clone";

                for src in &sources {
                    if prog.cancel.load(Ordering::Relaxed) {
                        break;
                    }
                    let rep: FsOpReport = if !force_clone && is_cut {
                        let dst = unique_dst(&dst_dir, src, "Moved");
                        turbo_move(src, &dst, Some(Arc::clone(&prog)))?
                    } else {
                        let mode = if force_clone {
                            CopyMode::InstantClone
                        } else {
                            CopyMode::Independent
                        };
                        let dst = unique_dst(
                            &dst_dir,
                            src,
                            if force_clone { "Clone" } else { "Copy" },
                        );
                        turbo_copy(src, &dst, mode, Some(Arc::clone(&prog)))?
                    };
                    total_files += rep.files_processed;
                    total_bytes += rep.logical_bytes;
                    total_clones += rep.instant_clones;
                    total_errs += rep.errors;
                }
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                let mib = total_bytes as f64 / 1_048_576.0;
                let speed = if ms > 0.05 { mib / (ms / 1000.0) } else { 0.0 };
                Ok(format!(
                    "✓ Hoàn tất {} mục ({} tệp • {:.1} MiB) trong {:.1} ms • {:.0} MiB/s{}{}",
                    sources.len(),
                    total_files,
                    mib,
                    ms,
                    speed,
                    if total_clones > 0 {
                        format!(" • {} nhân bản O(1)", total_clones)
                    } else {
                        String::new()
                    },
                    if total_errs > 0 {
                        format!(" ({} lỗi)", total_errs)
                    } else {
                        String::new()
                    }
                ))
            }
            "clone" => {
                let parent = target.parent().unwrap_or_else(|| Path::new("."));
                let dst = unique_dst(parent, target, "Clone");
                let r = turbo_copy(target, &dst, CopyMode::InstantClone, Some(prog))?;
                Ok(format!(
                    "✓ Nhân bản O(1) xong {} tệp ({:.1} MiB) trong {:.1} ms • {:.0} MiB/s (0B ghi SSD!)",
                    r.files_processed,
                    r.logical_bytes as f64 / 1_048_576.0,
                    r.elapsed_ms,
                    r.logical_mib_s()
                ))
            }
            "vpk" => {
                let parent = target.parent().unwrap_or_else(|| Path::new("."));
                let is_vpk = target
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.eq_ignore_ascii_case("vpk"))
                    .unwrap_or(false);
                if is_vpk {
                    let stem = target
                        .file_stem()
                        .map(|s| s.to_string_lossy().to_string())
                        .unwrap_or_else(|| "unpacked".to_string());
                    let out_dir = parent.join(format!("{}_unpacked", stem));
                    let r = turbo_unpack_vpk(target, &out_dir)?;
                    Ok(format!(
                        "✓ Giải nén .vpk xong {} tệp ({:.1} MiB) trong {:.1} ms • {:.0} MiB/s (Bit-exact)",
                        r.files_processed,
                        r.logical_bytes as f64 / 1_048_576.0,
                        r.elapsed_ms,
                        r.logical_mib_s()
                    ))
                } else {
                    let name = target
                        .file_name()
                        .map(|s| s.to_string_lossy().to_string())
                        .unwrap_or_else(|| "archive".to_string());
                    let out_vpk = parent.join(format!("{}.vpk", name));
                    let r = turbo_pack_vpk(target, &out_vpk)?;
                    Ok(format!(
                        "✓ Đóng gói .vpk xong {} tệp trong {:.1} ms • {:.0} MiB/s • {}",
                        r.files_processed, r.elapsed_ms, r.logical_mib_s(), r.detail
                    ))
                }
            }
            "wof" => {
                let r = smart_wof_compress(target, WofAlgo::Xpress8K, false, Some(prog))?;
                Ok(format!(
                    "✓ Smart WOF xong {} tệp ({:.1} ms) • {} • 0% phình khi đọc!",
                    r.files_processed, r.elapsed_ms, r.detail
                ))
            }
            "unwof" => {
                let r = smart_wof_compress(target, WofAlgo::Xpress8K, true, Some(prog))?;
                Ok(format!(
                    "✓ Đã giải nén đĩa WOF {} tệp trong {:.1} ms",
                    r.files_processed, r.elapsed_ms
                ))
            }
            "delete" => {
                let r = turbo_delete(target, Some(prog))?;
                Ok(format!(
                    "✓ TurboDelete (NT POSIX) xóa {} tệp + {} thư mục ({:.1} MiB) trong {:.1} ms ({:.0} mục/s!)",
                    r.files_processed,
                    r.dirs_processed,
                    r.logical_bytes as f64 / 1_048_576.0,
                    r.elapsed_ms,
                    r.files_per_sec()
                ))
            }
            other => Err(format!("Lệnh shell không hỗ trợ: {other}")),
        }
    }

    unsafe fn fill_rc(hdc: Hdc, rc: Rect, color: u32) {
        if rc.right <= rc.left || rc.bottom <= rc.top {
            return;
        }
        let br = CreateSolidBrush(color);
        FillRect(hdc, &rc, br);
        DeleteObject(br);
    }

    unsafe fn border_rc(hdc: Hdc, rc: Rect, color: u32) {
        let pen = CreatePen(PS_SOLID, 1, color);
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

    unsafe fn paint_popup(ctx: &mut PopupCtx, hdc: Hdc, w: i32, h: i32) {
        ctx.hits.clear();
        SetBkMode(hdc, TRANSPARENT);
        fill_rc(hdc, Rect { left: 0, top: 0, right: w, bottom: h }, COL_BG);

        let (phase, headline, subline, receipt, done_f, tot_f, bytes_l, elapsed_s) = {
            let st = ctx.shared.lock().unwrap();
            (
                st.phase,
                st.headline.clone(),
                st.subline.clone(),
                st.receipt.clone(),
                st.progress.files_done.load(Ordering::Relaxed),
                st.progress.files_total.load(Ordering::Relaxed),
                st.progress.bytes_logical.load(Ordering::Relaxed),
                st.started_at.elapsed().as_secs_f64().max(0.001),
            )
        };

        let accent = match phase {
            PopupPhase::ConfirmDelete => COL_RED,
            PopupPhase::Running => COL_CYAN,
            PopupPhase::FinishedOk => COL_GREEN,
            PopupPhase::FinishedErr => COL_RED,
        };

        let card = Rect { left: 12, top: 12, right: w - 12, bottom: h - 12 };
        fill_rc(hdc, card, COL_CARD);
        border_rc(hdc, card, accent);

        text_rc(
            hdc,
            ctx.font_title,
            accent,
            Rect { left: 26, top: 22, right: w - 26, bottom: 48 },
            DT_LEFT | DT_VCENTER,
            &headline,
        );
        text_rc(
            hdc,
            ctx.font_body,
            COL_TEXT,
            Rect { left: 26, top: 50, right: w - 26, bottom: 72 },
            DT_LEFT | DT_VCENTER,
            &subline,
        );

        match phase {
            PopupPhase::ConfirmDelete => {
                text_rc(
                    hdc,
                    ctx.font_small,
                    COL_AMBER,
                    Rect { left: 26, top: 82, right: w - 26, bottom: 104 },
                    DT_LEFT | DT_VCENTER,
                    "⚠ Xóa vĩnh viễn bằng NT Native POSIX Unlink (bỏ qua Thùng rác, không thể hoàn tác).",
                );
            }
            PopupPhase::Running => {
                let bar = Rect { left: 26, top: 86, right: w - 26, bottom: 108 };
                fill_rc(hdc, bar, COL_TRACK);
                let bw = (bar.right - bar.left - 2).max(10);
                let frac = if tot_f > 0 {
                    (done_f as f64 / tot_f as f64).clamp(0.04, 1.0)
                } else {
                    0.35
                };
                fill_rc(
                    hdc,
                    Rect {
                        left: bar.left + 1,
                        top: bar.top + 1,
                        right: bar.left + 1 + ((bw as f64 * frac) as i32),
                        bottom: bar.bottom - 1,
                    },
                    COL_CYAN,
                );
                border_rc(hdc, bar, COL_BORDER);
                let mib = bytes_l as f64 / 1_048_576.0;
                let speed = mib / elapsed_s;
                let live_txt = if tot_f > 0 {
                    format!(
                        "Đã xử lý {}/{} mục  •  {:.1} MiB  •  {:.0} MiB/s",
                        done_f, tot_f, mib, speed
                    )
                } else {
                    format!("Đang xử lý tốc độ cao... ({:.1} s)", elapsed_s)
                };
                text_rc(
                    hdc,
                    ctx.font_small,
                    COL_SUBTEXT,
                    Rect { left: 26, top: 114, right: w - 26, bottom: 134 },
                    DT_LEFT | DT_VCENTER,
                    &live_txt,
                );
            }
            PopupPhase::FinishedOk | PopupPhase::FinishedErr => {
                text_rc(
                    hdc,
                    ctx.font_bold,
                    accent,
                    Rect { left: 26, top: 84, right: w - 26, bottom: 112 },
                    DT_LEFT | DT_VCENTER,
                    &receipt,
                );
                text_rc(
                    hdc,
                    ctx.font_small,
                    COL_SUBTEXT,
                    Rect { left: 26, top: 114, right: w - 160, bottom: 136 },
                    DT_LEFT | DT_VCENTER,
                    if phase == PopupPhase::FinishedOk {
                        "Đã tự động làm mới Windows Explorer (SHChangeNotify) • Enter/Đóng để thoát."
                    } else {
                        "Bấm Đóng hoặc Esc để thoát."
                    },
                );
            }
        }

        // Bottom Buttons
        let btn_y = h - 54;
        let btn_b = h - 24;
        let mut draw_btn = |rc: Rect, lbl: &str, col: u32, fill: u32, act: PopupBtn| {
            let idx = ctx.hits.len();
            let hov = ctx.hover == Some(idx);
            fill_rc(hdc, rc, if hov { COL_HOVER } else { fill });
            border_rc(hdc, rc, col);
            text_rc(hdc, ctx.font_bold, col, rc, DT_CENTER | DT_VCENTER, lbl);
            ctx.hits.push((rc, act));
        };

        if phase == PopupPhase::ConfirmDelete {
            draw_btn(
                Rect { left: w - 278, top: btn_y, right: w - 140, bottom: btn_b },
                "🗑 Xóa Siêu Tốc",
                COL_RED,
                COL_RED_BG,
                PopupBtn::ConfirmDelete,
            );
            draw_btn(
                Rect { left: w - 130, top: btn_y, right: w - 26, bottom: btn_b },
                "Hủy (Esc)",
                COL_SUBTEXT,
                COL_BG,
                PopupBtn::CancelOrClose,
            );
        } else {
            let (lbl, col, bg) = match phase {
                PopupPhase::Running => ("Hủy", COL_AMBER, COL_BG),
                PopupPhase::FinishedOk => ("Đóng (Enter)", COL_GREEN, COL_GREEN_BG),
                _ => ("Đóng (Esc)", COL_TEXT, COL_BG),
            };
            draw_btn(
                Rect { left: w - 148, top: btn_y, right: w - 26, bottom: btn_b },
                lbl,
                col,
                bg,
                PopupBtn::CancelOrClose,
            );
        }
    }

    unsafe extern "system" fn popup_wnd_proc(
        hwnd: Hwnd,
        msg: u32,
        w_param: usize,
        l_param: isize,
    ) -> isize {
        let ptr = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *mut PopupCtx;
        match msg {
            WM_ERASEBKGND => 1,
            WM_TIMER => {
                if !ptr.is_null() {
                    if w_param == 2 {
                        let _ = DestroyWindow(hwnd);
                        return 0;
                    }
                    let _ = InvalidateRect(hwnd, null(), 0);
                }
                0
            }
            WM_APP_DONE => {
                let _ = InvalidateRect(hwnd, null(), 0);
                0
            }
            WM_MOUSEMOVE => {
                if !ptr.is_null() {
                    let ctx = &mut *ptr;
                    let mx = (l_param & 0xFFFF) as i16 as i32;
                    let my = ((l_param >> 16) & 0xFFFF) as i16 as i32;
                    let nh = ctx.hits.iter().position(|(rc, _)| rc.contains(mx, my));
                    if nh != ctx.hover {
                        ctx.hover = nh;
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
                    if let Some((_, act)) = ctx.hits.iter().find(|(rc, _)| rc.contains(mx, my)).copied() {
                        match act {
                            PopupBtn::ConfirmDelete => {
                                ctx.start_worker();
                                let _ = InvalidateRect(hwnd, null(), 0);
                            }
                            PopupBtn::CancelOrClose => {
                                if let Ok(st) = ctx.shared.lock() {
                                    st.progress.cancel.store(true, Ordering::Relaxed);
                                }
                                let _ = DestroyWindow(hwnd);
                            }
                        }
                    }
                }
                0
            }
            WM_KEYDOWN => {
                if !ptr.is_null() {
                    let ctx = &mut *ptr;
                    let phase = ctx.shared.lock().map(|s| s.phase).unwrap_or(PopupPhase::FinishedErr);
                    if w_param == VK_ESCAPE {
                        if let Ok(st) = ctx.shared.lock() {
                            st.progress.cancel.store(true, Ordering::Relaxed);
                        }
                        let _ = DestroyWindow(hwnd);
                    } else if w_param == VK_RETURN {
                        match phase {
                            PopupPhase::ConfirmDelete => {
                                ctx.start_worker();
                                let _ = InvalidateRect(hwnd, null(), 0);
                            }
                            PopupPhase::FinishedOk | PopupPhase::FinishedErr => {
                                let _ = DestroyWindow(hwnd);
                            }
                            PopupPhase::Running => {}
                        }
                    }
                }
                0
            }
            WM_CLOSE => {
                if !ptr.is_null() {
                    let ctx = &mut *ptr;
                    if let Ok(st) = ctx.shared.lock() {
                        st.progress.cancel.store(true, Ordering::Relaxed);
                    }
                }
                let _ = DestroyWindow(hwnd);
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
                    paint_popup(&mut *ptr, mem_dc, cw, ch);
                }
                BitBlt(hdc, 0, 0, cw, ch, mem_dc, 0, 0, 0x00CC_0020);
                SelectObject(mem_dc, old_bmp);
                DeleteObject(bmp);
                DeleteDC(mem_dc);
                EndPaint(hwnd, &ps);
                0
            }
            WM_DESTROY => {
                let _ = KillTimer(hwnd, 1);
                let _ = KillTimer(hwnd, 2);
                PostQuitMessage(0);
                0
            }
            _ => DefWindowProcW(hwnd, msg, w_param, l_param),
        }
    }

    pub fn run_shell_popup(op: &str, target: &Path, smoke_close_ms: Option<u32>) -> Result<(), String> {
        let is_delete = op == "delete";
        if is_delete {
            validate_safe_delete_target(target)?;
        }
        let headline = match op {
            "paste" => "⚡ VMem Turbo — Dán Siêu Tốc vào Windows Explorer",
            "paste-clone" => "⚡ VMem Turbo — Nhân Bản O(1) từ Clipboard",
            "clone" => "⚡ VMem Turbo — Nhân Bản Tức Thì O(1) (0B SSD)",
            "vpk" => "📦 VMem TurboPack — Đóng / Giải Nén Tuần Tự .vpk",
            "wof" => "🗜 VMem Smart WOF — Nén Đĩa 0% Phình (wof.sys)",
            "unwof" => "🗜 VMem Smart WOF — Giải Nén Đĩa Về Gốc",
            "delete" => "🗑 VMem TurboDelete — Xóa Siêu Tốc (NT POSIX)",
            _ => "⚡ VMem Turbo",
        }
        .to_string();
        let subline = format!("Đích: {}", target.display());

        let shared = Arc::new(Mutex::new(PopupShared {
            phase: if is_delete {
                PopupPhase::ConfirmDelete
            } else {
                PopupPhase::Running
            },
            headline,
            subline,
            receipt: String::new(),
            progress: Arc::new(FsProgress::default()),
            started_at: Instant::now(),
            finished_at: None,
        }));

        unsafe {
            let h_inst = GetModuleHandleW(null());
            let cls = wide_null("VMemShellPopupClass");
            let title = wide_null("VMem Turbo — Explorer Action");
            let icon = LoadIconW(null_mut(), IDI_APPLICATION);
            let wc = WndClassExW {
                cb_size: size_of::<WndClassExW>() as u32,
                style: CS_HREDRAW | CS_VREDRAW,
                lpfn_wnd_proc: popup_wnd_proc,
                cb_cls_extra: 0,
                cb_wnd_extra: 0,
                h_instance: h_inst,
                h_icon: icon,
                h_cursor: LoadCursorW(null_mut(), IDC_ARROW),
                hbr_background: null_mut(),
                lpsz_menu_name: null(),
                lpsz_class_name: cls.as_ptr(),
                h_icon_sm: icon,
            };
            let _ = RegisterClassExW(&wc);

            let mut work = Rect { left: 0, top: 0, right: 1920, bottom: 1040 };
            let _ = SystemParametersInfoW(
                SPI_GETWORKAREA,
                0,
                (&mut work as *mut Rect) as *mut c_void,
                0,
            );
            let win_w = 640;
            let win_h = 232;
            let wx = work.left + ((work.right - work.left) - win_w) / 2;
            let wy = work.top + ((work.bottom - work.top) - win_h) / 2;

            let hwnd = CreateWindowExW(
                0,
                cls.as_ptr(),
                title.as_ptr(),
                WS_POPUP_DIALOG,
                wx,
                wy,
                win_w,
                win_h as u32,
                null_mut(),
                null_mut(),
                h_inst,
                null_mut(),
            );
            if hwnd.is_null() {
                return Err("CreateWindowExW failed for VMem Shell Popup".to_string());
            }

            let dark_val = 1i32;
            let round = 2i32;
            let _ = DwmSetWindowAttribute(
                hwnd,
                DWMWA_USE_IMMERSIVE_DARK_MODE,
                (&dark_val as *const i32) as *const c_void,
                4,
            );
            let _ = DwmSetWindowAttribute(
                hwnd,
                DWMWA_WINDOW_CORNER_PREFERENCE,
                (&round as *const i32) as *const c_void,
                4,
            );

            let segoe = wide_null("Segoe UI");
            let mk_font = |fh: i32, fw: i32| {
                CreateFontW(
                    fh, 0, 0, 0, fw, 0, 0, 0, DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, segoe.as_ptr(),
                )
            };

            let mut ctx = Box::new(PopupCtx {
                hwnd,
                op: op.to_string(),
                target: target.to_path_buf(),
                shared,
                hits: Vec::with_capacity(4),
                hover: None,
                font_title: mk_font(-16, FW_BOLD),
                font_bold: mk_font(-13, FW_SEMIBOLD),
                font_body: mk_font(-13, FW_NORMAL),
                font_small: mk_font(-11, FW_NORMAL),
            });

            SetWindowLongPtrW(hwnd, GWLP_USERDATA, (&mut *ctx as *mut PopupCtx) as isize);
            let _ = ShowWindow(hwnd, SW_SHOW);
            let _ = SetForegroundWindow(hwnd);
            SetTimer(hwnd, 1, 100, null_mut());
            if let Some(ms) = smoke_close_ms {
                SetTimer(hwnd, 2, ms.max(100), null_mut());
            }
            if !is_delete {
                ctx.start_worker();
            }

            let mut msg: Msg = zeroed();
            while GetMessageW(&mut msg, null_mut(), 0, 0) > 0 {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }

            DeleteObject(ctx.font_title);
            DeleteObject(ctx.font_bold);
            DeleteObject(ctx.font_body);
            DeleteObject(ctx.font_small);
        }
        Ok(())
    }
}

#[cfg(not(windows))]
mod win_shell {
    use super::*;
    pub fn query_status() -> ExplorerIntegrationStatus {
        ExplorerIntegrationStatus::default()
    }
    pub fn install_menu() -> Result<ExplorerIntegrationStatus, String> {
        Err("Windows Explorer context menu integration is Windows-only.".to_string())
    }
    pub fn uninstall_menu() -> Result<ExplorerIntegrationStatus, String> {
        Ok(ExplorerIntegrationStatus::default())
    }
    pub fn set_win11_classic_menu(_enable: bool, _restart: bool) -> Result<ExplorerIntegrationStatus, String> {
        Err("Windows 11 context menu toggle is Windows-only.".to_string())
    }
    pub fn read_explorer_clipboard() -> Result<(Vec<PathBuf>, bool), String> {
        Err("CF_HDROP clipboard is Windows-only.".to_string())
    }
    pub fn run_shell_popup(_op: &str, _target: &Path, _smoke_close_ms: Option<u32>) -> Result<(), String> {
        Err("Win32 shell popup is Windows-only.".to_string())
    }
}

/// Queries whether the `VMem Turbo` Windows Explorer right-click menu is currently installed.
pub fn query_explorer_integration_status() -> ExplorerIntegrationStatus {
    win_shell::query_status()
}

/// Installs the cascading `VMem Turbo` submenu into native Windows Explorer (`HKCU`, 0 Admin, instant).
pub fn install_explorer_context_menu() -> Result<ExplorerIntegrationStatus, String> {
    win_shell::install_menu()
}

/// Cleanly removes all `VMem Turbo` entries from Windows Explorer (`HKCU`, leaves zero residue).
pub fn uninstall_explorer_context_menu() -> Result<ExplorerIntegrationStatus, String> {
    win_shell::uninstall_menu()
}

/// Optionally enables/disables Windows 11 full top-level context menu (so `VMem Turbo` shows directly on first right-click).
pub fn set_win11_classic_context_menu(
    enable: bool,
    restart_explorer: bool,
) -> Result<ExplorerIntegrationStatus, String> {
    win_shell::set_win11_classic_menu(enable, restart_explorer)
}

/// Reads native Windows Explorer `Ctrl+C` / `Ctrl+X` clipboard paths (`CF_HDROP`).
pub fn read_explorer_clipboard() -> Result<(Vec<PathBuf>, bool), String> {
    win_shell::read_explorer_clipboard()
}

/// Executes a Windows Explorer right-click action inside a sleek WinRAR/TeraCopy-style dark progress popup.
pub fn run_explorer_shell_popup(
    op: &str,
    target: &Path,
    smoke_close_ms: Option<u32>,
) -> Result<(), String> {
    win_shell::run_shell_popup(op, target, smoke_close_ms)
}
