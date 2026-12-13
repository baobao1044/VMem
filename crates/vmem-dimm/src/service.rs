// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! User-Level Background Lifecycle & Windows Startup Registration (`HKCU\...\Run` via `advapi32.dll`).
//!
//! Zero Admin / UAC elevation required; cleanly removable in one click (`set_autostart_enabled(false)`).

#[cfg(windows)]
use std::env;

#[cfg(windows)]
mod win_autostart {
    use core::ffi::c_void;
    use core::ptr::{null, null_mut};

    type Hkey = *mut c_void;

    const HKEY_CURRENT_USER: Hkey = 0x8000_0001usize as Hkey;
    const KEY_QUERY_VALUE: u32 = 0x0001;
    const KEY_SET_VALUE: u32 = 0x0002;
    const REG_SZ: u32 = 1;
    const ERROR_SUCCESS: i32 = 0;

    const RUN_SUBKEY: &str = "Software\\Microsoft\\Windows\\CurrentVersion\\Run";
    const RUN_VALUE_NAME: &str = "VMemHyperDIMM";

    #[link(name = "advapi32")]
    extern "system" {
        fn RegOpenKeyExW(
            h_key: Hkey,
            lp_sub_key: *const u16,
            ul_options: u32,
            sam_desired: u32,
            phk_result: *mut Hkey,
        ) -> i32;
        fn RegQueryValueExW(
            h_key: Hkey,
            lp_value_name: *const u16,
            lp_reserved: *const u32,
            lp_type: *mut u32,
            lp_data: *mut u8,
            lpcb_data: *mut u32,
        ) -> i32;
        fn RegSetValueExW(
            h_key: Hkey,
            lp_value_name: *const u16,
            reserved: u32,
            dw_type: u32,
            lp_data: *const u8,
            cb_data: u32,
        ) -> i32;
        fn RegDeleteValueW(h_key: Hkey, lp_value_name: *const u16) -> i32;
        fn RegCloseKey(h_key: Hkey) -> i32;
    }

    fn wide_null(s: &str) -> Vec<u16> {
        let mut v: Vec<u16> = s.encode_utf16().collect();
        v.push(0);
        v
    }

    pub fn is_enabled() -> bool {
        let sub = wide_null(RUN_SUBKEY);
        let val = wide_null(RUN_VALUE_NAME);
        unsafe {
            let mut hk: Hkey = null_mut();
            if RegOpenKeyExW(HKEY_CURRENT_USER, sub.as_ptr(), 0, KEY_QUERY_VALUE, &mut hk)
                != ERROR_SUCCESS
            {
                return false;
            }
            let mut data_len: u32 = 0;
            let rc = RegQueryValueExW(
                hk,
                val.as_ptr(),
                null(),
                null_mut(),
                null_mut(),
                &mut data_len,
            );
            let _ = RegCloseKey(hk);
            rc == ERROR_SUCCESS && data_len > 2
        }
    }

    pub fn set_enabled(enable: bool, launch_cmd: &str) -> Result<(), String> {
        let sub = wide_null(RUN_SUBKEY);
        let val = wide_null(RUN_VALUE_NAME);
        unsafe {
            let mut hk: Hkey = null_mut();
            let rc = RegOpenKeyExW(
                HKEY_CURRENT_USER,
                sub.as_ptr(),
                0,
                KEY_SET_VALUE | KEY_QUERY_VALUE,
                &mut hk,
            );
            if rc != ERROR_SUCCESS {
                return Err(format!("RegOpenKeyExW(HKCU\\...\\Run) failed (code {rc})"));
            }
            let res = if enable {
                let wcmd = wide_null(launch_cmd);
                let byte_len = (wcmd.len() * 2) as u32;
                let set_rc = RegSetValueExW(
                    hk,
                    val.as_ptr(),
                    0,
                    REG_SZ,
                    wcmd.as_ptr() as *const u8,
                    byte_len,
                );
                if set_rc == ERROR_SUCCESS {
                    Ok(())
                } else {
                    Err(format!("RegSetValueExW failed (code {set_rc})"))
                }
            } else {
                let _ = RegDeleteValueW(hk, val.as_ptr());
                Ok(())
            };
            let _ = RegCloseKey(hk);
            res
        }
    }
}

/// Checks whether `VMem HyperDIMM` is currently registered to start automatically at user login.
pub fn is_autostart_enabled() -> bool {
    #[cfg(windows)]
    {
        win_autostart::is_enabled()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Enables or cleanly removes user-session login startup (`--tray` silent background watch mode).
pub fn set_autostart_enabled(enable: bool) -> Result<bool, String> {
    #[cfg(windows)]
    {
        let exe = env::current_exe().map_err(|e| format!("current_exe failed: {e}"))?;
        let cmd = format!("\"{}\" gui --background", exe.display());
        win_autostart::set_enabled(enable, &cmd)?;
        Ok(win_autostart::is_enabled())
    }
    #[cfg(not(windows))]
    {
        let _ = enable;
        Ok(false)
    }
}
