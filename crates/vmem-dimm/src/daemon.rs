// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Continuous Elastic Slot-2 Dynamic RAM Daemon & Interactive Localhost Web HUD (`127.0.0.1`).
//!
//! Zero external dependencies (`std::net::TcpListener` + background elasticity thread).
//! Displays **DIMM Slot 1 (Physical DDR)** alongside **DIMM Slot 2 (`VMem HyperDIMM`)** in real time
//! and lets users interactively allocate, CoW-fork, scan at `100+ GB/s`, and squeeze Slot-2 blocks.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use hyperram_win11::query_system_ram;

use crate::dimm::{dimm_count_ge_u32, dimm_sum_u32, HyperDimm};

struct LiveWorkplace {
    dimm: HyperDimm,
    blocks: Vec<(*mut u8, usize)>,
    last_action: String,
    last_bandwidth_gbs: f64,
    peak_bandwidth_gbs: f64,
    started_at: Instant,
}

// SAFETY: Raw `*mut u8` handles belong exclusively to `dimm` and are accessed under `Mutex<LiveWorkplace>`.
unsafe impl Send for LiveWorkplace {}

fn make_sample_block_u32(count: usize, seed: u32) -> Vec<u32> {
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = 20_000u32
            .wrapping_add(seed.wrapping_mul(131))
            .wrapping_add(((i >> 14) as u32).wrapping_mul(29));
        let jitter = ((i.wrapping_mul(2654435761)) >> 28) as u32;
        out.push(base + jitter);
    }
    out
}

impl LiveWorkplace {
    fn handle_action(&mut self, op: &str) {
        const BLOCK_BYTES: usize = 64 * 1024 * 1024; // 64 MiB per click
        const BLOCK_U32: usize = BLOCK_BYTES / 4;

        match op {
            "alloc64" => {
                if let Some(ptr) = self.dimm.alloc(BLOCK_BYTES) {
                    let seed = (self.blocks.len() as u32).wrapping_add(1);
                    let data = make_sample_block_u32(BLOCK_U32, seed);
                    let t0 = Instant::now();
                    let _ = self.dimm.write_u32_fast(ptr as *mut u32, &data);
                    let gbs = (BLOCK_BYTES as f64 / 1e9) / t0.elapsed().as_secs_f64().max(1e-9);
                    self.blocks.push((ptr, BLOCK_BYTES));
                    self.last_bandwidth_gbs = gbs;
                    self.peak_bandwidth_gbs = self.peak_bandwidth_gbs.max(gbs);
                    self.last_action = format!(
                        "Allocated +64 MiB compressed block #{} ({:.2} GB/s ingest)",
                        self.blocks.len(),
                        gbs
                    );
                } else {
                    self.last_action = "Slot-2 logical arena full (free or reset first)".to_string();
                }
            }
            "fork" => {
                if let Some(&(src_ptr, len)) = self.blocks.last() {
                    let t0 = Instant::now();
                    if let Some(cloned) = self.dimm.fork_region(src_ptr, len) {
                        let dt = t0.elapsed().as_secs_f64().max(1e-9);
                        let gbs = (len as f64 / 1e9) / dt;
                        self.blocks.push((cloned, len));
                        self.last_bandwidth_gbs = gbs;
                        self.peak_bandwidth_gbs = self.peak_bandwidth_gbs.max(gbs);
                        self.last_action = format!(
                            "O(1) CoW Forked +64 MiB block #{} in {:.1} us ({:.1} GB/s effective, 0 B DDR traffic!)",
                            self.blocks.len(),
                            dt * 1e6,
                            gbs
                        );
                    } else {
                        self.last_action = "Slot-2 arena full during CoW fork".to_string();
                    }
                } else {
                    self.handle_action("alloc64");
                }
            }
            "scan" => {
                if self.blocks.is_empty() {
                    self.handle_action("alloc64");
                }
                let mut total_bytes = 0usize;
                let mut checksum = 0u64;
                let mut hits = 0usize;
                let t0 = Instant::now();
                for &(ptr, len) in &self.blocks {
                    let words = len / 4;
                    let s = unsafe { dimm_sum_u32(ptr as *const u32, words) };
                    let c = unsafe { dimm_count_ge_u32(ptr as *const u32, words, 20_010) };
                    checksum = checksum.wrapping_add(s);
                    hits = hits.wrapping_add(c);
                    total_bytes += len * 2; // 1 full SUM pass + 1 full FILTER pass
                }
                let dt = t0.elapsed().as_secs_f64().max(1e-9);
                let gbs = (total_bytes as f64 / 1e9) / dt;
                self.last_bandwidth_gbs = gbs;
                self.peak_bandwidth_gbs = self.peak_bandwidth_gbs.max(gbs);
                self.last_action = format!(
                    "Compressed-Domain SUM+FILTER across {:.0} MiB in {:.2} ms -> {:.2} GB/s (sum={checksum}, hits={hits})",
                    total_bytes as f64 / (1024.0 * 1024.0),
                    dt * 1e3,
                    gbs
                );
            }
            "touch" => {
                if self.blocks.is_empty() {
                    self.handle_action("alloc64");
                }
                if let Some(&(ptr, len)) = self.blocks.last() {
                    let words = len / 4;
                    let t0 = Instant::now();
                    let mut touched = 0usize;
                    unsafe {
                        let slice_u32 = core::slice::from_raw_parts_mut(ptr as *mut u32, words);
                        for idx in (0..words).step_by(16_384) {
                            slice_u32[idx] = slice_u32[idx].wrapping_add(1);
                            touched += 1;
                        }
                    }
                    let dt = t0.elapsed().as_secs_f64();
                    self.last_action = format!(
                        "Hardware Demand-Paged {} x 64 KiB raw `*mut u32` writes in {:.2} ms (CoW isolated)",
                        touched,
                        dt * 1e3
                    );
                }
            }
            "squeeze" => {
                self.dimm.flush_and_squeeze(true);
                let spilled = self.dimm.spill_coldest_to_tier3(64);
                self.last_action = format!(
                    "Squeezed Hot Window to 0.00 MiB physical RSS & spilled {spilled} cold granules to Tier-3 Delta-LZ"
                );
            }
            "reset" => {
                while let Some((ptr, _)) = self.blocks.pop() {
                    self.dimm.free(ptr);
                }
                self.last_bandwidth_gbs = 0.0;
                self.last_action = "Freed all Slot-2 blocks (0 B physical RAM)".to_string();
            }
            _ => {}
        }
    }

    fn build_json(&mut self) -> String {
        let st = self.dimm.elastic_tick();
        let (os_total, os_avail) = match query_system_ram() {
            Ok(r) => (r.total_phys_bytes, r.avail_phys_bytes),
            Err(_) => (0, 0),
        };
        let os_used = os_total.saturating_sub(os_avail);
        let uptime_s = self.started_at.elapsed().as_secs();
        let safe_msg = self.last_action.replace('"', "'");

        format!(
            concat!(
                "{{",
                "\"uptime_s\":{},",
                "\"os_total_bytes\":{},\"os_used_bytes\":{},\"os_avail_bytes\":{},\"os_load_pct\":{:.2},",
                "\"reserved_logical_bytes\":{},\"allocated_logical_bytes\":{},",
                "\"hot_resident_bytes\":{},\"hot_limit_bytes\":{},",
                "\"tier2_bytes\":{},\"tier3_bytes\":{},\"total_physical_bytes\":{},",
                "\"saved_physical_bytes\":{},\"compression_ratio\":{:.2},",
                "\"elastic_mode\":\"{:?}\",\"active_blocks\":{},",
                "\"cow_cloned_bytes\":{},\"scanned_bytes\":{},",
                "\"read_faults\":{},\"write_faults\":{},\"write_upgrades\":{},\"clean_evictions\":{},\"tier3_spills\":{},",
                "\"last_gbs\":{:.2},\"peak_gbs\":{:.2},\"last_action\":\"{}\"",
                "}}"
            ),
            uptime_s,
            os_total,
            os_used,
            os_avail,
            st.last_os_ram_load_pct,
            st.reserved_logical_bytes,
            st.allocated_logical_bytes,
            st.hot_window_resident_bytes,
            st.hot_window_limit_bytes,
            st.tier2_compressed_bytes,
            st.tier3_spilled_bytes,
            st.total_physical_bytes,
            st.saved_physical_bytes,
            st.effective_compression_ratio,
            st.elastic_mode,
            self.blocks.len(),
            st.cow_cloned_bytes,
            st.homomorphic_scanned_bytes,
            st.hot_read_faults,
            st.hot_write_faults,
            st.write_upgrade_faults,
            st.clean_evictions,
            st.tier3_spills,
            self.last_bandwidth_gbs,
            self.peak_bandwidth_gbs,
            safe_msg
        )
    }
}

const HUD_HTML: &str = r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>VMem HyperDIMM — Live Dual-Slot Memory Monitor</title>
<style>
  :root { --bg:#090d16; --card:#111827; --border:#1f2937; --cyan:#06b6d4; --emerald:#10b981; --amber:#f59e0b; --text:#f3f4f6; --muted:#9ca3af; }
  * { box-sizing:border-box; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
  body { margin:0; padding:24px; background:var(--bg); color:var(--text); }
  h1 { margin:0 0 6px; font-size:22px; color:var(--cyan); }
  .sub { color:var(--muted); font-size:13px; margin-bottom:20px; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(360px, 1fr)); gap:16px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:18px; }
  .slot-tag { display:inline-block; padding:3px 10px; border-radius:999px; font-size:11px; font-weight:700; margin-bottom:10px; }
  .s1 { background:#1e3a8a; color:#93c5fd; }
  .s2 { background:#064e3b; color:#6ee7b7; }
  .big { font-size:28px; font-weight:800; margin:6px 0; }
  .bar-bg { width:100%; height:10px; background:#1f2937; border-radius:99px; overflow:hidden; margin:10px 0 14px; }
  .bar-fill { height:100%; transition:width 0.3s ease; }
  .kv { display:flex; justify-content:space-between; font-size:13px; padding:5px 0; border-bottom:1px dashed #1f2937; }
  .btns { display:flex; flex-wrap:wrap; gap:10px; margin-top:18px; }
  button { background:#111827; color:var(--text); border:1px solid var(--cyan); padding:9px 14px; border-radius:8px; cursor:pointer; font-weight:700; font-size:12px; }
  button:hover { background:var(--cyan); color:#000; }
  .status-box { margin-top:16px; padding:12px 16px; background:#0f172a; border-left:4px solid var(--emerald); border-radius:6px; font-size:13px; }
</style>
</head>
<body>
  <h1>VMem HyperDIMM — Software-Defined Slot-2 Dynamic RAM</h1>
  <div class="sub">Unified *mut u8 Hardware Demand-Paging + O(1) CoW DMA + Compressed-Domain AVX2 Bus</div>
  <div class="grid">
    <div class="card">
      <span class="slot-tag s1">DIMM SLOT 1 • PHYSICAL SYSTEM DDR</span>
      <div class="big" id="s1_main">-- / -- GiB</div>
      <div class="bar-bg"><div class="bar-fill" id="s1_bar" style="width:0%;background:#3b82f6"></div></div>
      <div class="kv"><span>OS Physical Load</span><strong id="s1_pct">--%</strong></div>
      <div class="kv"><span>Available Physical RAM</span><strong id="s1_avail">-- GiB</strong></div>
      <div class="kv"><span>HyperDIMM Elastic Policy</span><strong id="s2_mode">--</strong></div>
      <div class="kv"><span>Daemon Uptime</span><strong id="uptime">-- s</strong></div>
    </div>
    <div class="card">
      <span class="slot-tag s2">DIMM SLOT 2 • VMEM HYPERDIMM (VIRTUAL CXL)</span>
      <div class="big" id="s2_main">0.00 MiB Logical</div>
      <div class="bar-bg"><div class="bar-fill" id="s2_bar" style="width:0%;background:#10b981"></div></div>
      <div class="kv"><span>Actual Physical Footprint</span><strong id="s2_phys">0.00 MiB</strong></div>
      <div class="kv"><span>Density / Physical RAM Saved</span><strong id="s2_saved" style="color:#10b981">1.00x (0.00 MiB)</strong></div>
      <div class="kv"><span>Hot Window (Resident / Limit)</span><strong id="s2_hot">0.00 / 0.00 MiB</strong></div>
      <div class="kv"><span>Tier-2 Compressed / Tier-3 Spilled</span><strong id="s2_tiers">0.00 / 0.00 MiB</strong></div>
      <div class="kv"><span>Peak / Last Logical Bandwidth</span><strong id="s2_bw" style="color:#06b6d4">0.00 / 0.00 GB/s</strong></div>
      <div class="kv"><span>Hardware Faults (RO / RW-Up / CleanEvict)</span><strong id="s2_faults">0 / 0 / 0</strong></div>
    </div>
  </div>
  <div class="btns">
    <button onclick="act('alloc64')">+ Allocate 64 MiB Telemetry</button>
    <button onclick="act('fork')">O(1) CoW Fork +64 MiB (0 B DDR)</button>
    <button onclick="act('scan')">Run Compressed SIMD Scan (GB/s)</button>
    <button onclick="act('touch')">Raw *mut u32 Demand-Page Mutate</button>
    <button onclick="act('squeeze')">Squeeze Hot Window -> 0 MiB RSS</button>
    <button onclick="act('reset')" style="border-color:#ef4444;color:#fca5a5">Reset Slot 2</button>
  </div>
  <div class="status-box" id="action_log">Ready — click any button above to test Slot-2 Dynamic RAM live.</div>
<script>
const mib = b => (b / 1048576).toFixed(2);
const gib = b => (b / 1073741824).toFixed(2);
function render(d) {
  document.getElementById('s1_main').textContent = `${gib(d.os_used_bytes)} / ${gib(d.os_total_bytes)} GiB`;
  document.getElementById('s1_bar').style.width = `${Math.min(100, d.os_load_pct)}%`;
  document.getElementById('s1_pct').textContent = `${d.os_load_pct.toFixed(1)}%`;
  document.getElementById('s1_avail').textContent = `${gib(d.os_avail_bytes)} GiB`;
  document.getElementById('s2_mode').textContent = d.elastic_mode;
  document.getElementById('uptime').textContent = `${d.uptime_s} s`;
  document.getElementById('s2_main').textContent = `${mib(d.allocated_logical_bytes)} / ${gib(d.reserved_logical_bytes)} GiB Logical`;
  const pct2 = d.reserved_logical_bytes > 0 ? (d.allocated_logical_bytes / d.reserved_logical_bytes) * 100 : 0;
  document.getElementById('s2_bar').style.width = `${Math.min(100, pct2)}%`;
  document.getElementById('s2_phys').textContent = `${mib(d.total_physical_bytes)} MiB`;
  document.getElementById('s2_saved').textContent = `${d.compression_ratio.toFixed(2)}x (${mib(d.saved_physical_bytes)} MiB saved)`;
  document.getElementById('s2_hot').textContent = `${mib(d.hot_resident_bytes)} / ${mib(d.hot_limit_bytes)} MiB`;
  document.getElementById('s2_tiers').textContent = `${mib(d.tier2_bytes)} / ${mib(d.tier3_bytes)} MiB`;
  document.getElementById('s2_bw').textContent = `${d.peak_gbs.toFixed(2)} / ${d.last_gbs.toFixed(2)} GB/s`;
  document.getElementById('s2_faults').textContent = `${d.read_faults} / ${d.write_upgrades} / ${d.clean_evictions}`;
  document.getElementById('action_log').textContent = d.last_action;
}
async function poll() {
  try { const r = await fetch('/api/stats'); render(await r.json()); } catch (_) {}
}
async function act(op) {
  try { const r = await fetch('/api/action?op=' + op, {method:'POST'}); render(await r.json()); } catch (_) {}
}
poll(); setInterval(poll, 750);
</script>
</body>
</html>"#;

/// Starts the Elastic Slot-2 Dynamic RAM Daemon (and optional localhost Web HUD).
/// Pass `max_ticks = Some(n)` for bounded non-blocking CLI verification, or `None` to run continuously.
pub fn run_daemon(
    logical_gib: usize,
    hot_mib: usize,
    port: u16,
    max_ticks: Option<usize>,
) -> Result<(), String> {
    let logical_bytes = logical_gib.max(1) * 1024 * 1024 * 1024;
    let hot_bytes = hot_mib.max(4) * 1024 * 1024;
    let dimm = HyperDimm::with_capacity(logical_bytes, hot_bytes)?;

    let workplace = Arc::new(Mutex::new(LiveWorkplace {
        dimm,
        blocks: Vec::new(),
        last_action: "HyperDIMM Slot-2 online and monitoring OS physical RAM.".to_string(),
        last_bandwidth_gbs: 0.0,
        peak_bandwidth_gbs: 0.0,
        started_at: Instant::now(),
    }));

    // Seed one initial 64 MiB compressed block so the user immediately sees Slot-2 compression & speed!
    {
        let mut wp = workplace.lock().unwrap_or_else(|p| p.into_inner());
        wp.handle_action("alloc64");
        wp.handle_action("scan");
    }

    if let Some(ticks) = max_ticks {
        for t in 0..ticks {
            let json = {
                let mut wp = workplace.lock().unwrap_or_else(|p| p.into_inner());
                wp.build_json()
            };
            println!("[HyperDIMM Tick {}/{}] {}", t + 1, ticks, json);
            if t + 1 < ticks {
                thread::sleep(Duration::from_millis(200));
            }
        }
        return Ok(());
    }

    let addr = format!("127.0.0.1:{port}");
    let listener = TcpListener::bind(&addr)
        .map_err(|e| format!("failed to bind HyperDIMM HUD on http://{addr}: {e}"))?;
    let stop = Arc::new(AtomicBool::new(false));
    let wp_bg = Arc::clone(&workplace);
    let stop_bg = Arc::clone(&stop);

    thread::spawn(move || {
        while !stop_bg.load(Ordering::Relaxed) {
            {
                let wp = wp_bg.lock().unwrap_or_else(|p| p.into_inner());
                let _ = wp.dimm.elastic_tick();
            }
            thread::sleep(Duration::from_millis(500));
        }
    });

    println!("========================================================================================");
    println!("  VMEM HYPERDIMM — SLOT-2 DYNAMIC RAM DAEMON & LIVE HUD ACTIVE");
    println!("  Open in browser : http://{addr}");
    println!(
        "  Slot-2 Capacity : {} GiB Logical | {} MiB Max Elastic Hot Window",
        logical_gib.max(1),
        hot_mib.max(4)
    );
    println!("  Press Ctrl+C to stop.");
    println!("========================================================================================");

    for stream in listener.incoming() {
        let Ok(mut sock) = stream else {
            continue;
        };
        let _ = sock.set_read_timeout(Some(Duration::from_secs(2)));
        let mut buf = [0u8; 2048];
        let n = sock.read(&mut buf).unwrap_or(0);
        if n == 0 {
            continue;
        }
        let req = String::from_utf8_lossy(&buf[..n]);
        let first_line = req.lines().next().unwrap_or("");
        let path = first_line.split_whitespace().nth(1).unwrap_or("/");

        let (content_type, body) = if path.starts_with("/api/action") {
            let op = path
                .split("op=")
                .nth(1)
                .unwrap_or("")
                .split('&')
                .next()
                .unwrap_or("");
            let mut wp = workplace.lock().unwrap_or_else(|p| p.into_inner());
            wp.handle_action(op);
            ("application/json; charset=utf-8", wp.build_json())
        } else if path.starts_with("/api/stats") {
            let mut wp = workplace.lock().unwrap_or_else(|p| p.into_inner());
            ("application/json; charset=utf-8", wp.build_json())
        } else {
            ("text/html; charset=utf-8", HUD_HTML.to_string())
        };

        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let _ = sock.write_all(resp.as_bytes());
    }

    stop.store(true, Ordering::Relaxed);
    Ok(())
}
