// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Layer 5 & Hardware Physics Simulator for FlashStream:
//! - `wom_v`: 16-level QLC Non-Binary Voltage-Based WOM-v coding
//! - `QlcNandSimulator`: FDP multi-stream FTL with Greedy GC and WOM-v in-place rewrites
//! - `UsbTransferSim`: Bandwidth-limited USB pipe & pipeline overlap simulator

pub mod ftl;
pub mod usb;
pub mod wom_v;

pub use ftl::{EnduranceReport, NandConfig, QlcNandSimulator};
pub use usb::{TransferMetrics, UsbTransferSim};
pub use wom_v::{WomCodingMode, WomVPage};

#[cfg(test)]
mod tests {
    use super::*;
    use wom_v::WomVPage;

    fn pseudo_random_bytes(seed: u64, len: usize) -> Vec<u8> {
        let mut x = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            out.push((x & 0xFF) as u8);
        }
        out
    }

    #[test]
    fn test_wom_v_guaranteed_five_generations_bit_exact() {
        let page_len = 4096;
        let mut page = WomVPage::new(page_len);

        // Adversarial worst-case sequence: force every cell to advance +3 on every generation!
        // Gen 1: 0xFF (sym 3), Gen 2: 0xAA (sym 2), Gen 3: 0x55 (sym 1), Gen 4: 0x00 (sym 0), Gen 5: 0xFF (sym 3)
        let adversarial = [0xFFu8, 0xAAu8, 0x55u8, 0x00u8, 0xFFu8];
        for (gen_idx, &pat) in adversarial.iter().enumerate() {
            let payload = vec![pat; page_len];
            let prev_cells = page.cells().to_vec();
            let ok = page.write_in_place(&payload);
            assert!(ok, "Adversarial WOM-v generation {} must succeed without erase", gen_idx + 1);
            assert_eq!(page.read(), payload, "Bit-exact read failed at gen {}", gen_idx + 1);

            // Verify monotonic voltage invariant: new_v >= old_v and new_v <= 15
            for (&old_v, &new_v) in prev_cells.iter().zip(page.cells().iter()) {
                assert!(new_v >= old_v, "Voltage decreased: {} -> {}", old_v, new_v);
                assert!(new_v <= 15, "Voltage exceeded QLC max level 15: {}", new_v);
            }
        }
        assert_eq!(page.write_count(), 5);
        assert_eq!(page.max_voltage(), 15);

        // 6th adversarial write (0xAA requires +3 from 15 -> 18 > 15) must fail cleanly without corrupting Gen 5.
        let overflow_payload = vec![0xAAu8; page_len];
        assert!(!page.write_in_place(&overflow_payload));
        assert_eq!(page.read(), vec![0xFFu8; page_len]);
    }

    #[test]
    fn test_wom_v_arbitrary_random_slices_at_least_five_overwrites() {
        let page_len = 512;
        let mut page = WomVPage::new(page_len);
        let mut successful_gens = 0usize;

        for gen_idx in 0..8 {
            let payload = pseudo_random_bytes(1000 + gen_idx as u64, page_len);
            if page.write_in_place(&payload) {
                successful_gens += 1;
                assert_eq!(page.read(), payload);
            } else {
                break;
            }
        }
        println!("[WOM-v] Random 512B page sustained {} erase-free generations", successful_gens);
        assert!(successful_gens >= 5, "Expected >= 5 erase-free generations, got {}", successful_gens);
    }

    fn run_skewed_workload(enable_fdp_streams: bool, enable_wom_v: bool) -> EnduranceReport {
        // 32 blocks * 16 pages/block = 512 physical pages (2 MB physical capacity at 4 KB/page)
        // High utilization (~75% cold+hot footprint) with interleaved hot-metadata & cold-data writes.
        let cfg = NandConfig {
            page_size: 4096,
            pages_per_block: 16,
            total_blocks: 32,
            enable_fdp_streams,
            enable_wom_v,
        };
        let mut sim = QlcNandSimulator::new(cfg);

        let cold_pages = 320usize;
        let hot_pages = 32usize;
        let hot_base = 10_000usize;

        // Interleave cold data writes (stream 1) with hot metadata updates (stream 0)
        // so that without FDP, hot and cold pages share the same erase blocks.
        let mut cold_cursor = 0usize;
        for round in 0..120usize {
            for i in 0..hot_pages {
                let lba = hot_base + i;
                let data = pseudo_random_bytes((round * 100 + i) as u64, 4096);
                sim.write_stream(lba, 0, &data);

                // Interleave cold-data writes/refreshes (every 4 hot writes, write/update a cold page)
                if i % 4 == 0 {
                    let cold_lba = cold_cursor % cold_pages;
                    let cold_data = pseudo_random_bytes(0xC01D_0000 + cold_lba as u64 + (cold_cursor / cold_pages) as u64 * 9999, 4096);
                    sim.write_stream(cold_lba, 1, &cold_data);
                    cold_cursor += 1;
                }
            }
        }

        // Verify hot and cold data integrity after heavy interleaved churn
        for i in 0..hot_pages {
            let expected = pseudo_random_bytes((119 * 100 + i) as u64, 4096);
            assert_eq!(sim.read_page(hot_base + i).unwrap(), expected);
        }
        let full_cold_passes = cold_cursor / cold_pages;
        let rem = cold_cursor % cold_pages;
        for cold_lba in (0..cold_pages).step_by(32) {
            let pass = if cold_lba < rem { full_cold_passes } else { full_cold_passes - 1 };
            let expected = pseudo_random_bytes(0xC01D_0000 + cold_lba as u64 + pass as u64 * 9999, 4096);
            assert_eq!(sim.read_page(cold_lba).unwrap(), expected);
        }

        sim.report()
    }

    #[test]
    fn test_qlc_nand_fdp_womv_vs_baseline_waf_and_erases() {
        let baseline = run_skewed_workload(false, false);
        let fdp_only = run_skewed_workload(true, false);
        let fdp_womv = run_skewed_workload(true, true);

        println!(
            "[NAND Baseline ] host={} B, nand={} B, WAF={:.3}, erases={}, gc_copied={}, wom_inplace={}",
            baseline.host_bytes_written,
            baseline.nand_bytes_written,
            baseline.waf,
            baseline.block_erases,
            baseline.gc_pages_copied,
            baseline.inplace_wom_rewrites
        );
        println!(
            "[NAND FDP Only ] host={} B, nand={} B, WAF={:.3}, erases={}, gc_copied={}, wom_inplace={}",
            fdp_only.host_bytes_written,
            fdp_only.nand_bytes_written,
            fdp_only.waf,
            fdp_only.block_erases,
            fdp_only.gc_pages_copied,
            fdp_only.inplace_wom_rewrites
        );
        println!(
            "[NAND FDP+WOM-v] host={} B, nand={} B, WAF={:.3}, erases={}, gc_copied={}, wom_inplace={}",
            fdp_womv.host_bytes_written,
            fdp_womv.nand_bytes_written,
            fdp_womv.waf,
            fdp_womv.block_erases,
            fdp_womv.gc_pages_copied,
            fdp_womv.inplace_wom_rewrites
        );

        assert!(baseline.waf > 1.5, "Baseline should suffer significant GC WAF, got {}", baseline.waf);
        assert!(fdp_only.waf < baseline.waf, "FDP should reduce WAF vs baseline");
        assert!(fdp_womv.waf <= fdp_only.waf, "FDP+WOM-v should maintain minimal WAF");
        assert!(
            fdp_womv.block_erases * 4 < fdp_only.block_erases,
            "FDP+WOM-v should dramatically reduce block erases vs FDP-only ({} vs {})",
            fdp_womv.block_erases,
            fdp_only.block_erases
        );
        assert!(
            fdp_womv.block_erases * 10 < baseline.block_erases,
            "FDP+WOM-v should dramatically reduce block erases vs baseline ({} vs {})",
            fdp_womv.block_erases,
            baseline.block_erases
        );
        assert!(fdp_womv.inplace_wom_rewrites > 2000);
    }

    #[test]
    fn test_trim_and_usb_pipe_simulator() {
        let cfg = NandConfig {
            page_size: 512,
            pages_per_block: 4,
            total_blocks: 4,
            enable_fdp_streams: true,
            enable_wom_v: true,
        };
        let mut sim = QlcNandSimulator::new(cfg);
        sim.write_stream(7, 0, b"hello flashstream");
        assert_eq!(sim.read_page(7).unwrap(), b"hello flashstream");
        sim.trim_page(7);
        assert!(sim.read_page(7).is_none());

        let usb = UsbTransferSim {
            bandwidth_mb_s: 400.0,
            per_io_latency_us: 25.0,
        };
        // Baseline: 100 MB raw, 25600 discrete 4KB IOs, 0.05s CPU
        let raw = usb.simulate(100_000_000, 100_000_000, 25_600, 0.05);
        // FlashStream: 100 MB logical -> 12 MB wire, 6 superblock IOs, 0.02s CPU
        let fs = usb.simulate(100_000_000, 12_000_000, 6, 0.02);

        println!(
            "[USB Baseline] wire={} B, wall={:.4}s, eff={:.2} MB/s",
            raw.wire_bytes, raw.wall_time_sec, raw.effective_throughput_mb_s
        );
        println!(
            "[USB FlashStm] wire={} B, wall={:.4}s, eff={:.2} MB/s",
            fs.wire_bytes, fs.wall_time_sec, fs.effective_throughput_mb_s
        );

        assert!(fs.effective_throughput_mb_s > 2000.0);
        assert!(fs.wall_time_sec < raw.wall_time_sec / 10.0);
    }

    #[test]
    fn test_oob_coset_4c1m_and_8c1m_9_to_11_plus_whole_4kb_generations() {
        let page_len = 4096;

        // 1. Worst-case adversarial whole-4KB-page torture on 4c+1m+OOB:
        // Advance the 4 data symbols of EVERY byte by +(0, 1, 2, 3) mod 4 on every generation
        // so no uniform coset shift `dm` can cancel all 4 data cells simultaneously!
        let mut adv_page = WomVPage::new_oob_coset_4c1m(page_len);
        let mut s = [0u8, 0, 0, 0];
        let mut adv_gens = 0usize;
        let mut last_valid_payload = vec![0u8; page_len];

        for g in 0..16 {
            s[0] = (s[0] + 0) & 3;
            s[1] = (s[1] + 1) & 3;
            s[2] = (s[2] + 2) & 3;
            s[3] = (s[3] + 3) & 3;
            let pat = s[0] | (s[1] << 2) | (s[2] << 4) | (s[3] << 6);
            let payload: Vec<u8> = (0..page_len)
                .map(|i| pat.rotate_left(((i & 3) * 2) as u32))
                .collect();
            let prev_cells = adv_page.cells().to_vec();
            if adv_page.write_in_place(&payload) {
                adv_gens += 1;
                assert_eq!(adv_page.read(), payload, "4c1m adversarial read mismatch at gen {}", g + 1);
                for (&old_v, &new_v) in prev_cells.iter().zip(adv_page.cells().iter()) {
                    assert!(new_v >= old_v && new_v <= 15, "QLC monotonic invariant violated: {old_v} -> {new_v}");
                }
                last_valid_payload = payload;
            } else {
                // Failed write must preserve previous generation & physical cell voltages untouched!
                assert_eq!(adv_page.cells(), prev_cells.as_slice());
                assert_eq!(adv_page.read(), last_valid_payload);
                break;
            }
        }
        println!("[WOM-v 4c+1m+OOB] Whole-4KB adversarial page sustained {adv_gens} erase-free generations");
        assert!(
            adv_gens >= 9,
            "expected >= 9 guaranteed adversarial whole-4KB-page generations, got {adv_gens}"
        );

        // 2. Random whole-4KB-page Monte Carlo across 16 independent 4096-byte pages:
        let trials = 16usize;
        let mut sum_gens_4c1m = 0usize;
        let mut min_gens_4c1m = usize::MAX;
        for t in 0..trials {
            let mut page = WomVPage::new_oob_coset_4c1m(page_len);
            let mut gens = 0usize;
            for g in 0..20 {
                let payload = pseudo_random_bytes(((t * 1000 + g + 1) as u64) * 0x517C_C1B7, page_len);
                let prev_cells = page.cells().to_vec();
                if page.write_in_place(&payload) {
                    gens += 1;
                    assert_eq!(page.read(), payload);
                    for (&old_v, &new_v) in prev_cells.iter().zip(page.cells().iter()) {
                        assert!(new_v >= old_v && new_v <= 15);
                    }
                } else {
                    assert_eq!(page.cells(), prev_cells.as_slice());
                    break;
                }
            }
            sum_gens_4c1m += gens;
            min_gens_4c1m = min_gens_4c1m.min(gens);
        }
        let mean_4c1m = sum_gens_4c1m as f64 / trials as f64;
        println!(
            "[WOM-v 4c+1m+OOB] Whole-4KB random pages: mean = {mean_4c1m:.2} gens, min = {min_gens_4c1m} gens"
        );
        assert!(
            min_gens_4c1m >= 10 && mean_4c1m >= 10.5,
            "expected >= 10.5 mean random whole-4KB generations on 4c+1m+OOB, got mean={mean_4c1m:.2}, min={min_gens_4c1m}"
        );

        // 3. Compact 8c+1m+OOB mode (including odd byte length 513 B & full 4096 B page)
        let mut sum_gens_8c1m = 0usize;
        for t in 0..8usize {
            let mut page8 = WomVPage::new_oob_coset_8c1m(page_len);
            let mut gens = 0usize;
            for g in 0..16 {
                let payload = pseudo_random_bytes(((t * 777 + g + 5) as u64) * 0x9E37_79B9, page_len);
                let prev_cells = page8.cells().to_vec();
                if page8.write_in_place(&payload) {
                    gens += 1;
                    assert_eq!(page8.read(), payload);
                    for (&old_v, &new_v) in prev_cells.iter().zip(page8.cells().iter()) {
                        assert!(new_v >= old_v && new_v <= 15);
                    }
                } else {
                    break;
                }
            }
            sum_gens_8c1m += gens;
        }
        let mean_8c1m = sum_gens_8c1m as f64 / 8.0;
        println!("[WOM-v 8c+1m+OOB] Whole-4KB random pages: mean = {mean_8c1m:.2} gens");
        assert!(mean_8c1m >= 9.0, "expected >= 9.0 mean gens on 8c+1m+OOB, got {mean_8c1m:.2}");

        // Odd byte length test on 8c+1m+OOB + Native 16-level Cold QLC (4.0 b/cell, 2 cells/byte)
        let mut odd_page = WomVPage::new_oob_coset_8c1m(513);
        for g in 0..9 {
            let p = pseudo_random_bytes(9000 + g, 513);
            assert!(odd_page.write_in_place(&p));
            assert_eq!(odd_page.read(), p);
        }

        let mut cold_qlc = WomVPage::new_native_qlc(4096);
        assert_eq!(cold_qlc.cells().len(), 4096 * 2); // 4.0 bits/cell!
        let cold_data = pseudo_random_bytes(0xC01D_CAFE, 4096);
        assert!(cold_qlc.write_in_place(&cold_data));
        assert_eq!(cold_qlc.read(), cold_data);

        // 4. Regression test for 131,073-byte (`pairs == 65536` + odd tail byte) OOB redirect boundary on 8c+1m+OOB:
        // Saturate ONLY the final odd byte `data[131_072]` across 10 writes while keeping `data[0..2]` intact!
        let boundary_len = 131_073;
        let mut boundary_page = WomVPage::new_oob_coset_8c1m(boundary_len);
        let mut buf = vec![0xA5u8; boundary_len];
        let mut s = [0u8, 0, 0, 0];
        for g in 0..12 {
            s[1] = (s[1] + 1) & 3;
            s[2] = (s[2] + 2) & 3;
            s[3] = (s[3] + 3) & 3;
            buf[boundary_len - 1] = s[0] | (s[1] << 2) | (s[2] << 4) | (s[3] << 6);
            assert!(
                boundary_page.write_in_place(&buf),
                "131,073B odd-tail OOB redirect must succeed at gen {}",
                g + 1
            );
            let got = boundary_page.read();
            assert_eq!(got[0], 0xA5);
            assert_eq!(got[1], 0xA5);
            assert_eq!(got[boundary_len - 1], buf[boundary_len - 1]);
        }
        assert!(
            boundary_page.oob_redirects_used() > 0,
            "odd tail byte at index 131072 must exercise OOB spare redirect"
        );
    }
}
