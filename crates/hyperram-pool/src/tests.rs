// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

use std::hint::black_box;
use std::time::Instant;

use crate::{BdiLineMode, BdiPage, PageId, VirtualRamPool};

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn fill_mode_line(line_idx: usize, out: &mut [u8; 64]) {
    *out = [0u8; 64];
    match line_idx % 8 {
        0 => {
            // Mode 0: Zero (0 B)
        }
        1 => {
            // Mode 1: RepeatU64 (8 B)
            let pat = 0xDEAD_BEEF_CAFE_0000u64 | (line_idx as u64);
            for k in 0..8 {
                out[k * 8..(k + 1) * 8].copy_from_slice(&pat.to_le_bytes());
            }
        }
        2 => {
            // Mode 2: Base8Delta1 canonical (16 B)
            let base = 0x0000_7FF8_4020_1000u64.wrapping_add((line_idx as u64) * 4096);
            let deltas: [i8; 8] = [-128, -64, -1, 0, 1, 37, 99, 127];
            for k in 0..8 {
                let w = base.wrapping_add(deltas[k] as i64 as u64);
                out[k * 8..(k + 1) * 8].copy_from_slice(&w.to_le_bytes());
            }
        }
        3 => {
            // Mode 2: Base8Delta1 shifted window + u64::MAX wraparound (max - min = 255, w[1]-w[0] > 127)
            let w0 = u64::MAX - 50;
            let offsets: [i64; 8] = [0, 255, 10, 200, 130, 5, 254, 80];
            for k in 0..8 {
                let w = w0.wrapping_add(offsets[k] as u64);
                out[k * 8..(k + 1) * 8].copy_from_slice(&w.to_le_bytes());
            }
        }
        4 => {
            // Mode 3: Base4Delta1 (20 B) — 16 x u32 with small deltas, varying high/low u32 so u64 delta > i16!
            let base = 0x0400_8000u32.wrapping_add((line_idx as u32) * 256);
            let deltas: [i8; 16] = [
                -128, 127, -90, 85, -45, 60, -12, 19, 0, 5, -100, 110, -3, 77, -64, 32,
            ];
            for k in 0..16 {
                let w = base.wrapping_add(deltas[k] as i32 as u32);
                out[k * 4..(k + 1) * 4].copy_from_slice(&w.to_le_bytes());
            }
        }
        5 => {
            // Mode 3: Base4Delta1 shifted window across u32::MAX wraparound (max - min = 255)
            let u0 = u32::MAX - 20;
            for k in 0..16 {
                let step = ((k * 17) % 256) as u32; // spans 0..=255
                let w = u0.wrapping_add(step);
                out[k * 4..(k + 1) * 4].copy_from_slice(&w.to_le_bytes());
            }
        }
        6 => {
            // Mode 4: Base8Delta2 (24 B) — 8 x u64 with i16 deltas including shifted 65535 span
            let w0 = 0xFFFF_8000_0010_0000u64.wrapping_add((line_idx as u64) << 20);
            let offsets: [i64; 8] = [0, 65535, 300, 42000, 1024, 60000, 512, 33000];
            for k in 0..8 {
                let w = w0.wrapping_add(offsets[k] as u64);
                out[k * 8..(k + 1) * 8].copy_from_slice(&w.to_le_bytes());
            }
        }
        _ => {
            // Mode 5: Raw64 (64 B) — high-entropy PRNG words
            let mut seed = 0xA5A5_5A5A_F0F0_0F0Fu64 ^ (line_idx as u64);
            for k in 0..8 {
                let w = splitmix64(&mut seed);
                out[k * 8..(k + 1) * 8].copy_from_slice(&w.to_le_bytes());
            }
        }
    }
}

#[test]
fn test_bdi_all_modes_bit_exact_and_o1_random_access() {
    let mut page = [0u8; 4096];
    let mut expected_payload_bytes = 0usize;

    for line_idx in 0..64 {
        let mut line = [0u8; 64];
        fill_mode_line(line_idx, &mut line);
        page[line_idx * 64..(line_idx + 1) * 64].copy_from_slice(&line);

        expected_payload_bytes += match line_idx % 8 {
            0 => 0,
            1 => 8,
            2 | 3 => 16,
            4 | 5 => 20,
            6 => 24,
            _ => 64,
        };
    }

    let bdi = BdiPage::encode(&page).expect("mixed-mode page must compress < 4096 bytes");
    assert_eq!(bdi.compressed_bytes(), 128 + expected_payload_bytes);
    assert!(bdi.compressed_bytes() < 4096);

    // Verify selected mode per cache line and O(1) decode_cache_line bit-exactness
    for line_idx in 0..64 {
        let expected_mode = match line_idx % 8 {
            0 => BdiLineMode::Zero,
            1 => BdiLineMode::RepeatU64,
            2 | 3 => BdiLineMode::Base8Delta1,
            4 | 5 => BdiLineMode::Base4Delta1,
            6 => BdiLineMode::Base8Delta2,
            _ => BdiLineMode::Raw64,
        };
        assert_eq!(
            bdi.line_mode(line_idx),
            expected_mode,
            "unexpected mode at line {line_idx}"
        );
        assert_eq!(
            bdi.decode_cache_line(line_idx),
            page[line_idx * 64..(line_idx + 1) * 64],
            "cache line mismatch at line {line_idx}"
        );
    }

    // Verify decode_full 100% bit-exact roundtrip
    assert_eq!(bdi.decode_full(), page);

    // Exhaustively test read_u64 at EVERY possible byte offset 0..=4088 (aligned, unaligned, and line-straddling)
    for byte_offset in 0..=(4096 - 8) {
        let expected = u64::from_le_bytes(page[byte_offset..byte_offset + 8].try_into().unwrap());
        let actual = bdi.read_u64(byte_offset);
        assert_eq!(
            actual, expected,
            "read_u64 mismatch at byte_offset={byte_offset}"
        );
    }

    // Constructive O(1) single-cache-line isolation proof:
    // Poison directory entries (with panicking tag=7) and payload bytes of all 63 other lines,
    // then verify decode_cache_line(keep) and read_u64(keep*64 + off) still succeed bit-identically.
    for keep_line in 0..64 {
        let mut isolated = bdi.clone();
        isolated.poison_all_lines_except(keep_line);
        let expected_line = &page[keep_line * 64..(keep_line + 1) * 64];
        assert_eq!(&isolated.decode_cache_line(keep_line), expected_line);

        for in_line_off in 0..=56 {
            let abs_off = keep_line * 64 + in_line_off;
            let expected_u64 =
                u64::from_le_bytes(page[abs_off..abs_off + 8].try_into().unwrap());
            assert_eq!(isolated.read_u64(abs_off), expected_u64);
        }
    }

    // Verify high-entropy 4 KB page returns None (compressed size >= 4096)
    let mut high_entropy = [0u8; 4096];
    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    for chunk in high_entropy.chunks_exact_mut(8) {
        chunk.copy_from_slice(&splitmix64(&mut rng).to_le_bytes());
    }
    assert!(
        BdiPage::encode(&high_entropy).is_none(),
        "incompressible random page must return None"
    );
}

#[test]
fn test_cow_dedup_and_mutation_isolation() {
    let mut pool = VirtualRamPool::new();

    // Build a realistic compressible template page
    let mut template_bdi = [0u8; 4096];
    for i in 0..512 {
        let val = 0x0000_7FF6_1000_0000u64 + ((i % 16) as u64) * 8;
        template_bdi[i * 8..(i + 1) * 8].copy_from_slice(&val.to_le_bytes());
    }

    // Build an incompressible high-entropy template page
    let mut template_raw = [0u8; 4096];
    let mut seed = 0xCAFE_F00D_BAAD_BEEFu64;
    for chunk in template_raw.chunks_exact_mut(8) {
        chunk.copy_from_slice(&splitmix64(&mut seed).to_le_bytes());
    }

    // Allocate 10 identical BDI pages and 10 identical Raw pages
    let mut bdi_ids = Vec::with_capacity(10);
    for _ in 0..10 {
        bdi_ids.push(pool.alloc_page(&template_bdi));
    }
    let mut raw_ids = Vec::with_capacity(10);
    for _ in 0..10 {
        raw_ids.push(pool.alloc_page(&template_raw));
    }

    let s0 = pool.stats();
    assert_eq!(s0.logical_pages, 20);
    assert_eq!(s0.cow_shared_pages, 20);
    assert_eq!(s0.unique_cow_frames, 2);
    assert_eq!(s0.bdi_compressed_pages, 0);
    assert_eq!(s0.raw_pages, 0);

    // Mutate 1 of the 10 BDI CoW pages (index 3) and 1 of the 10 Raw CoW pages (index 6)
    let mut mutated_bdi = template_bdi;
    mutated_bdi[0..8].copy_from_slice(&0x1111_2222_3333_4444u64.to_le_bytes());
    mutated_bdi[4088..4096].copy_from_slice(&0x9999_AAAA_BBBB_CCCCu64.to_le_bytes());
    assert!(pool.write_page(bdi_ids[3], &mutated_bdi));

    let mut mutated_raw = template_raw;
    mutated_raw[128..136].copy_from_slice(&0xFEED_FACE_DEAD_C0DEu64.to_le_bytes());
    assert!(pool.write_page(raw_ids[6], &mutated_raw));

    // Verify mutated pages reflect new contents
    assert_eq!(pool.read_page(bdi_ids[3]).unwrap(), mutated_bdi);
    assert_eq!(pool.read_u64(bdi_ids[3], 0), Some(0x1111_2222_3333_4444));
    assert_eq!(pool.read_u64(bdi_ids[3], 4088), Some(0x9999_AAAA_BBBB_CCCC));
    assert_eq!(pool.read_page(raw_ids[6]).unwrap(), mutated_raw);
    assert_eq!(pool.read_u64(raw_ids[6], 128), Some(0xFEED_FACE_DEAD_C0DE));

    // Verify all other 9 + 9 = 18 sibling CoW pages remain 100% untouched!
    for (idx, &pid) in bdi_ids.iter().enumerate() {
        if idx != 3 {
            assert_eq!(
                pool.read_page(pid).unwrap(),
                template_bdi,
                "CoW sibling bdi_ids[{idx}] was corrupted by mutation!"
            );
            assert_eq!(
                pool.read_cache_line(pid, 0).unwrap(),
                template_bdi[0..64],
                "CoW cache line mismatch on bdi_ids[{idx}]"
            );
        }
    }
    for (idx, &pid) in raw_ids.iter().enumerate() {
        if idx != 6 {
            assert_eq!(
                pool.read_page(pid).unwrap(),
                template_raw,
                "CoW sibling raw_ids[{idx}] was corrupted by mutation!"
            );
        }
    }

    let s1 = pool.stats();
    assert_eq!(s1.cow_shared_pages, 18);
    assert_eq!(s1.unique_cow_frames, 2);
    assert_eq!(s1.bdi_compressed_pages, 1);
    assert_eq!(s1.raw_pages, 1);

    // Mutate 8 more of bdi_ids (indices 0,1,2,4,5,6,7,8 -> Zero page) so only bdi_ids[9] remains on template_bdi;
    // verify O(1) owner_xor demotion from CowFrame back to unique BdiPage.
    let zero_page = [0u8; 4096];
    for (idx, &pid) in bdi_ids.iter().enumerate() {
        if idx != 3 && idx != 9 {
            assert!(pool.write_page(pid, &zero_page));
        }
    }
    let s2 = pool.stats();
    assert_eq!(s2.zero_pages, 8);
    assert_eq!(s2.unique_cow_frames, 1);
    assert_eq!(s2.cow_shared_pages, 9); // 9 remaining raw_ids
    assert_eq!(s2.bdi_compressed_pages, 2); // bdi_ids[3] + demoted survivor bdi_ids[9]
    assert_eq!(pool.read_page(bdi_ids[9]).unwrap(), template_bdi);
}

#[test]
fn test_cold_eviction_and_restore_roundtrip() {
    let mut pool = VirtualRamPool::new();
    let mut truth: Vec<[u8; 4096]> = Vec::new();
    let mut ids: Vec<PageId> = Vec::new();

    // Page 0: Zero page (0 payload bytes; should not be evicted ahead of payload-bearing cold pages)
    let zero = [0u8; 4096];
    ids.push(pool.alloc_page(&zero));
    truth.push(zero);

    // Pages 1..=6: BDI-compressible pages
    for p in 1..=6u64 {
        let mut page = [0u8; 4096];
        for w in 0..512u64 {
            let val = (p << 32) | (w & 31);
            page[(w as usize) * 8..(w as usize + 1) * 8].copy_from_slice(&val.to_le_bytes());
        }
        ids.push(pool.alloc_page(&page));
        truth.push(page);
    }

    // Pages 7, 8: CoW duplicate Raw pages
    let mut shared_raw = [0u8; 4096];
    let mut rng = 0x7777_8888_9999_AAAAu64;
    for chunk in shared_raw.chunks_exact_mut(8) {
        chunk.copy_from_slice(&splitmix64(&mut rng).to_le_bytes());
    }
    ids.push(pool.alloc_page(&shared_raw));
    truth.push(shared_raw);
    ids.push(pool.alloc_page(&shared_raw));
    truth.push(shared_raw);

    // Page 9: Unique Raw page
    let mut unique_raw = [0u8; 4096];
    for chunk in unique_raw.chunks_exact_mut(8) {
        chunk.copy_from_slice(&splitmix64(&mut rng).to_le_bytes());
    }
    ids.push(pool.alloc_page(&unique_raw));
    truth.push(unique_raw);

    // Touch pages 1, 3, 5, 8 via read_page / read_cache_line / read_u64 so they become HOT.
    // Untouched payload-bearing pages (coldest in strict allocation tick order): 2, 4, 6, 7, 9.
    assert!(pool.read_page(ids[1]).is_some());
    assert!(pool.read_cache_line(ids[3], 12).is_some());
    assert!(pool.read_u64(ids[5], 64).is_some());
    assert!(pool.read_u64(ids[8], 128).is_some());

    let ram_before = pool.stats().physical_ram_bytes;

    // Evict 4 coldest pages -> must be ids[2], ids[4], ids[6], ids[7]
    let evicted = pool.evict_coldest_pages(4);
    assert_eq!(evicted.len(), 4);
    let evicted_ids: Vec<PageId> = evicted.iter().map(|(id, _)| *id).collect();
    assert_eq!(evicted_ids, vec![ids[2], ids[4], ids[6], ids[7]]);

    for (pid, data) in &evicted {
        assert_eq!(*data, truth[pid.0 as usize]);
        assert!(pool.read_page(*pid).is_none());
        assert!(pool.read_cache_line(*pid, 0).is_none());
        assert!(pool.read_u64(*pid, 0).is_none());
    }

    let stats_evicted = pool.stats();
    assert_eq!(stats_evicted.spilled_pages, 4);
    assert!(
        stats_evicted.physical_ram_bytes < ram_before,
        "evicting pages must reduce physical_ram_bytes ({} vs {})",
        stats_evicted.physical_ram_bytes,
        ram_before
    );
    // ids[8] was sharing CoW with ids[7]; after ids[7] spilled, ids[8] must still be intact!
    assert_eq!(pool.read_page(ids[8]).unwrap(), shared_raw);

    // Restoring non-spilled or out-of-bounds PageIds must return false
    assert!(!pool.restore_spilled_page(ids[1], &truth[1]));
    assert!(!pool.restore_spilled_page(PageId(99_999), &zero));

    // Restore all 4 spilled pages and verify 100% bit-exact recovery across the entire pool
    for (pid, data) in &evicted {
        assert!(pool.restore_spilled_page(*pid, data));
    }

    let stats_restored = pool.stats();
    assert_eq!(stats_restored.spilled_pages, 0);
    assert_eq!(stats_restored.cow_shared_pages, 2); // ids[7] and ids[8] automatically re-deduplicated!
    assert_eq!(stats_restored.unique_cow_frames, 1);

    for (idx, &pid) in ids.iter().enumerate() {
        assert_eq!(
            pool.read_page(pid).unwrap(),
            truth[idx],
            "post-restore mismatch on page {idx}"
        );
    }
}

/// Deterministic generator for 8,192 realistic mixed OS/application 4 KB pages (32 MiB logical)
/// without holding a 32 MiB shadow copy in RAM (keeps peak test RAM < 16 MiB << 128 MiB limit).
fn generate_realistic_workload_page(page_idx: usize, out: &mut [u8; 4096]) {
    let bucket = page_idx % 100;
    if bucket < 18 {
        // 18%: Zero-initialized BSS / heap / guard pages
        *out = [0u8; 4096];
    } else if bucket < 42 {
        // 24%: CoW-deduplicable shared library / VM struct / runtime template pages (64 unique templates)
        let template_id = (page_idx % 64) as u64;
        for line in 0..64usize {
            let line_slice = &mut out[line * 64..(line + 1) * 64];
            if line % 4 == 0 {
                line_slice.fill(0);
            } else {
                let base = 0x0000_7FF7_8000_0000u64 + (template_id << 16) + (line as u64) * 64;
                for w in 0..8usize {
                    let word = base + (w as u64) * 8;
                    line_slice[w * 8..(w + 1) * 8].copy_from_slice(&word.to_le_bytes());
                }
            }
        }
    } else if bucket < 88 {
        // 46%: Unique BDI-compressible application heap / stack / columnar / pointer-table pages
        let page_tag = (page_idx as u64).wrapping_mul(0x1_0000);
        for line in 0..64usize {
            let line_slice = &mut out[line * 64..(line + 1) * 64];
            match (page_idx + line) % 6 {
                0 => {
                    // Sparse zero cache line in struct/stack frame
                    line_slice.fill(0);
                }
                1 => {
                    // Repeated sentinel / arena fill word (RepeatU64: 8 B)
                    let fill = 0x00FF_00FF_0000_0000u64 | page_tag | (line as u64);
                    for w in 0..8usize {
                        line_slice[w * 8..(w + 1) * 8].copy_from_slice(&fill.to_le_bytes());
                    }
                }
                2 | 3 => {
                    // Heap pointers / timestamps within i8 delta (Base8Delta1: 16 B)
                    let base = 0x0000_0240_1000_0000u64 + page_tag + (line as u64) * 256;
                    for w in 0..8usize {
                        let delta = ((w as i64) * 16) - 56;
                        let val = base.wrapping_add(delta as u64);
                        line_slice[w * 8..(w + 1) * 8].copy_from_slice(&val.to_le_bytes());
                    }
                }
                4 => {
                    // Packed 32-bit integer / index array (Base4Delta1: 20 B)
                    let base32 = 100_000u32
                        .wrapping_add((page_idx as u32) * 32)
                        .wrapping_add(line as u32);
                    for w in 0..16usize {
                        let val = base32.wrapping_add(((w * 7) & 0x7F) as u32);
                        line_slice[w * 4..(w + 1) * 4].copy_from_slice(&val.to_le_bytes());
                    }
                }
                _ => {
                    // Wider pointer offsets / counters within i16 delta (Base8Delta2: 24 B)
                    let base = 0x0000_0180_0000_0000u64 + page_tag;
                    for w in 0..8usize {
                        let delta = ((w as i64) * 1024) - 3500 + ((line as i64) * 16);
                        let val = base.wrapping_add(delta as u64);
                        line_slice[w * 8..(w + 1) * 8].copy_from_slice(&val.to_le_bytes());
                    }
                }
            }
        }
    } else {
        // 12%: Incompressible high-entropy pages (TLS ciphertext / compressed media chunks)
        let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ ((page_idx as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
        for chunk in out.chunks_exact_mut(8) {
            chunk.copy_from_slice(&splitmix64(&mut seed).to_le_bytes());
        }
    }
}

#[test]
fn test_8192_mixed_pages_capacity_and_500k_random_read_u64_benchmark() {
    const NUM_PAGES: usize = 8_192; // 32 MiB logical working set (>5x the 6 MB L3 cache)
    const NUM_LOOKUPS: usize = 500_000;

    let mut pool = VirtualRamPool::new();
    let mut page_buf = [0u8; 4096];

    let t_pack = Instant::now();
    for idx in 0..NUM_PAGES {
        generate_realistic_workload_page(idx, &mut page_buf);
        let pid = pool.alloc_page(&page_buf);
        assert_eq!(pid.0 as usize, idx);
    }
    let pack_elapsed = t_pack.elapsed();

    let stats = pool.stats();
    assert_eq!(stats.logical_pages, NUM_PAGES);
    assert_eq!(stats.logical_bytes, NUM_PAGES * 4096);
    assert_eq!(
        stats.logical_pages,
        stats.zero_pages
            + stats.cow_shared_pages
            + stats.bdi_compressed_pages
            + stats.raw_pages
            + stats.spilled_pages
    );
    assert!(
        stats.capacity_multiplier > 3.0,
        "expected >3.0x capacity_multiplier, got {:.3}x",
        stats.capacity_multiplier
    );

    // Time 500,000 random 8-byte-aligned read_u64 lookups across all 8,192 pages
    let mut rng = 0x243F_6A88_85A3_08D3u64;
    let mut acc = 0u64;
    let t_lookup = Instant::now();
    for _ in 0..NUM_LOOKUPS {
        let r = splitmix64(&mut rng);
        let pid = PageId(((r as usize) & (NUM_PAGES - 1)) as u32);
        let byte_offset = (((r >> 16) as usize) & 511) << 3;
        let val = pool.read_u64(black_box(pid), black_box(byte_offset)).unwrap();
        acc = acc.wrapping_add(val);
    }
    let lookup_elapsed = t_lookup.elapsed();
    black_box(acc);

    // Also measure direct single-BdiPage O(1) read_u64 latency for L1-hot reference
    generate_realistic_workload_page(55, &mut page_buf);
    let sample_bdi = BdiPage::encode(&page_buf).expect("page 55 must be BDI-compressible");
    let mut rng_bdi = 0x1319_8A2E_0370_7344u64;
    let mut acc_bdi = 0u64;
    let t_bdi = Instant::now();
    for _ in 0..NUM_LOOKUPS {
        let r = splitmix64(&mut rng_bdi);
        let byte_offset = ((r as usize) & 511) << 3;
        acc_bdi = acc_bdi.wrapping_add(sample_bdi.read_u64(black_box(byte_offset)));
    }
    let bdi_elapsed = t_bdi.elapsed();
    black_box(acc_bdi);

    let pool_ns_per_op = lookup_elapsed.as_nanos() as f64 / NUM_LOOKUPS as f64;
    let bdi_ns_per_op = bdi_elapsed.as_nanos() as f64 / NUM_LOOKUPS as f64;
    let pack_mb_s =
        (stats.logical_bytes as f64 / (1024.0 * 1024.0)) / pack_elapsed.as_secs_f64();

    println!("\n=== HyperRAM Layer 2: VirtualRamPool 32 MiB Benchmark ===");
    println!(
        "Logical Capacity   : {} pages ({:.2} MiB / {} B)",
        stats.logical_pages,
        stats.logical_bytes as f64 / (1024.0 * 1024.0),
        stats.logical_bytes
    );
    println!(
        "Physical RAM Used  : {:.2} MiB ({} B, incl. slots + directory + dedup index)",
        stats.physical_ram_bytes as f64 / (1024.0 * 1024.0),
        stats.physical_ram_bytes
    );
    println!(
        "Capacity Multiplier: {:.3}x (target > 3.0x)",
        stats.capacity_multiplier
    );
    println!(
        "Page Breakdown     : Zero={}, CoW={} ({} frames), BDI={}, Raw={}, Spilled={}",
        stats.zero_pages,
        stats.cow_shared_pages,
        stats.unique_cow_frames,
        stats.bdi_compressed_pages,
        stats.raw_pages,
        stats.spilled_pages
    );
    println!(
        "Ingest Throughput  : {:.2} MiB/s ({:.2} ms)",
        pack_mb_s,
        pack_elapsed.as_secs_f64() * 1000.0
    );
    println!(
        "Pool read_u64 (500k random / 32 MiB): {:.2} ns/op ({:.2} ms total, checksum={:#x})",
        pool_ns_per_op,
        lookup_elapsed.as_secs_f64() * 1000.0,
        acc
    );
    println!(
        "BdiPage::read_u64 (500k random / 4 KiB): {:.2} ns/op ({:.2} ms total, checksum={:#x})",
        bdi_ns_per_op,
        bdi_elapsed.as_secs_f64() * 1000.0,
        acc_bdi
    );

    // Verify deterministic bit-exactness across ALL 8,192 pages in the 32 MiB pool
    for idx in 0..NUM_PAGES {
        generate_realistic_workload_page(idx, &mut page_buf);
        let decoded = pool.read_page(PageId(idx as u32)).unwrap();
        assert_eq!(decoded, page_buf, "roundtrip mismatch on page {idx}");
    }

    // Verify out-of-bounds guards return None / false cleanly
    assert!(pool.read_page(PageId(NUM_PAGES as u32)).is_none());
    assert!(pool.read_cache_line(PageId(0), 64).is_none());
    assert!(pool.read_u64(PageId(0), 4089).is_none());
    assert!(!pool.write_page(PageId(NUM_PAGES as u32), &page_buf));
}

#[test]
fn test_bdi_v2_mode6_zeromask8_16b_and_mode7_floatexpsplit_and_canary() {
    let mut page = [0u8; 4096];

    // Fill all 64 cache lines across Mode 6 (16 B) and all Mode 7 sub-modes (28, 36, 40, 48, 56 B):
    for line_idx in 0..64usize {
        let mut line = [0u8; 64];
        match line_idx % 8 {
            0 => {
                // Mode 6 (`ZeroMask8Delta1` = 16 B): 64-bit heap pointers interleaved with NULL (`0u64`)
                // within a 254-byte i8 span! Previously forced Raw64 (64 B); now 16 B (4.0x CR)!
                let base_ptr = 0x0000_7FF8_8040_2000u64 + (line_idx as u64) * 512;
                let words = [
                    0u64,
                    base_ptr,
                    base_ptr + 24,
                    0u64,
                    base_ptr + 254,
                    base_ptr + 120,
                    0u64,
                    base_ptr + 8,
                ];
                for k in 0..8 {
                    line[k * 8..(k + 1) * 8].copy_from_slice(&words[k].to_le_bytes());
                }
            }
            1 => {
                // Mode 6 boundary: single non-zero 64-bit pointer + 7 NULL words -> 16 B!
                let ptr = 0xFFFF_F801_2345_6780u64 + (line_idx as u64);
                line[40..48].copy_from_slice(&ptr.to_le_bytes());
            }
            2 => {
                // Mode 7 Sub-mode 0 (`ZeroMask8 + Base8Delta2` = 28 B): 64-bit pointers + NULL across +-32 KiB
                // (also covers exact span=255 boundary that exceeds Mode 6's 254 sentinel span!)
                let base_ptr = 0x0000_0210_5000_0000u64 + (line_idx as u64) * 4096;
                let words = [
                    base_ptr,
                    0u64,
                    base_ptr + 255,
                    base_ptr + 40_000,
                    0u64,
                    base_ptr + 65_535,
                    0u64,
                    base_ptr + 12_345,
                ];
                for k in 0..8 {
                    line[k * 8..(k + 1) * 8].copy_from_slice(&words[k].to_le_bytes());
                }
            }
            3 => {
                // Mode 7 Sub-mode 4 (`U32ConstHi16` = 36 B): 16 x u32 vocabulary/index span in [0x0042_0000 .. 0x0042_FFFF]
                for j in 0..16usize {
                    let val = 0x0042_0000u32 | (((j * 4099 + line_idx * 97) & 0xFFFF) as u32);
                    line[j * 4..(j + 1) * 4].copy_from_slice(&val.to_le_bytes());
                }
            }
            4 => {
                // Mode 7 Sub-mode 5 (`U32ConstLo16` / `BF16`-widened-to-`FP32` = 36 B): 16 x f32 with zero low 16 bits
                let mut rng = 0xBEEF_1234u64 ^ (line_idx as u64);
                for j in 0..16usize {
                    let bf16_bits = (splitmix64(&mut rng) as u16) | 0x0100;
                    let fp32_bits = (bf16_bits as u32) << 16;
                    line[j * 4..(j + 1) * 4].copy_from_slice(&fp32_bits.to_le_bytes());
                }
            }
            5 => {
                // Mode 7 Sub-mode 1 (`ZeroMask16 + Base4Delta2` = 40 B): u32 +-32Ki span crossing 16-bit boundary + zeros
                let anchor = 0x0080_FFF0u32;
                for j in 0..16usize {
                    let val = if j % 5 == 1 {
                        0u32
                    } else {
                        anchor.wrapping_add(((j as u32) * 3000) % 60_000)
                    };
                    line[j * 4..(j + 1) * 4].copy_from_slice(&val.to_le_bytes());
                }
            }
            6 => {
                // Mode 7 Sub-mode 2 (`Float16ExpSplit2b` = 48 B): 32 x BF16 activations in [-2.0, +2.0] + 0.0 + -0.0!
                let mut rng = 0x1122_3344_5566_7788u64 ^ (line_idx as u64);
                for m in 0..32usize {
                    let r = splitmix64(&mut rng);
                    let bf16: u16 = if m % 7 == 0 {
                        0x0000 // +0.0
                    } else if m % 13 == 0 {
                        0x8000 // -0.0 (must roundtrip sign bit losslessly!)
                    } else {
                        let sign = ((r >> 63) as u16) << 15;
                        let mag_hi = (0x3Eu16 + ((r as u16) % 3)) << 8; // 0x3E..=0x40 (span = 2)
                        let mant = ((r >> 16) & 0xFF) as u16;
                        sign | mag_hi | mant
                    };
                    line[m * 2..(m + 1) * 2].copy_from_slice(&bf16.to_le_bytes());
                }
            }
            _ => {
                // Mode 7 Sub-mode 3 (`Float16ExpSplit4b` = 56 B): 32 x FP16/BF16 spanning 15 mag_hi steps + zeros!
                let mut rng = 0x8877_6655_4433_2211u64 ^ (line_idx as u64);
                for m in 0..32usize {
                    let r = splitmix64(&mut rng);
                    let f16: u16 = if m % 6 == 0 {
                        0x0000
                    } else {
                        let sign = ((r >> 63) as u16) << 15;
                        let mag_hi = (0x34u16 + ((r as u16) % 15)) << 8; // 0x34..=0x42 (span = 14)
                        let mant = ((r >> 20) & 0xFF) as u16;
                        sign | mag_hi | mant
                    };
                    line[m * 2..(m + 1) * 2].copy_from_slice(&f16.to_le_bytes());
                }
            }
        }
        page[line_idx * 64..(line_idx + 1) * 64].copy_from_slice(&line);
    }

    // Exact expected compressed size:
    // per 8 lines: 16 + 16 + 28 + 36 + 36 + 40 + 48 + 56 = 276 B -> 8 * 276 = 2,208 B + 128 B dir = 2,336 B (vs 4,096 B raw!)
    let bdi = BdiPage::encode(&page).expect("Mode 6 + Mode 7 page must compress well under 4096 B");
    assert_eq!(bdi.compressed_bytes(), 128 + 8 * (16 + 16 + 28 + 36 + 36 + 40 + 48 + 56));

    for line_idx in 0..64usize {
        let expected_mode = match line_idx % 8 {
            0 | 1 => BdiLineMode::ZeroMask8Delta1,
            _ => BdiLineMode::FloatExpSplit,
        };
        assert_eq!(bdi.line_mode(line_idx), expected_mode, "line {line_idx}");
        assert_eq!(
            bdi.decode_cache_line(line_idx),
            page[line_idx * 64..(line_idx + 1) * 64],
            "decode_cache_line mismatch at line {line_idx}"
        );
    }
    assert_eq!(bdi.decode_full(), page);

    // Exhaustive aligned, unaligned, and line-straddling `read_u64` verification across all 4,089 offsets
    for byte_off in 0..=(4096 - 8) {
        let expected = u64::from_le_bytes(page[byte_off..byte_off + 8].try_into().unwrap());
        assert_eq!(bdi.read_u64(byte_off), expected, "offset {byte_off}");
    }

    // Constructive single-line O(1) isolation proof using out-of-bounds `word_offset` canary
    // across ALL 64 Mode 6 & Mode 7 lines, PLUS positive proof that reading a poisoned line panics!
    for keep_line in 0..64usize {
        let mut isolated = bdi.clone();
        isolated.poison_all_lines_except(keep_line);
        assert_eq!(
            &isolated.decode_cache_line(keep_line),
            &page[keep_line * 64..(keep_line + 1) * 64]
        );
        for in_line in 0..=56 {
            let off = keep_line * 64 + in_line;
            let expected = u64::from_le_bytes(page[off..off + 8].try_into().unwrap());
            assert_eq!(isolated.read_u64(off), expected);
        }
    }

    let mut poisoned = bdi.clone();
    poisoned.poison_all_lines_except(0);
    let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = poisoned.read_u64(64); // line 1 is poisoned -> must panic!
    }));
    assert!(panic_res.is_err(), "accessing poisoned BDI directory entry must panic");
}

#[test]
fn test_lazy_clock_interleaved_read_write_alloc_restore_causality_and_bdi_adversarial_fuzz() {
    // 1. Regression test for MSB CLOCK inversion:
    //    Interleave shared `&self` reads (`read_u64` / `read_cache_line`) with subsequent
    //    `alloc_page`, `write_page`, and `restore_spilled_page` calls, then verify `evict_coldest_pages`
    //    NEVER evicts freshly written/allocated/restored pages ahead of an old read-once page!
    let mk_page = |tag: u64| -> [u8; 4096] {
        let mut p = [0u8; 4096];
        for i in 0..512usize {
            let v = 0x0000_7FF0_0000_0000u64 + (tag << 20) + (i as u64) * 8;
            p[i * 8..(i + 1) * 8].copy_from_slice(&v.to_le_bytes());
        }
        p
    };

    let mut pool = VirtualRamPool::new();
    let p_cold = pool.alloc_page(&mk_page(1)); // untouched oldest
    let p_old_read = pool.alloc_page(&mk_page(2));
    let p_to_write = pool.alloc_page(&mk_page(3));
    let p_to_spill = pool.alloc_page(&mk_page(4));

    // Evict 1 coldest right now -> must be `p_cold`
    let ev0 = pool.evict_coldest_pages(1);
    assert_eq!(ev0[0].0, p_cold);

    // Read `p_old_read` via shared `&self` (`read_u64`)
    assert!(pool.read_u64(p_old_read, 0).is_some());
    assert!(pool.read_u64(p_to_spill, 0).is_some());

    // Now perform NEWER mutations AFTER `p_old_read` was read:
    // - `p_to_write` is overwritten
    // - `p_new_alloc` is newly allocated
    // - `p_cold` is fault-restored from swap!
    assert!(pool.write_page(p_to_write, &mk_page(30)));
    let p_new_alloc = pool.alloc_page(&mk_page(5));
    assert!(pool.restore_spilled_page(p_cold, &mk_page(1)));

    // At this point:
    // `(p_old_read, p_to_spill)` were read BEFORE `p_to_write` (written), `p_new_alloc` (allocated),
    // and `p_cold` (just restored from swap!).
    // Evicting 2 coldest MUST evict `p_old_read` and `p_to_spill` — NEVER `p_to_write`, `p_new_alloc`, or `p_cold`!
    let ev1 = pool.evict_coldest_pages(2);
    let ev1_ids: Vec<PageId> = ev1.iter().map(|(id, _)| *id).collect();
    assert_eq!(ev1_ids, vec![p_old_read, p_to_spill]);

    // Wave 2: surviving pages still retain exact relative order `p_to_write < p_new_alloc < p_cold`!
    // Touch `p_to_write` in the new epoch -> now `p_new_alloc` must be the coldest!
    assert!(pool.read_cache_line(p_to_write, 0).is_some());
    let ev2 = pool.evict_coldest_pages(1);
    assert_eq!(ev2[0].0, p_new_alloc);

    // 2. Adversarial boundary fuzzing across 4,096 64-byte cache lines for all BDI v2 modes 0..=7
    //    (specifically attacking -128 sentinel boundaries, u64::MAX/u32::MAX wraparound + 0, -0.0/subnormals/NaNs)
    let mut rng = 0xD1B5_4A32_D192_ED03u64;
    let mut scratch = [0u8; 64];
    for case in 0..4096usize {
        let mut line = [0u8; 64];
        match case % 6 {
            0 => {
                // Mode 6 -128/-127/+127/+128 boundary sweep around arbitrary 64-bit bases + NULLs
                let base = splitmix64(&mut rng);
                for k in 0..8usize {
                    let r = splitmix64(&mut rng);
                    let w = if (r & 3) == 0 {
                        0u64
                    } else {
                        let d = ((r >> 8) % 260) as i64 - 130; // spans -130..=+129 across -128 sentinel!
                        base.wrapping_add(d as u64)
                    };
                    line[k * 8..(k + 1) * 8].copy_from_slice(&w.to_le_bytes());
                }
            }
            1 => {
                // Mode 7 Sub 0 +-32768 boundary sweep + NULLs across u64::MAX wraparound
                let base = u64::MAX.wrapping_sub(splitmix64(&mut rng) & 0xFFFF);
                for k in 0..8usize {
                    let r = splitmix64(&mut rng);
                    let w = if (r & 3) == 0 {
                        0u64
                    } else {
                        let d = ((r >> 8) % 66_000) as i64 - 33_000;
                        base.wrapping_add(d as u64)
                    };
                    line[k * 8..(k + 1) * 8].copy_from_slice(&w.to_le_bytes());
                }
            }
            2 => {
                // Mode 7 Sub 1 u32::MAX wraparound + 0u32 across +-32768 boundaries
                let base32 = u32::MAX.wrapping_sub((splitmix64(&mut rng) as u32) & 0x7FFF);
                for j in 0..16usize {
                    let r = splitmix64(&mut rng);
                    let v = if (r & 3) == 0 {
                        0u32
                    } else {
                        let d = (((r >> 8) % 66_000) as i32) - 33_000;
                        base32.wrapping_add(d as u32)
                    };
                    line[j * 4..(j + 1) * 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            3 => {
                // Mode 7 Sub 2 & 3 adversarial FP16/BF16: +0.0, -0.0 (0x8000), +-subnormals (mh==0, lo!=0), NaNs (mh==0x7F)
                let base_mh = ((splitmix64(&mut rng) as u8) % 125) + 1;
                let max_span = if (case & 1) == 0 { 3u8 } else { 15u8 };
                for m in 0..32usize {
                    let r = splitmix64(&mut rng);
                    let sign = ((r >> 63) as u16) << 15;
                    let val16 = match r & 7 {
                        0 => 0x0000,
                        1 => 0x8000,
                        2 => sign | ((r as u16) & 0x00FF), // subnormal with mh == 0, arbitrary sign & mantissa!
                        _ => {
                            let mh = (base_mh.saturating_add(((r >> 8) as u8) % max_span)).min(127) as u16;
                            sign | (mh << 8) | ((r as u16) & 0x00FF)
                        }
                    };
                    line[m * 2..(m + 1) * 2].copy_from_slice(&val16.to_le_bytes());
                }
            }
            4 => {
                // Constant upper/lower 16-bit u32 edge cases (0x0000, 0x8000, 0xFFFF)
                let const16 = [0x0000u16, 0x8000, 0xFFFF, splitmix64(&mut rng) as u16][case & 3];
                let hi_const = (case & 4) == 0;
                for j in 0..16usize {
                    let var16 = splitmix64(&mut rng) as u16;
                    let u = if hi_const {
                        ((const16 as u32) << 16) | (var16 as u32)
                    } else {
                        ((var16 as u32) << 16) | (const16 as u32)
                    };
                    line[j * 4..(j + 1) * 4].copy_from_slice(&u.to_le_bytes());
                }
            }
            _ => {
                for k in 0..8usize {
                    line[k * 8..(k + 1) * 8].copy_from_slice(&splitmix64(&mut rng).to_le_bytes());
                }
            }
        }

        let (mode, plen) = crate::bdi::encode_line_into(&line, &mut scratch);
        assert_eq!(plen & 3, 0);
        let decoded = crate::bdi::decode_line_from_slice(&scratch[..plen], mode as u8, 0);
        assert_eq!(decoded, line, "fuzz decode_line mismatch on case {case} ({mode:?})");
        for w_idx in 0..8usize {
            let expected_w = u64::from_le_bytes(line[w_idx * 8..(w_idx + 1) * 8].try_into().unwrap());
            let got_w = crate::bdi::read_line_u64_from_slice(&scratch[..plen], mode as u8, 0, w_idx);
            assert_eq!(got_w, expected_w, "fuzz read_u64 mismatch on case {case} word {w_idx} ({mode:?})");
        }
    }
}
