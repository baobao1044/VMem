// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

pub mod classifier;
pub mod learned_index;
pub mod superblock;

pub use classifier::{MidasClassifier, StreamTemp};
pub use learned_index::{LearnedIndex, LearnedSegment};
pub use superblock::{
    read_exact_at, FileManifestEntry, StoreStats, StoredChunkMeta, SuperblockFileReader,
    SuperblockStore, SuperblockStreamWriter, SUPERBLOCK_SIZE,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn test_sha256_stub(seed: u32) -> [u8; 32] {
        let mut out = [0u8; 32];
        let mut x = seed as u64 ^ 0x9e37_79b9_7f4a_7c15;
        for chunk in out.chunks_exact_mut(8) {
            x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9).wrapping_add(1);
            x ^= x >> 31;
            chunk.copy_from_slice(&x.to_le_bytes());
        }
        out
    }

    #[test]
    fn test_midas_classifier_hot_cold_isolation() {
        let mut clf = MidasClassifier::new();

        // 1. Metadata always isolates into HotMetadata (0)
        for t in 0..10u64 {
            let s = clf.record_and_classify(0xDEAD_0001 + (t % 3), t * 2, true);
            assert_eq!(s, StreamTemp::HotMetadata);
        }

        // 2. Write-once archive blocks land in ColdArchive (3)
        let mut cold_count = 0usize;
        for i in 0..500u64 {
            let s = clf.record_and_classify(0xC01D_0000 + i, 100 + i, false);
            if s == StreamTemp::ColdArchive {
                cold_count += 1;
            }
        }
        assert_eq!(cold_count, 500, "write-once blocks must isolate to ColdArchive");

        // 3. Frequently invalidated non-metadata keys promote to WarmMutable / HotMetadata
        let mut warm_or_hot = 0usize;
        for round in 0..12u64 {
            for k in 0..8u64 {
                let tick = 1000 + round * 10 + k;
                let s = clf.record_and_classify(0xABCD_0000 + k, tick, false);
                if round >= 2 && (s == StreamTemp::WarmMutable || s == StreamTemp::HotMetadata) {
                    warm_or_hot += 1;
                }
            }
        }
        assert_eq!(
            warm_or_hot,
            10 * 8,
            "frequently updated keys must isolate into WarmMutable/HotMetadata"
        );

        // 4. Rarely updated keys (large interval) stay CoolData or ColdArchive
        let s_first = clf.record_and_classify(0x5555_0001, 100, false);
        assert_eq!(s_first, StreamTemp::ColdArchive);
        let s_later = clf.record_and_classify(0x5555_0001, 100_000, false);
        assert!(
            s_later == StreamTemp::ColdArchive || s_later == StreamTemp::CoolData,
            "rarely updated key must not pollute hot/warm streams, got {s_later:?}"
        );

        let mat = clf.transition_matrix();
        let row_sum: f64 = mat[StreamTemp::WarmMutable as usize].iter().sum();
        assert!(row_sum > 0.99, "Markov transition row should sum to ~1.0");
        println!(
            "[MidasClassifier] stream_counts={:?}, cold_isolated={}/500, hot_warm_isolated={}/80",
            clf.stream_counts(),
            cold_count,
            warm_or_hot
        );
    }

    #[test]
    fn test_learned_index_50k_exact_and_compact() {
        // Case A: 50,000 dense entries with piecewise-linear offsets + small jitter
        let mut entries = Vec::with_capacity(50_000);
        let mut offset: u64 = 64;
        for id in 0..50_000u32 {
            // Segment slope changes every 10,000 entries + small jitter in [-12, +12]
            let stride = match id / 10_000 {
                0 => 4096u64,
                1 => 8192u64,
                2 => 2048u64,
                3 => 16384u64,
                _ => 4096u64,
            };
            let jitter = ((id % 7) as i64 - 3) * 4;
            let val = (offset as i64 + jitter).max(0) as u64;
            entries.push((id, val));
            offset += stride;
        }

        let idx = LearnedIndex::build(&entries, 32);
        for &(id, expected_off) in &entries {
            assert_eq!(
                idx.lookup(id),
                Some(expected_off),
                "exact lookup failed for id={id}"
            );
        }
        assert_eq!(idx.lookup(50_000), None);
        assert_eq!(idx.lookup(u32::MAX), None);

        let mem = idx.memory_bytes();
        let raw = idx.raw_table_bytes();
        let ratio = raw as f64 / mem as f64;
        assert!(
            ratio >= 5.0,
            "expected >=5x memory savings on 50k entries, got {ratio:.2}x (mem={mem}, raw={raw})"
        );
        println!(
            "[LearnedIndex 50k jittered] segments={}, mem_bytes={}, raw_bytes={}, savings_ratio={:.2}x",
            idx.segment_count(),
            mem,
            raw,
            ratio
        );

        // Case B: 50,000 exact linear entries (e.g. uniform 4 KB pages)
        let exact_entries: Vec<(u32, u64)> = (0..50_000u32)
            .map(|id| (id, 64 + (id as u64) * 4096))
            .collect();
        let exact_idx = LearnedIndex::build(&exact_entries, 0);
        for &(id, expected_off) in &exact_entries {
            assert_eq!(exact_idx.lookup(id), Some(expected_off));
        }
        let exact_ratio = exact_idx.raw_table_bytes() as f64 / exact_idx.memory_bytes() as f64;
        println!(
            "[LearnedIndex 50k exact] segments={}, mem_bytes={}, raw_bytes={}, savings_ratio={:.2}x",
            exact_idx.segment_count(),
            exact_idx.memory_bytes(),
            exact_idx.raw_table_bytes(),
            exact_ratio
        );
        assert!(exact_ratio > 100.0);

        // Case C: Sparse non-contiguous IDs fallback
        let sparse: Vec<(u32, u64)> = (0..500u32)
            .map(|i| (i * 137 + 5, (i as u64) * 512 + 128))
            .collect();
        let sparse_idx = LearnedIndex::build(&sparse, 16);
        for &(id, expected_off) in &sparse {
            assert_eq!(sparse_idx.lookup(id), Some(expected_off));
        }
        assert_eq!(sparse_idx.lookup(6), None);
    }

    #[test]
    fn test_2000_small_files_roundtrip() {
        let mut store = SuperblockStore::new();
        let mut clf = MidasClassifier::new();

        let mut expected_files: Vec<(String, Vec<u8>)> = Vec::with_capacity(2000);
        for i in 0..2000u32 {
            let len = 64 + ((i as usize * 37) % 384);
            let mut data = Vec::with_capacity(len);
            for j in 0..len {
                data.push(((i.wrapping_mul(31) + j as u32) & 0xFF) as u8);
            }
            let is_meta = i % 10 == 0;
            let stream = clf.record_and_classify(i as u64, i as u64, is_meta);
            let meta = StoredChunkMeta {
                chunk_id: i,
                sha256: test_sha256_stub(i),
                kind_tag: if is_meta { 1 } else { 0 },
                base_id: 0,
                original_len: len as u32,
                payload_len: len as u32,
                stream,
            };
            let off = store.put_chunk(meta, &data);
            assert!(off >= 16);

            let rel = format!("dir_{}/file_{:04}.bin", i % 20, i);
            store.add_file_entry(FileManifestEntry {
                relative_path: rel.clone(),
                size: len as u64,
                chunk_ids: vec![i],
            });
            expected_files.push((rel, data));
        }

        let container_bytes = store.finalize_to_bytes();
        let write_stats = store.stats();
        assert_eq!(write_stats.superblocks_written, 2); // 1 HotMetadata + 1 ColdArchive
        assert_eq!(container_bytes.len() as u64, write_stats.container_bytes);

        // Verify roundtrip via load_from_bytes
        let loaded = SuperblockStore::load_from_bytes(&container_bytes)
            .expect("load_from_bytes must succeed on valid container");
        assert_eq!(loaded.files().len(), 2000);

        for (i, (rel, expected_data)) in expected_files.iter().enumerate() {
            let entry = &loaded.files()[i];
            assert_eq!(&entry.relative_path, rel);
            assert_eq!(entry.size, expected_data.len() as u64);
            assert_eq!(entry.chunk_ids, vec![i as u32]);

            let (meta, payload) = loaded
                .get_chunk(i as u32)
                .expect("chunk must exist in loaded store");
            assert_eq!(meta.chunk_id, i as u32);
            assert_eq!(meta.sha256, test_sha256_stub(i as u32));
            assert_eq!(payload, expected_data.as_slice());
        }

        // Verify save_to_file + load_from_file roundtrip
        let tmp_path = std::env::temp_dir().join("midas_store_2000_files_test.flsh");
        let written = store.save_to_file(&tmp_path).expect("save_to_file");
        assert_eq!(written, container_bytes.len() as u64);
        let loaded_file = SuperblockStore::load_from_file(&tmp_path).expect("load_from_file");
        assert_eq!(loaded_file.files().len(), 2000);
        let _ = std::fs::remove_file(&tmp_path);

        println!(
            "[SuperblockStore 2000 files] superblocks={}, stream_sbs={:?}, payload_bytes={}, container_bytes={}, learned_idx={}B, raw_idx={}B",
            write_stats.superblocks_written,
            write_stats.stream_superblocks,
            write_stats.payload_bytes,
            write_stats.container_bytes,
            write_stats.learned_index_bytes,
            write_stats.raw_index_bytes
        );
    }

    #[test]
    fn test_tampered_footer_checksum_detection() {
        let mut store = SuperblockStore::new();
        for i in 0..16u32 {
            let payload = vec![(i & 0xFF) as u8; 1024];
            let meta = StoredChunkMeta {
                chunk_id: i,
                sha256: test_sha256_stub(i),
                kind_tag: 0,
                base_id: 0,
                original_len: 1024,
                payload_len: 1024,
                stream: StreamTemp::ColdArchive,
            };
            store.put_chunk(meta, &payload);
            store.add_file_entry(FileManifestEntry {
                relative_path: format!("f_{i}.dat"),
                size: 1024,
                chunk_ids: vec![i],
            });
        }

        let valid = store.finalize_to_bytes();
        assert!(SuperblockStore::load_from_bytes(&valid).is_ok());

        // 1. Tamper footer checksum (bytes [len - 16 .. len - 8])
        let mut bad_csum = valid.clone();
        let csum_idx = bad_csum.len() - 12;
        bad_csum[csum_idx] ^= 0x01;
        let err = SuperblockStore::load_from_bytes(&bad_csum).unwrap_err();
        assert!(err.contains("checksum mismatch"), "unexpected err: {err}");

        // 2. Tamper payload byte inside superblock
        let mut bad_payload = valid.clone();
        bad_payload[32] ^= 0xFF;
        let err = SuperblockStore::load_from_bytes(&bad_payload).unwrap_err();
        assert!(err.contains("checksum mismatch"), "unexpected err: {err}");

        // 3. Tamper trailing footer magic
        let mut bad_magic = valid.clone();
        let last = bad_magic.len() - 1;
        bad_magic[last] ^= 0x42;
        let err = SuperblockStore::load_from_bytes(&bad_magic).unwrap_err();
        assert!(err.contains("footer magic"), "unexpected err: {err}");

        // 4. Truncated container
        let err = SuperblockStore::load_from_bytes(&valid[..valid.len() - 10]).unwrap_err();
        assert!(!err.is_empty());
    }

    #[test]
    fn test_open_and_resave_preserves_all_superblocks_and_supports_append() {
        let mut store = SuperblockStore::new();
        let p0 = vec![0xA5u8; 4096];
        store.put_chunk(
            StoredChunkMeta {
                chunk_id: 0,
                sha256: test_sha256_stub(0),
                kind_tag: 0,
                base_id: 0,
                original_len: 4096,
                payload_len: 4096,
                stream: StreamTemp::WarmMutable,
            },
            &p0,
        );
        store.add_file_entry(FileManifestEntry {
            relative_path: "alpha.bin".to_string(),
            size: 4096,
            chunk_ids: vec![0],
        });

        let orig_bytes = store.finalize_to_bytes();
        assert!(
            orig_bytes.len() > 2 * 1024 * 1024,
            "expected >= 2 MiB superblock container, got {}",
            orig_bytes.len()
        );

        // 1. Open valid container -> immediately re-save -> reload & verify 100% payload preservation!
        let mut reopened = SuperblockStore::load_from_bytes(&orig_bytes).unwrap();
        let resaved_bytes = reopened.finalize_to_bytes();
        assert_eq!(resaved_bytes.len(), orig_bytes.len());
        let reloaded = SuperblockStore::load_from_bytes(&resaved_bytes).unwrap();
        let (m0, s0) = reloaded.get_chunk(0).expect("chunk 0 must survive resave");
        assert_eq!(m0.original_len, 4096);
        assert_eq!(s0, p0.as_slice());
        assert_eq!(reloaded.files().len(), 1);

        // 2. Append a new chunk onto an opened store -> verify immediate get_chunk & re-save + reload!
        let mut editable = SuperblockStore::load_from_bytes(&resaved_bytes).unwrap();
        let p1 = vec![0x5Au8; 2048];
        editable.put_chunk(
            StoredChunkMeta {
                chunk_id: 1,
                sha256: test_sha256_stub(1),
                kind_tag: 0,
                base_id: 0,
                original_len: 2048,
                payload_len: 2048,
                stream: StreamTemp::HotMetadata,
            },
            &p1,
        );
        editable.add_file_entry(FileManifestEntry {
            relative_path: "beta.bin".to_string(),
            size: 2048,
            chunk_ids: vec![1],
        });
        assert_eq!(editable.get_chunk(0).unwrap().1, p0.as_slice());
        assert_eq!(editable.get_chunk(1).unwrap().1, p1.as_slice());

        let merged_bytes = editable.finalize_to_bytes();
        let merged_loaded = SuperblockStore::load_from_bytes(&merged_bytes).unwrap();
        assert_eq!(merged_loaded.get_chunk(0).unwrap().1, p0.as_slice());
        assert_eq!(merged_loaded.get_chunk(1).unwrap().1, p1.as_slice());
        assert_eq!(merged_loaded.files().len(), 2);
    }

    #[test]
    fn test_learned_index_serialization_and_corrupt_rejection() {
        let mut entries = Vec::with_capacity(4000);
        let mut off = 16u64;
        for id in 0..4000u32 {
            let cid = if id < 3990 { id } else { id * 17 + 100_000 };
            entries.push((cid, off));
            off += 4096 + ((id % 5) as u64) * 7;
        }
        let idx = LearnedIndex::build(&entries, 64);
        let bytes = idx.to_bytes();
        assert_eq!(bytes.len(), idx.serialized_bytes());

        let restored = LearnedIndex::from_bytes(&bytes).expect("LearnedIndex::from_bytes");
        assert_eq!(restored.segment_count(), idx.segment_count());
        assert_eq!(restored.entry_count(), idx.entry_count());
        for &(cid, expected) in &entries {
            assert_eq!(restored.lookup(cid), Some(expected));
        }
        assert_eq!(restored.lookup(3995), None);

        // Corrupt magic and truncated payload must fail cleanly
        let mut bad = bytes.clone();
        bad[0] ^= 0xFF;
        assert!(LearnedIndex::from_bytes(&bad).is_err());
        assert!(LearnedIndex::from_bytes(&bytes[..bytes.len() - 3]).is_err());

        // Extreme error_bound > i32::MAX as u32 and duplicate IDs must not wrap i32 residuals or fail deserialization!
        let extreme_entries = [
            (0u32, 0u64),
            (1, 3_000_000_000),
            (1, 3_200_000_000),
            (2, 0),
            (3, 0),
            (4, 0),
            (5, 0),
        ];
        let ext_idx = LearnedIndex::build(&extreme_entries, u32::MAX);
        assert_eq!(ext_idx.lookup(1), Some(3_200_000_000));
        let ext_restored = LearnedIndex::from_bytes(&ext_idx.to_bytes()).expect("from_bytes with dup/u32::MAX");
        assert_eq!(ext_restored.lookup(1), Some(3_200_000_000));
    }

    #[test]
    fn test_streaming_writer_ioring_and_o1_mount_positioned_file_reader() {
        let tmp_dir = std::env::temp_dir();
        let pid = std::process::id();
        let stream_path = tmp_dir.join(format!("midas_v5_stream_{pid}.fls"));
        let empty_path = tmp_dir.join(format!("midas_v5_empty_{pid}.fls"));

        // 1. Empty container roundtrip through StreamWriter -> FileReader & SuperblockStore
        {
            let empty_writer = SuperblockStreamWriter::create(&empty_path).unwrap();
            let (empty_len, empty_stats) = empty_writer.finish().unwrap();
            assert_eq!(empty_stats.superblocks_written, 0);
            assert!(empty_len > 64);
            let empty_reader = SuperblockFileReader::open(&empty_path).unwrap();
            assert_eq!(empty_reader.chunk_count(), 0);
            assert_eq!(empty_reader.read_chunk(0).unwrap(), None);
            assert!(empty_reader.read_manifest().unwrap().is_empty());
            let empty_loaded = SuperblockStore::load_from_file(&empty_path).unwrap();
            assert!(empty_loaded.files().is_empty());
            let _ = std::fs::remove_file(&empty_path);
        }

        // 2. Multi-superblock multi-stream write (> 10 MiB across 4 streams) verifying <= 16 MiB ring RAM
        //    AND bit-for-bit container equivalence with in-memory SuperblockStore!
        let mut writer = SuperblockStreamWriter::create(&stream_path).unwrap();
        let backend = writer.io_backend_name();
        let mut mem_store = SuperblockStore::new();

        let num_chunks = 2600u32; // 2600 * 4096 B = ~10.65 MiB -> 6+ superblocks flushed across streams
        for cid in 0..num_chunks {
            let stream = match cid % 8 {
                0 => StreamTemp::HotMetadata,
                1 => StreamTemp::WarmMutable,
                2 => StreamTemp::CoolData,
                _ => StreamTemp::ColdArchive,
            };
            let mut payload = vec![0u8; 4096];
            for (k, slot) in payload.chunks_exact_mut(4).enumerate() {
                let v = cid.wrapping_mul(0x9E37_79B9).wrapping_add(k as u32);
                slot.copy_from_slice(&v.to_le_bytes());
            }
            let meta = StoredChunkMeta {
                chunk_id: cid,
                sha256: test_sha256_stub(cid),
                kind_tag: (cid % 4) as u8,
                base_id: cid / 2,
                original_len: 4096,
                payload_len: 4096,
                stream,
            };
            let off_w = writer.put_chunk(meta.clone(), &payload).unwrap();
            let off_m = mem_store.put_chunk(meta, &payload);
            assert_eq!(off_w, off_m);
            assert!(
                writer.buffered_superblock_ram_bytes() <= 16 * 1024 * 1024,
                "writer superblock ring exceeded 16 MiB: {}",
                writer.buffered_superblock_ram_bytes()
            );
        }
        writer.add_file_entry(FileManifestEntry {
            relative_path: "swap_bundle.bin".to_string(),
            size: (num_chunks as u64) * 4096,
            chunk_ids: (0..num_chunks).collect(),
        });
        mem_store.add_file_entry(FileManifestEntry {
            relative_path: "swap_bundle.bin".to_string(),
            size: (num_chunks as u64) * 4096,
            chunk_ids: (0..num_chunks).collect(),
        });

        let (written_bytes, stream_stats) = writer.finish().unwrap();
        let expected_container = mem_store.finalize_to_bytes();
        assert_eq!(written_bytes, expected_container.len() as u64);
        assert_eq!(stream_stats, mem_store.stats());

        let disk_bytes = std::fs::read(&stream_path).unwrap();
        assert_eq!(
            disk_bytes, expected_container,
            "SuperblockStreamWriter ({backend}) output diverged from SuperblockStore!"
        );

        // 3. O(M) < 1 ms Positioned-I/O SuperblockFileReader mount & 4 KiB point lookups!
        let t_mount = std::time::Instant::now();
        let reader = SuperblockFileReader::open(&stream_path).expect("SuperblockFileReader::open");
        let mount_us = t_mount.elapsed().as_secs_f64() * 1e6;
        let mount_ram = reader.mount_ram_bytes();
        println!(
            "[SuperblockFileReader] backend={backend}, container={:.2} MiB, mount_time={:.1} us, mount_ram={} B (LearnedIndex segments={})",
            written_bytes as f64 / (1024.0 * 1024.0),
            mount_us,
            mount_ram,
            reader.learned_index().segment_count()
        );
        assert!(
            mount_ram < 64 * 1024,
            "expected compact O(M) mount RAM << container size, got {mount_ram} B"
        );
        assert_eq!(reader.chunk_count(), num_chunks as usize);
        assert_eq!(reader.read_chunk(num_chunks + 99).unwrap(), None);

        // Spot-check random 4 KiB chunks via positioned read
        for &probe_cid in &[0u32, 1, 7, 137, 1024, 2048, num_chunks - 1] {
            let (meta, payload) = reader
                .read_chunk(probe_cid)
                .unwrap()
                .expect("chunk must exist");
            assert_eq!(meta.chunk_id, probe_cid);
            assert_eq!(meta.sha256, test_sha256_stub(probe_cid));
            let (_, expected_slice) = mem_store.get_chunk(probe_cid).unwrap();
            assert_eq!(payload.as_slice(), expected_slice);
        }

        // 4. Flip 1 bit inside chunk 1024's payload on disk -> positioned read of chunk 1024 MUST detect checksum mismatch,
        //    while untouched chunk 0 continues to read cleanly!
        let c1024_off = reader.lookup_offset(1024).unwrap() as usize;
        drop(reader);
        let mut tampered = disk_bytes;
        tampered[c1024_off + 19] ^= 0x80;
        std::fs::write(&stream_path, &tampered).unwrap();

        let tampered_reader = SuperblockFileReader::open(&stream_path).unwrap();
        assert!(tampered_reader.read_chunk(0).unwrap().is_some());
        let err = tampered_reader.read_chunk(1024).unwrap_err();
        assert!(
            err.contains("checksum mismatch"),
            "expected per-chunk checksum mismatch, got: {err}"
        );
        drop(tampered_reader);

        let _ = std::fs::remove_file(&stream_path);

        // 5. Test unbuffered Direct-DMA (`create_unbuffered`), duplicate chunk_id overwrite in StreamWriter,
        //    oversized > 2 MiB spanned chunk mixed with 2 MiB IoRing writes, early drop safety,
        //    and unfinalized `SuperblockStore::lookup_chunk_offset`!
        let direct_path = tmp_dir.join(format!("midas_v5_direct_{pid}.fls"));
        let drop_path = tmp_dir.join(format!("midas_v5_early_drop_{pid}.fls"));
        {
            let mut drop_w = SuperblockStreamWriter::create_unbuffered(&drop_path).unwrap();
            let p4k = vec![0x77u8; 4096];
            for cid in 0..600u32 {
                drop_w
                    .put_chunk(
                        StoredChunkMeta {
                            chunk_id: cid,
                            sha256: test_sha256_stub(cid),
                            kind_tag: 0,
                            base_id: 0,
                            original_len: 4096,
                            payload_len: 4096,
                            stream: StreamTemp::ColdArchive,
                        },
                        &p4k,
                    )
                    .unwrap();
            }
            // Drop `drop_w` without calling `finish()` while 2 MiB IoRing DMA is in flight!
        }
        let _ = std::fs::remove_file(&drop_path);

        {
            let mut dw = SuperblockStreamWriter::create_unbuffered(&direct_path).unwrap();
            let d_backend = dw.io_backend_name();
            println!(
                "[SuperblockStreamWriter Direct] backend={d_backend}, unbuffered_direct={}",
                dw.is_unbuffered_direct()
            );
            let mut ms = SuperblockStore::new();

            // Write chunk 0 (v1), overwrite chunk 0 (v2), write an oversized 2.5 MiB chunk 1, and 520 x 4KB chunks!
            let v1 = vec![0x11u8; 4096];
            let v2 = vec![0x22u8; 4096];
            let m0_v1 = StoredChunkMeta {
                chunk_id: 0,
                sha256: test_sha256_stub(100),
                kind_tag: 0,
                base_id: 0,
                original_len: 4096,
                payload_len: 4096,
                stream: StreamTemp::WarmMutable,
            };
            let m0_v2 = StoredChunkMeta {
                chunk_id: 0,
                sha256: test_sha256_stub(200),
                kind_tag: 0,
                base_id: 0,
                original_len: 4096,
                payload_len: 4096,
                stream: StreamTemp::WarmMutable,
            };
            dw.put_chunk(m0_v1.clone(), &v1).unwrap();
            ms.put_chunk(m0_v1, &v1);
            let off_v2 = dw.put_chunk(m0_v2.clone(), &v2).unwrap();
            let off_v2_m = ms.put_chunk(m0_v2, &v2);
            assert_eq!(off_v2, off_v2_m);
            // Unfinalized `lookup_chunk_offset` must reflect latest pending overwrite!
            assert_eq!(ms.lookup_chunk_offset(0), Some(off_v2_m));

            let big_payload = vec![0xCCu8; 2 * 1024 * 1024 + 512 * 1024];
            let m_big = StoredChunkMeta {
                chunk_id: 1,
                sha256: test_sha256_stub(1),
                kind_tag: 0,
                base_id: 0,
                original_len: big_payload.len() as u32,
                payload_len: big_payload.len() as u32,
                stream: StreamTemp::ColdArchive,
            };
            dw.put_chunk(m_big.clone(), &big_payload).unwrap();
            ms.put_chunk(m_big, &big_payload);

            for cid in 2..530u32 {
                let p = vec![(cid & 0xFF) as u8; 4096];
                let m = StoredChunkMeta {
                    chunk_id: cid,
                    sha256: test_sha256_stub(cid),
                    kind_tag: 0,
                    base_id: 0,
                    original_len: 4096,
                    payload_len: 4096,
                    stream: StreamTemp::ColdArchive,
                };
                dw.put_chunk(m.clone(), &p).unwrap();
                ms.put_chunk(m, &p);
                assert!(dw.buffered_superblock_ram_bytes() <= 16 * 1024 * 1024);
            }

            let (d_len, _) = dw.finish().unwrap();
            let m_bytes = ms.finalize_to_bytes();
            assert_eq!(d_len, m_bytes.len() as u64);
            assert_eq!(std::fs::read(&direct_path).unwrap(), m_bytes);

            let dr = SuperblockFileReader::open(&direct_path).expect("open direct_path");
            assert_eq!(dr.read_chunk(0).unwrap().unwrap().1, v2);
            assert_eq!(dr.read_chunk(1).unwrap().unwrap().1.len(), big_payload.len());
            let dl = SuperblockStore::load_from_file(&direct_path).expect("load direct_path");
            assert_eq!(dl.get_chunk(0).unwrap().1, v2.as_slice());
            drop(dr);
            let _ = std::fs::remove_file(&direct_path);
        }
    }
}
