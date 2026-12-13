use std::fs;
use std::path::PathBuf;

use flashstream_engine::{hash_directory_sha256, pack_dir, sync_dir, unpack_container};

struct CleanDir(PathBuf);

impl Drop for CleanDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn pseudo_random(len: usize, mut seed: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let b = z.to_le_bytes();
        let take = (len - out.len()).min(8);
        out.extend_from_slice(&b[..take]);
    }
    out
}

#[test]
fn test_pack_unpack_sha256_roundtrip_mixed_tree() {
    let base = std::env::temp_dir().join("flashstream_test_pack_unpack");
    let _guard = CleanDir(base.clone());
    let _ = fs::remove_dir_all(&base);

    let src = base.join("src");
    let out = base.join("out");
    let fls = base.join("archive.fls");
    fs::create_dir_all(src.join("nested/deep")).unwrap();

    // 1. Empty file
    fs::write(src.join("empty.txt"), b"").unwrap();
    // 2. Duplicate structured files (exact dedup)
    let json = br#"{"service":"flashstream","mode":"fdp","streams":4}"#.repeat(200);
    fs::write(src.join("config_a.json"), &json).unwrap();
    fs::write(src.join("nested/config_b.json"), &json).unwrap();
    // 3. Similar structured file (Odess delta candidate)
    let mut json_mod = json.clone();
    json_mod[15..25].copy_from_slice(b"SIMILAR_V2");
    fs::write(src.join("nested/deep/config_v2.json"), &json_mod).unwrap();
    // 4. Incompressible CSPRNG blob (EntropyGate bypass)
    let bin_blob = pseudo_random(128 * 1024 + 333, 0xDEAD_BEEF);
    fs::write(src.join("nested/blob.bin"), &bin_blob).unwrap();

    let pack_rep = pack_dir(&src, &fls).expect("pack_dir");
    assert_eq!(pack_rep.files_packed, 5);
    assert!(pack_rep.dedup_saved_bytes > 0);
    assert!(pack_rep.entropy_bypassed_chunks > 0);

    let unpack_rep = unpack_container(&fls, &out).expect("unpack_container");
    assert_eq!(unpack_rep.files_restored, 5);

    let src_hashes = hash_directory_sha256(&src).unwrap();
    let out_hashes = hash_directory_sha256(&out).unwrap();
    assert_eq!(src_hashes, out_hashes);
}

#[test]
fn test_sync_unpack_sha256_roundtrip_with_header_shift_and_rename() {
    let base = std::env::temp_dir().join("flashstream_test_sync");
    let _guard = CleanDir(base.clone());
    let _ = fs::remove_dir_all(&base);

    let v1 = base.join("v1");
    let v2 = base.join("v2");
    let out_v2 = base.join("out_v2");
    let v1_fls = base.join("v1.fls");
    let v2_fls = base.join("v2.fls");

    fs::create_dir_all(v1.join("sub")).unwrap();
    fs::create_dir_all(v2.join("sub")).unwrap();

    let unchanged = b"unchanged_block_line_0123456789abcdef\n".repeat(1500);
    let mut shifted = b"// 29-byte header insertion!\n".to_vec();
    shifted.extend_from_slice(&unchanged);

    // v1 files
    fs::write(v1.join("keep.txt"), &unchanged).unwrap();
    fs::write(v1.join("sub/shift_me.rs"), &unchanged).unwrap();
    fs::write(v1.join("rename_old.txt"), &unchanged).unwrap();
    fs::write(v1.join("deleted.txt"), b"to be deleted in v2").unwrap();

    // v2 files
    fs::write(v2.join("keep.txt"), &unchanged).unwrap();
    fs::write(v2.join("sub/shift_me.rs"), &shifted).unwrap();
    fs::write(v2.join("rename_new.txt"), &unchanged).unwrap();
    fs::write(v2.join("added.json"), br#"{"added":true}"#).unwrap();

    pack_dir(&v1, &v1_fls).expect("pack v1");
    let sync_rep = sync_dir(&v2, &v1_fls, &v2_fls).expect("sync v2");
    assert!(sync_rep.reused_chunks > 0, "expected CDC reuse across v1->v2");
    assert!(
        sync_rep.wire_bytes_transferred < sync_rep.total_logical_bytes,
        "wire bytes ({}) must be < logical bytes ({})",
        sync_rep.wire_bytes_transferred,
        sync_rep.total_logical_bytes
    );

    unpack_container(&v2_fls, &out_v2).expect("unpack v2");
    let v2_hashes = hash_directory_sha256(&v2).unwrap();
    let out_hashes = hash_directory_sha256(&out_v2).unwrap();
    assert_eq!(v2_hashes, out_hashes);
}

#[test]
fn test_structured_source_roundtrip() {
    let base = std::env::temp_dir().join("flashstream_test_struct");
    let _guard = CleanDir(base.clone());
    let _ = fs::remove_dir_all(&base);
    let src = base.join("src");
    let out = base.join("out");
    let fls = base.join("s.fls");
    fs::create_dir_all(&src).unwrap();

    for i in 0..50usize {
        let mut s = String::new();
        let module = i % 24;
        s.push_str(&format!("{{\n  \"service\": \"flashstream-node-{module:02}\",\n  \"file_id\": {i},\n  \"telemetry\": [\n"));
        let mut line = 0usize;
        while s.len() < 4096 + ((i * 97) % 8192) {
            s.push_str(&format!("    {{\"seq\": {line}, \"stream\": \"HotMetadata\", \"waf\": 1.0{}, \"ok\": true}},\n", (i + line) % 9));
            line += 1;
        }
        s.push_str("  ]\n}\n");
        s.truncate(4096 + ((i * 97) % 8192));
        fs::write(src.join(format!("config_{i:04}.json")), s.as_bytes()).unwrap();
    }

    pack_dir(&src, &fls).expect("pack");
    unpack_container(&fls, &out).expect("unpack");
}

#[test]
fn test_large_file_streaming_cdc_carryover_and_unpack_tamper_detection() {
    let base = std::env::temp_dir().join(format!("flashstream_test_large_stream_{}", std::process::id()));
    let _guard = CleanDir(base.clone());
    let _ = fs::remove_dir_all(&base);

    let src_v1 = base.join("v1");
    let src_v2 = base.join("v2");
    let out_v1 = base.join("out_v1");
    let out_v2 = base.join("out_v2");
    let fls_v1 = base.join("v1.fls");
    let fls_v2 = base.join("v2.fls");
    fs::create_dir_all(&src_v1).unwrap();
    fs::create_dir_all(&src_v2).unwrap();

    // Build a > 9.5 MiB mixed-content single file (exercises multi-window > 4 MiB streaming CDC carry-over!)
    let mut large_v1 = Vec::with_capacity(9_800_000);
    large_v1.extend_from_slice(&b"fn streaming_header_block_v1() { return 42; }\n".repeat(30_000));
    large_v1.extend_from_slice(&pseudo_random(3_200_000, 0xCAFE_1234));
    large_v1.extend_from_slice(&b"{\"cold_archive_rans4\":true,\"tier\":4,\"ok\":1}\n".repeat(75_000));
    fs::write(src_v1.join("giant_stream.dat"), &large_v1).unwrap();
    fs::write(src_v1.join("small_meta.toml"), b"version = 5\niouring = true\n").unwrap();

    let pack_rep = pack_dir(&src_v1, &fls_v1).expect("streaming pack_dir on >9.5MB file");
    assert_eq!(pack_rep.files_packed, 2);
    assert_eq!(pack_rep.total_logical_bytes, (large_v1.len() + 27) as u64);

    let unpack_rep = unpack_container(&fls_v1, &out_v1).expect("streaming unpack_container");
    assert_eq!(unpack_rep.files_restored, 2);
    assert_eq!(unpack_rep.chunks_verified, pack_rep.unique_chunks);
    assert_eq!(
        hash_directory_sha256(&src_v1).unwrap(),
        hash_directory_sha256(&out_v1).unwrap()
    );

    // Build v2 by inserting 19 bytes at the front of the >9.5 MiB file -> streaming sync_dir must reuse >90% chunks!
    let mut large_v2 = b"// SHIFT_19_BYTES!\n".to_vec();
    large_v2.extend_from_slice(&large_v1);
    fs::write(src_v2.join("giant_stream.dat"), &large_v2).unwrap();
    fs::write(src_v2.join("small_meta.toml"), b"version = 5\niouring = true\n").unwrap();

    let sync_rep = sync_dir(&src_v2, &fls_v1, &fls_v2).expect("streaming sync_dir on >9.5MB file");
    assert!(
        sync_rep.reused_bytes * 10 > sync_rep.total_logical_bytes * 8,
        "expected >80% byte reuse across 19-byte shifted >9.5MB stream, got {} / {}",
        sync_rep.reused_bytes,
        sync_rep.total_logical_bytes
    );

    unpack_container(&fls_v2, &out_v2).expect("unpack synced >9.5MB container");
    assert_eq!(
        hash_directory_sha256(&src_v2).unwrap(),
        hash_directory_sha256(&out_v2).unwrap()
    );

    // 1. In-place `sync_dir` (`existing_container == updated_container`) must update atomically without self-truncation!
    let inplace_rep =
        sync_dir(&src_v2, &fls_v1, &fls_v1).expect("in-place sync_dir on same container path");
    assert_eq!(inplace_rep.total_logical_bytes, sync_rep.total_logical_bytes);
    let out_inplace = base.join("out_inplace");
    unpack_container(&fls_v1, &out_inplace).expect("unpack in-place synced container");
    assert_eq!(
        hash_directory_sha256(&src_v2).unwrap(),
        hash_directory_sha256(&out_inplace).unwrap()
    );

    // 2. Tamper test: single bit-flip in `.fls` chunk payload MUST fail `unpack_container`!
    let mut tampered = fs::read(&fls_v2).unwrap();
    tampered[64] ^= 0x80;
    let bad_fls = base.join("tampered.fls");
    fs::write(&bad_fls, &tampered).unwrap();
    assert!(
        unpack_container(&bad_fls, &base.join("out_bad")).is_err(),
        "unpack_container must reject tampered chunk payload"
    );

    // 3. Zip-Slip path traversal in `.fls` manifest MUST be rejected before creating files outside `out_dir`!
    let evil_fls = base.join("evil_traversal.fls");
    {
        let mut w = midas_store::SuperblockStreamWriter::create(&evil_fls).unwrap();
        w.add_file_entry(midas_store::FileManifestEntry {
            relative_path: "../escaped_pwn.txt".to_string(),
            size: 0,
            chunk_ids: Vec::new(),
        });
        w.finish().unwrap();
    }
    let jail_out = base.join("jail_out");
    let err = unpack_container(&evil_fls, &jail_out).unwrap_err();
    assert!(err.contains("unsafe path traversal"), "unexpected err: {err}");
    assert!(!base.join("escaped_pwn.txt").exists());
}

#[test]
fn test_ai_tensor_checkpoints_byteshuffle_overthrow_and_sha256_roundtrip() {
    let base = std::env::temp_dir().join(format!(
        "flashstream_test_ai_tensors_{}",
        std::process::id()
    ));
    let _guard = CleanDir(base.clone());
    let _ = fs::remove_dir_all(&base);

    let rep = flashstream_engine::run_tensor_shuffle_benchmark(&base)
        .expect("run_tensor_shuffle_benchmark failed");
    assert!(rep.sha256_verified);
    assert_eq!(rep.rows.len(), 3);

    for row in &rep.rows {
        assert!(
            row.shuffled_chunks > 0,
            "expected ByteShuffle2/4 auto-detection on {}, got 0/{} shuffled chunks",
            row.name,
            row.total_chunks
        );
        assert!(
            row.gain_vs_lz4 >= 1.65,
            "expected {} ByteShuffle+LZ4+rANS4 >= 1.65x smaller than generic LZ4, got {:.2}x",
            row.name,
            row.gain_vs_lz4
        );
        assert!(
            row.gain_vs_zstd_like >= 1.35,
            "expected {} ByteShuffle+LZ4+rANS4 >= 1.35x smaller than unshuffled Zstd-like, got {:.2}x",
            row.name,
            row.gain_vs_zstd_like
        );
    }
}
