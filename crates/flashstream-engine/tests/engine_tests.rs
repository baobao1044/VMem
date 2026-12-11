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
