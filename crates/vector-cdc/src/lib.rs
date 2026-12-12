// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

pub mod cdc;
pub mod hash;

pub use cdc::{chunk_boundaries_avx2_or_scalar, chunk_boundaries_scalar, ChunkConfig};
pub use hash::{fast_hash64, sha256, sha256_batch, sha256_scalar};

/// Metadata and cryptographic/fast fingerprints for a single content-defined chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkRef {
    pub offset: usize,
    pub length: usize,
    pub fast_hash: u64,
    pub sha256: [u8; 32],
}

/// Chunks `data` using VectorCDC (AVX2 when available, scalar fallback otherwise)
/// and computes `fast_hash64` and `sha256` (`SHA-NI` or `AVX2 8-Way` multi-buffer SIMD) for each chunk.
pub fn chunk_bytes(data: &[u8], cfg: &ChunkConfig) -> Vec<ChunkRef> {
    let cuts = chunk_boundaries_avx2_or_scalar(data, cfg);
    let n = cuts.len();
    if n == 0 {
        return Vec::new();
    }
    let mut slices = Vec::with_capacity(n);
    let mut start = 0usize;
    for &end in &cuts {
        slices.push(&data[start..end]);
        start = end;
    }

    // Automatically fan out across worker threads for large single-file buffers (>= 2 MiB, >= 64 chunks)!
    if data.len() >= 2 * 1024 * 1024 && n >= 64 {
        let workers = std::thread::available_parallelism()
            .map(|p| p.get().clamp(1, 16))
            .unwrap_or(4)
            .min(n / 16);
        if workers > 1 {
            let per_worker = n.div_ceil(workers);
            let parts: Vec<Vec<([u8; 32], u64)>> = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(workers);
                for w_id in 0..workers {
                    let s_idx = w_id * per_worker;
                    if s_idx >= n {
                        break;
                    }
                    let e_idx = (s_idx + per_worker).min(n);
                    let sub = &slices[s_idx..e_idx];
                    handles.push(scope.spawn(move || {
                        let shas = sha256_batch(sub);
                        sub.iter()
                            .zip(shas)
                            .map(|(sl, sh)| (sh, fast_hash64(sl)))
                            .collect::<Vec<_>>()
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });

            let mut out = Vec::with_capacity(n);
            let mut cur_off = 0usize;
            let mut idx = 0usize;
            for part in parts {
                for (sh, fh) in part {
                    let len = slices[idx].len();
                    out.push(ChunkRef {
                        offset: cur_off,
                        length: len,
                        fast_hash: fh,
                        sha256: sh,
                    });
                    cur_off += len;
                    idx += 1;
                }
            }
            return out;
        }
    }

    let digests = sha256_batch(&slices);
    let mut out = Vec::with_capacity(n);
    let mut cur_off = 0usize;
    for (sl, sh) in slices.into_iter().zip(digests) {
        let len = sl.len();
        out.push(ChunkRef {
            offset: cur_off,
            length: len,
            fast_hash: fast_hash64(sl),
            sha256: sh,
        });
        cur_off += len;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::time::Instant;

    fn pseudo_random_bytes(len: usize, seed: u64) -> Vec<u8> {
        let mut s = seed;
        let mut buf = Vec::with_capacity(len);
        let mut i = 0;
        while i < len {
            // SplitMix64
            s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            let bytes = z.to_le_bytes();
            let take = (len - i).min(8);
            buf.extend_from_slice(&bytes[..take]);
            i += take;
        }
        buf
    }

    fn hex(bytes: &[u8]) -> String {
        let mut s = String::with_capacity(bytes.len() * 2);
        for b in bytes {
            s.push_str(&format!("{:02x}", b));
        }
        s
    }

    #[test]
    fn test_sha256_nist_vectors() {
        assert_eq!(
            hex(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex(&sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        // 55, 56, 63, 64 byte padding boundary checks
        let v55 = vec![b'a'; 55];
        let v56 = vec![b'a'; 56];
        assert_eq!(
            hex(&sha256(&v55)),
            "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318"
        );
        assert_eq!(
            hex(&sha256(&v56)),
            "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a"
        );

        // Verify 8-Way AVX2 / SHA-NI batch digest bit-exactness across diverse variable chunk lengths
        let raw = pseudo_random_bytes(180_000, 0xCAFE_BABE_1234_5678);
        let lens = [0usize, 1, 55, 56, 64, 65, 4096, 8197, 16384, 16511, 32769, 49153];
        let slices: Vec<&[u8]> = lens.iter().map(|&l| &raw[..l]).collect();
        let batch_out = sha256_batch(&slices);
        for (i, s) in slices.iter().enumerate() {
            assert_eq!(batch_out[i], sha256_scalar(s), "sha256_batch mismatch at len {}", s.len());
        }
    }

    #[test]
    fn test_avx2_scalar_identical_2mb_and_odd_tails() {
        let cfg = ChunkConfig::default();
        let buf = pseudo_random_bytes(2 * 1024 * 1024 + 137, 0x1234_5678_9abc_def0);

        let avx = chunk_boundaries_avx2_or_scalar(&buf, &cfg);
        let sca = chunk_boundaries_scalar(&buf, &cfg);
        assert_eq!(avx, sca, "AVX2 and scalar cuts diverged on 2MB+137 buffer");
        assert_eq!(*avx.last().unwrap(), buf.len());

        // Check chunk size bounds and mean chunk size
        let mut prev = 0;
        for (idx, &cut) in avx.iter().enumerate() {
            let len = cut - prev;
            if idx + 1 < avx.len() {
                assert!(
                    len >= cfg.min_size && len <= cfg.max_size,
                    "chunk {} len {} out of [{}, {}]",
                    idx,
                    len,
                    cfg.min_size,
                    cfg.max_size
                );
            } else {
                assert!(len > 0 && len <= cfg.max_size);
            }
            prev = cut;
        }
        let mean = buf.len() as f64 / avx.len() as f64;
        println!(
            "2MB uniform random: {} chunks, mean chunk size = {:.1} bytes (target {})",
            avx.len(),
            mean,
            cfg.avg_size
        );
        assert!(
            mean > (cfg.avg_size as f64) * 0.65 && mean < (cfg.avg_size as f64) * 1.45,
            "mean chunk size {} too far from {}",
            mean,
            cfg.avg_size
        );

        // Odd tail lengths & edge sizes
        let edge_lens = [
            0, 1, 2, 3, 31, 32, 33, 63, 64, 65, 4095, 4096, 4097, 4127, 4128, 4129, 16383, 16384,
            16385, 65535, 65536, 65537, 100_003,
        ];
        for &len in &edge_lens {
            let slice = &buf[..len];
            assert_eq!(
                chunk_boundaries_avx2_or_scalar(slice, &cfg),
                chunk_boundaries_scalar(slice, &cfg),
                "mismatch at len {}",
                len
            );
        }

        // Constant byte buffers must not degenerate below min_size and must clamp at max_size
        for byte in [0x00u8, 0x5Au8, 0xFFu8] {
            let const_buf = vec![byte; 200_000];
            let a = chunk_boundaries_avx2_or_scalar(&const_buf, &cfg);
            let s = chunk_boundaries_scalar(&const_buf, &cfg);
            assert_eq!(a, s);
            assert_eq!(a, vec![65536, 131072, 196608, 200_000]);
        }
    }

    #[test]
    fn test_boundary_shift_resilience_1mb_insert_13_bytes() {
        let cfg = ChunkConfig::default();
        let original = pseudo_random_bytes(1024 * 1024, 0xdead_beef_cafe_babe);
        let mut modified = Vec::with_capacity(original.len() + 13);
        let insert_at = 250_000;
        modified.extend_from_slice(&original[..insert_at]);
        modified.extend_from_slice(b"INSERT_13_BYT");
        modified.extend_from_slice(&original[insert_at..]);

        let orig_chunks = chunk_bytes(&original, &cfg);
        let mod_chunks = chunk_bytes(&modified, &cfg);

        let orig_hashes: HashSet<u64> = orig_chunks.iter().map(|c| c.fast_hash).collect();
        let reused = mod_chunks
            .iter()
            .filter(|c| orig_hashes.contains(&c.fast_hash))
            .count();
        let reuse_pct = (reused as f64 / orig_chunks.len() as f64) * 100.0;
        println!(
            "Boundary-shift resilience: {}/{} chunks reused ({:.2}%)",
            reused,
            orig_chunks.len(),
            reuse_pct
        );
        assert!(
            reuse_pct > 90.0,
            "expected >90% chunk reuse, got {:.2}%",
            reuse_pct
        );
    }

    #[test]
    fn test_chunk_bytes_consistency() {
        let cfg = ChunkConfig::default();
        let data = pseudo_random_bytes(256 * 1024 + 77, 0x9988_7766_5544_3322);
        let chunks = chunk_bytes(&data, &cfg);

        let mut total_len = 0usize;
        for c in &chunks {
            assert_eq!(c.offset, total_len);
            let slice = &data[c.offset..c.offset + c.length];
            assert_eq!(c.fast_hash, fast_hash64(slice));
            assert_eq!(c.sha256, sha256(slice));
            total_len += c.length;
        }
        assert_eq!(total_len, data.len());
    }

    #[test]
    fn test_release_throughput_benchmark() {
        let cfg = ChunkConfig::default();
        let size = 16 * 1024 * 1024; // 16 MB
        let data = pseudo_random_bytes(size, 0x0102_0304_0506_0708);
        let iters = 16usize;
        let total_bytes = (size * iters) as f64;

        // Warmup
        let _ = chunk_boundaries_avx2_or_scalar(&data, &cfg);

        let t0 = Instant::now();
        let mut sink = 0usize;
        for _ in 0..iters {
            let cuts = chunk_boundaries_avx2_or_scalar(&data, &cfg);
            sink ^= cuts.len();
        }
        let avx_dt = t0.elapsed().as_secs_f64();
        let avx_gbps = total_bytes / avx_dt / 1e9;

        let t1 = Instant::now();
        for _ in 0..iters {
            let cuts = chunk_boundaries_scalar(&data, &cfg);
            sink ^= cuts.len();
        }
        let sca_dt = t1.elapsed().as_secs_f64();
        let sca_gbps = total_bytes / sca_dt / 1e9;

        let t2 = Instant::now();
        let mut h_sink = 0u64;
        for _ in 0..iters {
            h_sink ^= fast_hash64(&data);
        }
        let hash_dt = t2.elapsed().as_secs_f64();
        let hash_gbps = total_bytes / hash_dt / 1e9;

        println!(
            "[BENCH] VectorCDC AVX2: {:.2} GB/s | Scalar: {:.2} GB/s | fast_hash64: {:.2} GB/s (sink={} {})",
            avx_gbps, sca_gbps, hash_gbps, sink, h_sink
        );
        assert!(avx_gbps > 0.0 && sca_gbps > 0.0 && hash_gbps > 0.0);
    }
}
