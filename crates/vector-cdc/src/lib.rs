// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

pub mod cdc;
pub mod hash;

use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

pub use cdc::{chunk_boundaries_avx2_or_scalar, chunk_boundaries_scalar, ChunkConfig};
pub use hash::{
    fast_hash64, sha256, sha256_batch, sha256_scalar, simd_checksum64, simd_checksum64_scalar,
    CuckooDedupTable, Sha256Hasher,
};

thread_local! {
    static IN_CDC_POOL_WORKER: Cell<bool> = const { Cell::new(false) };
}

/// Returns `true` if the current thread is already executing inside the persistent worker pool,
/// preventing nested `8 x 8` thread oversubscription.
#[inline]
pub fn is_in_worker_pool() -> bool {
    IN_CDC_POOL_WORKER.with(Cell::get)
}

struct InPoolGuard {
    prev: bool,
}

impl InPoolGuard {
    #[inline]
    fn enter() -> Self {
        let prev = IN_CDC_POOL_WORKER.with(|c| {
            let old = c.get();
            c.set(true);
            old
        });
        Self { prev }
    }
}

impl Drop for InPoolGuard {
    #[inline]
    fn drop(&mut self) {
        let prev = self.prev;
        IN_CDC_POOL_WORKER.with(|c| c.set(prev));
    }
}

struct ErasedJob {
    fn_ptr: fn(usize, usize),
    ctx_ptr: usize,
    total_items: usize,
    next_item: AtomicUsize,
    remaining_workers: AtomicUsize,
    worker_panicked: Mutex<Option<Box<dyn std::any::Any + Send + 'static>>>,
    done_lock: Mutex<bool>,
    done_cv: Condvar,
}

impl ErasedJob {
    #[inline]
    fn run_item(&self, idx: usize) {
        (self.fn_ptr)(self.ctx_ptr, idx);
    }
}

struct PoolQueue {
    current_job: Option<(u64, Arc<ErasedJob>, usize)>, // (epoch, job, active_workers)
    epoch: u64,
}

/// Flat persistent worker pool eliminating per-batch `NtCreateThreadEx` / `std::thread::scope`
/// creation overhead and nested `N x N` oversubscription across FlashStream layers.
pub struct PersistentWorkerPool {
    num_workers: usize,
    state: Arc<(Mutex<PoolQueue>, Condvar)>,
    dispatch_lock: Mutex<()>,
}

impl PersistentWorkerPool {
    fn new(num_workers: usize) -> Self {
        let num_workers = num_workers.clamp(1, 32);
        let state = Arc::new((
            Mutex::new(PoolQueue {
                current_job: None,
                epoch: 0,
            }),
            Condvar::new(),
        ));

        for wid in 0..num_workers {
            let st = Arc::clone(&state);
            std::thread::Builder::new()
                .name(format!("flashstream-w{wid}"))
                .spawn(move || {
                    IN_CDC_POOL_WORKER.with(|c| c.set(true));
                    let mut seen_epoch = 0u64;
                    loop {
                        let job = {
                            let (lock, cv) = &*st;
                            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                            loop {
                                if let Some((ep, ref job_arc, active_w)) = guard.current_job {
                                    if ep != seen_epoch {
                                        seen_epoch = ep;
                                        if wid < active_w {
                                            break Some(Arc::clone(job_arc));
                                        } else {
                                            break None;
                                        }
                                    }
                                }
                                guard = cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                            }
                        };

                        if let Some(job) = job {
                            loop {
                                let idx = job.next_item.fetch_add(1, Ordering::Relaxed);
                                if idx >= job.total_items {
                                    break;
                                }
                                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    job.run_item(idx);
                                }));
                                if let Err(payload) = res {
                                    job.next_item.store(job.total_items, Ordering::Release);
                                    let mut slot = job
                                        .worker_panicked
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner());
                                    if slot.is_none() {
                                        *slot = Some(payload);
                                    }
                                    break;
                                }
                            }
                            if job.remaining_workers.fetch_sub(1, Ordering::AcqRel) == 1 {
                                let mut done = job.done_lock.lock().unwrap_or_else(|e| e.into_inner());
                                *done = true;
                                job.done_cv.notify_one();
                            }
                        }
                    }
                })
                .expect("failed to spawn persistent FlashStream worker");
        }

        Self {
            num_workers,
            state,
            dispatch_lock: Mutex::new(()),
        }
    }

    /// Number of hardware worker threads in the persistent pool.
    #[inline]
    pub fn worker_count(&self) -> usize {
        self.num_workers
    }

    fn execute_sync<F>(&self, total_items: usize, body: F)
    where
        F: Fn(usize) + Sync,
    {
        if total_items == 0 {
            return;
        }
        if total_items == 1 || self.num_workers <= 1 || is_in_worker_pool() {
            let _in_pool = InPoolGuard::enter();
            for i in 0..total_items {
                body(i);
            }
            return;
        }

        // If another outer thread currently holds the pool, execute inline without blocking or spawning!
        let Ok(_serial_guard) = self.dispatch_lock.try_lock() else {
            let _in_pool = InPoolGuard::enter();
            for i in 0..total_items {
                body(i);
            }
            return;
        };

        fn trampoline<F: Fn(usize) + Sync>(ctx_ptr: usize, idx: usize) {
            let f = unsafe { &*(ctx_ptr as *const F) };
            f(idx);
        }

        let active_bg = (self.num_workers - 1).min(total_items - 1);
        let job = Arc::new(ErasedJob {
            fn_ptr: trampoline::<F>,
            ctx_ptr: (&body as *const F) as usize,
            total_items,
            next_item: AtomicUsize::new(0),
            remaining_workers: AtomicUsize::new(active_bg),
            worker_panicked: Mutex::new(None),
            done_lock: Mutex::new(active_bg == 0),
            done_cv: Condvar::new(),
        });

        struct BarrierGuard<'a> {
            pool: &'a PersistentWorkerPool,
            job: Arc<ErasedJob>,
            active_bg: usize,
        }

        impl Drop for BarrierGuard<'_> {
            fn drop(&mut self) {
                if self.active_bg > 0 {
                    self.job
                        .next_item
                        .store(self.job.total_items, Ordering::Release);
                    let mut done = self
                        .job
                        .done_lock
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    while !*done {
                        done = self
                            .job
                            .done_cv
                            .wait(done)
                            .unwrap_or_else(|e| e.into_inner());
                    }
                    let (lock, _) = &*self.pool.state;
                    let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                    guard.current_job = None;
                }
            }
        }

        if active_bg > 0 {
            let (lock, cv) = &*self.state;
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            guard.epoch = guard.epoch.wrapping_add(1);
            let ep = guard.epoch;
            guard.current_job = Some((ep, Arc::clone(&job), active_bg));
            cv.notify_all();
        }

        let barrier = BarrierGuard {
            pool: self,
            job: Arc::clone(&job),
            active_bg,
        };

        {
            let _in_pool = InPoolGuard::enter();
            loop {
                let idx = job.next_item.fetch_add(1, Ordering::Relaxed);
                if idx >= total_items {
                    break;
                }
                body(idx);
            }
        }

        drop(barrier);

        let panicked = job
            .worker_panicked
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(payload) = panicked {
            std::panic::resume_unwind(payload);
        }
    }
}

static GLOBAL_CDC_POOL: OnceLock<PersistentWorkerPool> = OnceLock::new();

/// Returns a reference to the shared flat persistent worker pool.
pub fn global_worker_pool() -> &'static PersistentWorkerPool {
    GLOBAL_CDC_POOL.get_or_init(|| {
        let threads = std::thread::available_parallelism()
            .map(|p| p.get().clamp(1, 16))
            .unwrap_or(4);
        PersistentWorkerPool::new(threads)
    })
}

/// Executes `body(0..total_items)` across the shared persistent worker pool without OS thread creation,
/// automatically running inline if already inside a pool worker (`0` nested oversubscription).
pub fn execute_parallel<F>(total_items: usize, body: F)
where
    F: Fn(usize) + Sync,
{
    global_worker_pool().execute_sync(total_items, body);
}

/// Metadata and cryptographic/fast fingerprints for a single content-defined chunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkRef {
    pub offset: usize,
    pub length: usize,
    pub fast_hash: u64,
    pub sha256: [u8; 32],
}

/// Single-threaded VectorCDC chunking + `sha256_batch` + `fast_hash64` (ideal when called inside
/// an outer file/block worker thread so zero nested threads are ever spawned).
pub fn chunk_bytes_single_thread(data: &[u8], cfg: &ChunkConfig) -> Vec<ChunkRef> {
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

/// Chunks `data` using VectorCDC (AVX2 when available, scalar fallback otherwise)
/// and computes `fast_hash64` and `sha256` (`SHA-NI` or `AVX2 8-Way` multi-buffer SIMD) for each chunk.
///
/// Automatically fans out across the flat persistent worker pool for large buffers (`>= 2 MiB`)
/// when called from outside the pool, and runs single-threaded inline when already inside a worker.
pub fn chunk_bytes(data: &[u8], cfg: &ChunkConfig) -> Vec<ChunkRef> {
    if is_in_worker_pool() || data.len() < 2 * 1024 * 1024 {
        return chunk_bytes_single_thread(data, cfg);
    }

    let cuts = chunk_boundaries_avx2_or_scalar(data, cfg);
    let n = cuts.len();
    if n == 0 {
        return Vec::new();
    }
    if n < 64 {
        let mut slices = Vec::with_capacity(n);
        let mut start = 0usize;
        for &end in &cuts {
            slices.push(&data[start..end]);
            start = end;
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
        return out;
    }

    let mut slices = Vec::with_capacity(n);
    let mut offsets = Vec::with_capacity(n);
    let mut start = 0usize;
    for &end in &cuts {
        offsets.push(start);
        slices.push(&data[start..end]);
        start = end;
    }

    let workers = global_worker_pool().worker_count().min(n / 16).max(1);
    if workers <= 1 {
        return chunk_bytes_single_thread(data, cfg);
    }

    let per_worker = n.div_ceil(workers);
    let actual_parts = n.div_ceil(per_worker);
    let part_results: Vec<Mutex<Vec<([u8; 32], u64)>>> =
        (0..actual_parts).map(|_| Mutex::new(Vec::new())).collect();

    execute_parallel(actual_parts, |w_id| {
        let s_idx = w_id * per_worker;
        let e_idx = (s_idx + per_worker).min(n);
        let sub = &slices[s_idx..e_idx];
        let shas = sha256_batch(sub);
        let pairs: Vec<([u8; 32], u64)> = sub
            .iter()
            .zip(shas)
            .map(|(sl, sh)| (sh, fast_hash64(sl)))
            .collect();
        *part_results[w_id].lock().unwrap() = pairs;
    });

    let mut out = Vec::with_capacity(n);
    let mut idx = 0usize;
    for part_mtx in part_results {
        let part = part_mtx.into_inner().unwrap();
        for (sh, fh) in part {
            out.push(ChunkRef {
                offset: offsets[idx],
                length: slices[idx].len(),
                fast_hash: fh,
                sha256: sh,
            });
            idx += 1;
        }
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

        let raw = pseudo_random_bytes(180_000, 0xCAFE_BABE_1234_5678);
        let lens = [0usize, 1, 55, 56, 64, 65, 4096, 8197, 16384, 16511, 32769, 49153];
        let slices: Vec<&[u8]> = lens.iter().map(|&l| &raw[..l]).collect();
        let batch_out = sha256_batch(&slices);
        for (i, s) in slices.iter().enumerate() {
            assert_eq!(batch_out[i], sha256_scalar(s), "sha256_batch mismatch at len {}", s.len());
        }

        // Streaming Sha256Hasher across irregular chunk sizes must match single-shot sha256 bit-identically
        let mut hasher = Sha256Hasher::new();
        let mut pos = 0usize;
        let mut step = 1usize;
        while pos < raw.len() {
            let end = (pos + step).min(raw.len());
            hasher.update(&raw[pos..end]);
            pos = end;
            step = (step * 7 + 13) % 4111 + 1;
        }
        assert_eq!(hasher.finalize(), sha256(&raw));
    }

    #[test]
    fn test_simd_checksum_and_cuckoo_dedup_table() {
        let raw = pseudo_random_bytes(65_599, 0x7777_8888_9999_AAAA);
        for len in [0, 1, 7, 8, 15, 31, 32, 33, 63, 64, 127, 4096, 65_599] {
            let sl = &raw[..len];
            assert_eq!(
                simd_checksum64(sl),
                simd_checksum64_scalar(sl),
                "simd_checksum64 mismatch at len={len}"
            );
        }

        let mut cuckoo = CuckooDedupTable::with_capacity(128);
        let mut hashes = Vec::with_capacity(2000);
        for cid in 0..2000u32 {
            let h = fast_hash64(&cid.to_le_bytes());
            hashes.push(h);
            cuckoo.insert(h, cid);
        }
        // Force duplicate hashes (collision handling)
        cuckoo.insert(hashes[42], 9999);

        for (cid, &h) in hashes.iter().enumerate() {
            assert!(cuckoo.may_contain(h), "false negative on inserted hash {cid}");
            let found = cuckoo.find_verified(h, |cand| cand == cid as u32);
            assert_eq!(found, Some(cid as u32));
        }
        assert_eq!(cuckoo.find_verified(hashes[42], |cand| cand == 9999), Some(9999));
        assert!(!cuckoo.may_contain(0xDEAD_BEEF_1111_2222));
    }

    #[test]
    fn test_distribution_agnostic_ascii_without_0x5a_and_nested_pool_safety() {
        // Pure lowercase JSON/ASCII buffer containing ZERO 'Z' (0x5A) bytes!
        // Old fixed-0x5A trigger degenerated to 64 KiB max_size blocks here;
        // Feistel-mapped local-extremum + Gear CDC must cut naturally near avg_size.
        let mut ascii = Vec::with_capacity(512 * 1024);
        let mut rng = 0x1357_9BDF_2468_ACE0u64;
        while ascii.len() < 512 * 1024 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let ch = b'a' + (((rng >> 32) as u8) % 25); // 'a'..'y', strictly NO 'Z' (0x5A)
            ascii.push(ch);
        }
        assert!(!ascii.contains(&0x5A));

        let cfg = ChunkConfig::default();
        let cuts_avx = chunk_boundaries_avx2_or_scalar(&ascii, &cfg);
        let cuts_sca = chunk_boundaries_scalar(&ascii, &cfg);
        assert_eq!(cuts_avx, cuts_sca);
        let mean = ascii.len() as f64 / cuts_avx.len() as f64;
        assert!(
            cuts_avx.len() >= 18 && mean < 32_000.0,
            "ASCII without 0x5A should cut naturally near 16KB, got {} chunks (mean {:.1}B)",
            cuts_avx.len(),
            mean
        );

        // Nested execute_parallel + chunk_bytes inside worker must not deadlock or oversubscribe!
        let big = pseudo_random_bytes(2 * 1024 * 1024 + 512, 0xABCD_1234);
        let expected = chunk_bytes_single_thread(&big, &cfg);
        let nested_ok = AtomicUsize::new(0);
        execute_parallel(4, |_| {
            assert!(is_in_worker_pool());
            let got = chunk_bytes(&big, &cfg);
            assert_eq!(got, expected);
            nested_ok.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(nested_ok.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn test_avx2_scalar_identical_2mb_and_odd_tails() {
        let cfg = ChunkConfig::default();
        let buf = pseudo_random_bytes(2 * 1024 * 1024 + 137, 0x1234_5678_9abc_def0);

        let avx = chunk_boundaries_avx2_or_scalar(&buf, &cfg);
        let sca = chunk_boundaries_scalar(&buf, &cfg);
        assert_eq!(avx, sca, "AVX2 and scalar cuts diverged on 2MB+137 buffer");
        assert_eq!(*avx.last().unwrap(), buf.len());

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

        for byte in [0x00u8, 0x5Au8, 0xFFu8] {
            let const_buf = vec![byte; 200_000];
            let a = chunk_boundaries_avx2_or_scalar(&const_buf, &cfg);
            let s = chunk_boundaries_scalar(&const_buf, &cfg);
            assert_eq!(a, s);
            assert_eq!(a, vec![65536, 131072, 196608, 200_000]);
        }

        // Pathological zero/tiny ChunkConfig must never infinite-loop or diverge between AVX2 and scalar
        for zero_cfg in [
            ChunkConfig {
                min_size: 0,
                avg_size: 0,
                max_size: 0,
            },
            ChunkConfig {
                min_size: 0,
                avg_size: 64,
                max_size: 256,
            },
        ] {
            let small_slice = &buf[..2048];
            let a = chunk_boundaries_avx2_or_scalar(small_slice, &zero_cfg);
            let s = chunk_boundaries_scalar(small_slice, &zero_cfg);
            assert_eq!(a, s);
            assert_eq!(*a.last().unwrap(), small_slice.len());
            assert!(a.windows(2).all(|w| w[1] > w[0]));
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
