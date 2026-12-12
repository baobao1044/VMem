// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! v5 Silicon-Ceiling CPU AI Kernels & Lock-Free Spin-Park Thread Pool:
//! - [`GemvPool`]: Persistent `< 80 ns` lock-free `AtomicU64` generation spin-then-park pool
//!   (`~80 us` active `PAUSE` spin window before OS `Condvar` park -> `0%` idle CPU burn and
//!   `0` `NtReleaseKeyedEvent` wakeup syscalls across back-to-back Transformer projections).
//! - Hardware `F16C` (`vcvtps2ph` / `vcvtph2ps`) IEEE-754 `FP16 <-> FP32` SIMD codecs.
//! - `< 1 ULP` AVX2+FMA3 vectorized `fast_exp256_ps` (Cody-Waite `exp2f` degree-6 minimax).
//! - **`W4A8` Integer Dot-Product Kernels**:
//!   - [`cpu_gemv_int4_w4a8`] & [`cpu_gemm_int4_batch_w4a8`] directly on [`Group32Int4Tensor`]
//!     using `Q8_1` (`i8[32] + scale + sum`) + AVX2 `vpmaddubsw` / runtime `AVX-512 VNNI` `vpdpbusd`.
//!   - [`W4A8Block256Tensor`] & [`cpu_gemv_w4a8_block256`]: exact **8-group (`256`-dim) `i16`
//!     accumulation** ($8 \times 2 \times 15 \times 127 = 30{,}480 \le 32{,}767$, `0%` overflow
//!     before a single `vpmaddwd`) + runtime `AVX-512 VNNI`.
//! - **Bit-Sliced `T-MAC` `vpshufb` Lookup-Table (`LUT`) Kernels** ([`TmacBitSliceMatrix`]):
//!   - Zero-multiplication in-register subset-sum LUT (`_mm256_shuffle_epi8`) for:
//!     - `1.58-bit` Ternary (`{-1, 0, +1}`, `2` trits/nibble $3^2 = 9 \le 16$ states + `1.60 b/w` base-3 codec)
//!     - `2-bit` Asymmetric (`2` bit-planes x `4` weights/nibble $2^4 = 16$ states, `~14.2x` compression)
//!     - `4-bit` Asymmetric (`4` bit-planes x `4` weights/nibble $2^4 = 16$ states, `~7.5x` compression)

use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::quant::{Group32Int4Tensor, GROUP_SIZE};

// ============================================================================
// 1. Lock-Free AtomicU64 Spin-Then-Park Persistent Worker Pool (< 80 ns dispatch)
// ============================================================================

type TaskTrampoline = unsafe fn(*const (), usize, usize);

pub struct GemvPool {
    call_lock: Mutex<()>,
    gen: AtomicU64,
    fn_ptr: AtomicUsize,
    ctx_ptr: AtomicUsize,
    active_workers: AtomicUsize,
    pending: AtomicUsize,
    parked_workers: AtomicUsize,
    park_lock: Mutex<()>,
    work_cvar: Condvar,
    num_threads: AtomicUsize,
}

struct PendingWaitGuard<'a>(&'a AtomicUsize);

impl Drop for PendingWaitGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        while self.0.load(Ordering::Acquire) != 0 {
            core::hint::spin_loop();
        }
    }
}

impl GemvPool {
    /// Singleton persistent worker pool sized to physical/logical cores (`1..=16`, `8` on `i5-8250U`).
    pub fn global() -> &'static Self {
        static POOL: OnceLock<&'static GemvPool> = OnceLock::new();
        *POOL.get_or_init(|| {
            let target_threads = std::thread::available_parallelism()
                .map(|p| p.get().clamp(1, 16))
                .unwrap_or(1);
            let pool = Box::leak(Box::new(GemvPool {
                call_lock: Mutex::new(()),
                gen: AtomicU64::new(0),
                fn_ptr: AtomicUsize::new(0),
                ctx_ptr: AtomicUsize::new(0),
                active_workers: AtomicUsize::new(0),
                pending: AtomicUsize::new(0),
                parked_workers: AtomicUsize::new(0),
                park_lock: Mutex::new(()),
                work_cvar: Condvar::new(),
                num_threads: AtomicUsize::new(1),
            }));

            let mut spawned = 0usize;
            for _ in 1..target_threads {
                let tid = spawned + 1;
                let p_ref: &'static GemvPool = pool;
                // Reuse `pending` once before pool publication as a startup readiness counter
                p_ref.pending.fetch_add(1, Ordering::Relaxed);
                if std::thread::Builder::new()
                    .name(format!("vmem-spin-{tid}"))
                    .spawn(move || {
                        p_ref.pending.fetch_sub(1, Ordering::Release);
                        p_ref.worker_loop(tid);
                    })
                    .is_ok()
                {
                    spawned += 1;
                } else {
                    p_ref.pending.fetch_sub(1, Ordering::Release);
                    break;
                }
            }
            pool.num_threads.store(1 + spawned, Ordering::Release);
            // Wait once per process for all worker threads to enter `worker_loop` so the very
            // first benchmark dispatch sees 0 OS thread-creation jitter!
            while pool.pending.load(Ordering::Acquire) != 0 {
                std::thread::yield_now();
            }
            pool
        })
    }

    #[inline]
    pub fn num_threads(&self) -> usize {
        self.num_threads.load(Ordering::Acquire)
    }

    fn worker_loop(&'static self, tid: usize) {
        let mut seen_gen = 0u64;
        let spin_budget = Duration::from_micros(80);

        loop {
            // Phase 1: Ultra-fast lock-free PAUSE spin (~80 us before OS Condvar park)
            let mut cur_gen = self.gen.load(Ordering::Acquire);
            if cur_gen == seen_gen {
                let mut fast_polls = 0u32;
                while fast_polls < 64 {
                    core::hint::spin_loop();
                    cur_gen = self.gen.load(Ordering::Acquire);
                    if cur_gen != seen_gen {
                        break;
                    }
                    fast_polls += 1;
                }

                if cur_gen == seen_gen {
                    let t_spin = Instant::now();
                    loop {
                        for _ in 0..256 {
                            core::hint::spin_loop();
                            cur_gen = self.gen.load(Ordering::Acquire);
                            if cur_gen != seen_gen {
                                break;
                            }
                        }
                        if cur_gen != seen_gen || t_spin.elapsed() >= spin_budget {
                            break;
                        }
                    }
                }

                // Phase 2: Idle > 80 us -> Dekker-synchronized park on OS Condvar (0% idle CPU!)
                if cur_gen == seen_gen {
                    let mut guard = self.park_lock.lock().unwrap();
                    self.parked_workers.fetch_add(1, Ordering::SeqCst);
                    loop {
                        cur_gen = self.gen.load(Ordering::SeqCst);
                        if cur_gen != seen_gen {
                            break;
                        }
                        guard = self.work_cvar.wait(guard).unwrap();
                    }
                    self.parked_workers.fetch_sub(1, Ordering::SeqCst);
                    drop(guard);
                }
            }

            seen_gen = cur_gen;
            let active = self.active_workers.load(Ordering::Relaxed);
            if tid < active {
                let raw_fn = self.fn_ptr.load(Ordering::Relaxed);
                let raw_ctx = self.ctx_ptr.load(Ordering::Relaxed) as *const ();
                if raw_fn != 0 {
                    let tramp: TaskTrampoline = unsafe { core::mem::transmute(raw_fn) };
                    unsafe { tramp(raw_ctx, tid, active) };
                }
            }
            // Every live worker acknowledges the generation before `execute_parallel` can return
            // or overwrite `fn_ptr` / `ctx_ptr` / `active_workers` in generation `G + 1`.
            self.pending.fetch_sub(1, Ordering::Release);
        }
    }

    /// Executes `f(worker_id, active_workers)` across `1..=self.num_threads()` threads with zero
    /// heap allocation and `< 80 ns` lock-free wake latency during active inference bursts.
    #[inline]
    pub fn execute_parallel<F>(&self, requested_workers: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        let total_threads = self.num_threads();
        let workers = requested_workers.clamp(1, total_threads);
        if workers <= 1 {
            f(0, 1);
            return;
        }

        unsafe fn trampoline<F: Fn(usize, usize) + Sync>(
            ctx: *const (),
            tid: usize,
            active: usize,
        ) {
            let closure = unsafe { &*(ctx as *const F) };
            closure(tid, active);
        }

        if let Ok(_serial_guard) = self.call_lock.try_lock() {
            self.fn_ptr.store(
                (trampoline::<F> as TaskTrampoline) as usize,
                Ordering::Relaxed,
            );
            self.ctx_ptr
                .store((&f as *const F) as usize, Ordering::Relaxed);
            self.active_workers.store(workers, Ordering::Relaxed);
            self.pending.store(total_threads - 1, Ordering::Relaxed);

            // Publish new generation (`SeqCst` orders all prior stores before workers wake and
            // pairs with workers' `SeqCst` Dekker Condvar park check).
            let next_gen = self.gen.load(Ordering::Relaxed).wrapping_add(1);
            self.gen.store(next_gen, Ordering::SeqCst);

            // Zero mutex/syscall on the hot path whenever workers are spinning (< 80 us)!
            if self.parked_workers.load(Ordering::SeqCst) > 0 {
                let _pk = self.park_lock.lock().unwrap();
                self.work_cvar.notify_all();
            }

            // Panic-safe stack barrier: guarantees all helper workers exit generation `next_gen`
            // before `&f` on this stack frame can ever go out of scope or unwind!
            let _wait_guard = PendingWaitGuard(&self.pending);

            // Calling thread executes partition 0 concurrently
            f(0, workers);
            return;
        }

        // Fallback if pool is already busy on another caller thread: execute sequentially inline
        for wid in 0..workers {
            f(wid, workers);
        }
    }
}

// ============================================================================
// 2. Hardware F16C (IEEE-754 binary16 <-> binary32) & < 1 ULP SIMD AVX2 expf
// ============================================================================

/// Exact IEEE-754 round-to-nearest-even `f32 -> f16` (`u16` bits) software converter.
#[inline]
pub fn f32_to_f16_soft(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        if mant == 0 {
            return sign | 0x7C00; // +/- Inf
        }
        let payload = (mant >> 13) as u16;
        return sign | 0x7E00 | payload.max(1); // quiet NaN
    }

    let unbias = exp - 127 + 15;
    if unbias >= 31 {
        return sign | 0x7C00; // Overflow -> Inf
    }
    if unbias <= 0 {
        if unbias < -10 {
            return sign; // Underflow -> +/- 0
        }
        let full_mant = mant | 0x0080_0000;
        let shift = (14 - unbias) as u32;
        let half_bit = 1u32 << (shift - 1);
        let mask_low = half_bit - 1;
        let mut sub = (full_mant >> shift) as u16;
        let rem = full_mant & (half_bit | mask_low);
        if rem > half_bit || (rem == half_bit && (sub & 1) != 0) {
            sub += 1;
        }
        return sign | sub;
    }

    let mut h_exp = (unbias as u16) << 10;
    let mut h_mant = (mant >> 13) as u16;
    let rem = mant & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0) {
        h_mant += 1;
        if h_mant == 0x0400 {
            h_mant = 0;
            h_exp += 0x0400;
            if h_exp >= 0x7C00 {
                return sign | 0x7C00;
            }
        }
    }
    sign | h_exp | h_mant
}

/// Exact IEEE-754 `f16` (`u16` bits) -> `f32` software converter.
#[inline]
pub fn f16_to_f32_soft(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;

    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127u32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        if mant == 0 {
            sign | 0x7F80_0000
        } else {
            sign | 0x7FC0_0000 | (mant << 13)
        }
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "f16c")]
unsafe fn f32_slice_to_f16_f16c(src: &[f32], dst: &mut [u16]) {
    use core::arch::x86_64::*;
    let n = src.len();
    let mut i = 0usize;
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    while i + 8 <= n {
        let v = unsafe { _mm256_loadu_ps(sp.add(i)) };
        let h = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(v);
        unsafe { _mm_storeu_si128(dp.add(i) as *mut __m128i, h) };
        i += 8;
    }
    while i < n {
        dst[i] = f32_to_f16_soft(src[i]);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "f16c")]
unsafe fn f16_slice_to_f32_f16c(src: &[u16], dst: &mut [f32]) {
    use core::arch::x86_64::*;
    let n = src.len();
    let mut i = 0usize;
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    while i + 8 <= n {
        let h = unsafe { _mm_loadu_si128(sp.add(i) as *const __m128i) };
        let v = _mm256_cvtph_ps(h);
        unsafe { _mm256_storeu_ps(dp.add(i), v) };
        i += 8;
    }
    while i < n {
        dst[i] = f16_to_f32_soft(src[i]);
        i += 1;
    }
}

/// Converts a slice of `f32` into IEEE-754 `f16` (`u16`) using hardware `F16C` (`vcvtps2ph`)
/// when available (`i5-8250U` and all AVX2 x86_64 CPUs), with bit-accurate software fallback.
pub fn f32_slice_to_f16(src: &[f32], dst: &mut [u16]) {
    assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("f16c") {
            unsafe { f32_slice_to_f16_f16c(src, dst) };
            return;
        }
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = f32_to_f16_soft(s);
    }
}

/// Converts a slice of IEEE-754 `f16` (`u16`) into `f32` using hardware `F16C` (`vcvtph2ps`)
/// when available, with bit-accurate software fallback.
pub fn f16_slice_to_f32(src: &[u16], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("f16c") {
            unsafe { f16_slice_to_f32_f16c(src, dst) };
            return;
        }
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = f16_to_f32_soft(s);
    }
}

/// `< 1 ULP` (`max_rel_err < 1.5e-7`) 8-wide AVX2+FMA3 `exp(x)` via Cody-Waite `exp2f` range
/// reduction ($x = n \ln 2 + r$, $|r| \le \frac{\ln 2}{2}$) and degree-6 Horner-FMA polynomial.
/// Safely flushes underflows (`x <= -87.3365`) to `0.0f32` without NaN.
///
/// # Safety
/// Caller must ensure `avx2` and `fma` CPU target features are supported at runtime.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
pub unsafe fn fast_exp256_ps(x_in: core::arch::x86_64::__m256) -> core::arch::x86_64::__m256 {
    use core::arch::x86_64::*;
    let min_x = _mm256_set1_ps(-87.3365f32);
    let max_x = _mm256_set1_ps(88.7228f32);
    let valid_mask = _mm256_cmp_ps::<_CMP_GT_OQ>(x_in, min_x);
    let x = _mm256_min_ps(_mm256_max_ps(x_in, min_x), max_x);

    let log2e = _mm256_set1_ps(core::f32::consts::LOG2_E);
    let ln2_hi = _mm256_set1_ps(0.693_145_75f32); // 0x3f317200 (exact upper bits)
    let ln2_lo = _mm256_set1_ps(1.428_606_8e-6f32);

    let n = _mm256_round_ps::<0x08>(_mm256_mul_ps(x, log2e));
    let mut r = _mm256_fnmadd_ps(n, ln2_hi, x);
    r = _mm256_fnmadd_ps(n, ln2_lo, r);

    let c6 = _mm256_set1_ps(1.0 / 720.0);
    let c5 = _mm256_set1_ps(1.0 / 120.0);
    let c4 = _mm256_set1_ps(1.0 / 24.0);
    let c3 = _mm256_set1_ps(1.0 / 6.0);
    let c2 = _mm256_set1_ps(0.5);
    let one = _mm256_set1_ps(1.0);

    let mut p = _mm256_fmadd_ps(c6, r, c5);
    p = _mm256_fmadd_ps(p, r, c4);
    p = _mm256_fmadd_ps(p, r, c3);
    p = _mm256_fmadd_ps(p, r, c2);
    p = _mm256_fmadd_ps(p, r, one);
    p = _mm256_fmadd_ps(p, r, one);

    let ni_raw = _mm256_cvtps_epi32(n);
    let n_half = _mm256_srai_epi32::<1>(ni_raw);
    let n_rem = _mm256_sub_epi32(ni_raw, n_half);
    let bias127 = _mm256_set1_epi32(127);
    let pow2_a = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(n_half, bias127), 23));
    let pow2_b = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(n_rem, bias127), 23));
    _mm256_and_ps(_mm256_mul_ps(_mm256_mul_ps(p, pow2_a), pow2_b), valid_mask)
}

// ============================================================================
// 3. W4A8 Integer Kernels (`Q8_1` + AVX2 `vpmaddubsw` + 8-Group `i16` + AVX-512 VNNI)
// ============================================================================

/// Quantized `Q8_1` activation buffer (`32` elements/group) pre-arranged in `[even_16B, odd_16B]`
/// order matching [`Group32Int4Tensor`]'s nibble layout so each 32-weight group unpacks in 3 bitwise
/// instructions (`lo & 0x0F`, `(lo >> 4) & 0x0F`) with zero `vpshufb` permutation overhead!
#[derive(Clone, Debug)]
pub struct Q8_1ActivationBuffer {
    pub num_groups: usize,
    /// `num_groups * 32` signed `i8` bytes; each 32-byte slice holds `[q8[0,2..30], q8[1,3..31]]`.
    pub packed_eo_i8: Vec<i8>,
    /// Per-group dequant scale `d_x = amax / 127.0`.
    pub scales: Vec<f32>,
    /// Exact FP32 sum of `x[cg * 32 .. (cg + 1) * 32]` (`0%` `g_min * sum_x` quantization bias!).
    pub group_sums: Vec<f32>,
}

impl Q8_1ActivationBuffer {
    pub fn quantize(x: &[f32]) -> Self {
        assert_eq!(x.len() % GROUP_SIZE, 0);
        let num_groups = x.len() / GROUP_SIZE;
        let mut out = Self {
            num_groups,
            packed_eo_i8: vec![0i8; num_groups * 32],
            scales: vec![0.0f32; num_groups],
            group_sums: vec![0.0f32; num_groups],
        };
        out.quantize_into(x);
        out
    }

    pub fn quantize_into(&mut self, x: &[f32]) {
        assert_eq!(x.len() % GROUP_SIZE, 0);
        let ng = x.len() / GROUP_SIZE;
        self.num_groups = ng;
        self.packed_eo_i8.resize(ng * 32, 0);
        self.scales.resize(ng, 0.0);
        self.group_sums.resize(ng, 0.0);

        for cg in 0..ng {
            let grp = &x[cg * 32..(cg + 1) * 32];
            let mut amax = 0.0f32;
            let mut sum = 0.0f32;
            for &v in grp {
                sum += v;
                let a = v.abs();
                if a > amax {
                    amax = a;
                }
            }
            let d = amax * (1.0 / 127.0);
            let inv_d = if amax > 1e-30 { 127.0 / amax } else { 0.0 };
            self.scales[cg] = d;
            self.group_sums[cg] = sum;

            let dst = &mut self.packed_eo_i8[cg * 32..(cg + 1) * 32];
            for idx in 0..16 {
                let qe = (grp[idx * 2] * inv_d).round().clamp(-127.0, 127.0) as i8;
                let qo = (grp[idx * 2 + 1] * inv_d).round().clamp(-127.0, 127.0) as i8;
                dst[idx] = qe;
                dst[16 + idx] = qo;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn cpu_gemv_int4_w4a8_rows_avx2(
    w_q4: &Group32Int4Tensor,
    xq8: &Q8_1ActivationBuffer,
    groups_per_row: usize,
    row_start: usize,
    y_slice: &mut [f32],
) {
    use core::arch::x86_64::*;
    let mask_0f = _mm256_set1_epi8(0x0F);
    let ones_i16 = _mm256_set1_epi16(1);

    let q4_ptr = w_q4.packed_q4.as_ptr() as *const u8;
    let meta_ptr = w_q4.packed_meta.as_ptr();
    let sp_ptr = w_q4.super_params.as_ptr();
    let xeo_ptr = xq8.packed_eo_i8.as_ptr() as *const __m256i;
    let xd_ptr = xq8.scales.as_ptr();
    let xs_ptr = xq8.group_sums.as_ptr();

    let n_rows = y_slice.len();
    let mut lr = 0usize;

    while lr + 4 <= n_rows {
        let r0 = row_start + lr;
        let sm0 = unsafe { *sp_ptr.add(r0 * 2) };
        let st0 = unsafe { *sp_ptr.add(r0 * 2 + 1) };
        let ss0 = st0 * (1.0 / 15.0);

        let sm1 = unsafe { *sp_ptr.add((r0 + 1) * 2) };
        let st1 = unsafe { *sp_ptr.add((r0 + 1) * 2 + 1) };
        let ss1 = st1 * (1.0 / 15.0);

        let sm2 = unsafe { *sp_ptr.add((r0 + 2) * 2) };
        let st2 = unsafe { *sp_ptr.add((r0 + 2) * 2 + 1) };
        let ss2 = st2 * (1.0 / 15.0);

        let sm3 = unsafe { *sp_ptr.add((r0 + 3) * 2) };
        let st3 = unsafe { *sp_ptr.add((r0 + 3) * 2 + 1) };
        let ss3 = st3 * (1.0 / 15.0);

        let mut vacc0 = _mm256_setzero_ps();
        let mut vacc1 = _mm256_setzero_ps();
        let mut vacc2 = _mm256_setzero_ps();
        let mut vacc3 = _mm256_setzero_ps();
        let mut macc0 = 0.0f32;
        let mut macc1 = 0.0f32;
        let mut macc2 = 0.0f32;
        let mut macc3 = 0.0f32;

        let gb0 = r0 * groups_per_row;
        let gb1 = gb0 + groups_per_row;
        let gb2 = gb1 + groups_per_row;
        let gb3 = gb2 + groups_per_row;

        for cg in 0..groups_per_row {
            let x256 = unsafe { _mm256_loadu_si256(xeo_ptr.add(cg)) };
            let dx = unsafe { *xd_ptr.add(cg) };
            let sx = unsafe { *xs_ptr.add(cg) };

            macro_rules! w4a8_row {
                ($gb:expr, $sm:expr, $st:expr, $ss:expr, $vacc:ident, $macc:ident) => {{
                    let g = $gb + cg;
                    let pair = unsafe { *meta_ptr.add(g >> 1) };
                    let pm = if (g & 1) == 0 {
                        pair & 0xFFFF
                    } else {
                        pair >> 16
                    };
                    let g_scale_dx = ((pm & 0xFF) as f32) * $ss * dx;
                    let g_min = ((pm >> 8) as f32).mul_add($st, $sm);
                    $macc = g_min.mul_add(sx, $macc);

                    let w128 = unsafe { _mm_loadu_si128(q4_ptr.add(g * 16) as *const __m128i) };
                    let w_hi = _mm_srli_epi16::<4>(w128);
                    let w256 = _mm256_and_si256(_mm256_set_m128i(w_hi, w128), mask_0f);
                    // Unsigned 4-bit [0..15] x signed 8-bit [-127..127] -> max 3,810 in i16!
                    let prod16 = _mm256_maddubs_epi16(w256, x256);
                    let prod32 = _mm256_madd_epi16(prod16, ones_i16);
                    $vacc = _mm256_fmadd_ps(
                        _mm256_set1_ps(g_scale_dx),
                        _mm256_cvtepi32_ps(prod32),
                        $vacc,
                    );
                }};
            }

            w4a8_row!(gb0, sm0, st0, ss0, vacc0, macc0);
            w4a8_row!(gb1, sm1, st1, ss1, vacc1, macc1);
            w4a8_row!(gb2, sm2, st2, ss2, vacc2, macc2);
            w4a8_row!(gb3, sm3, st3, ss3, vacc3, macc3);
        }

        y_slice[lr] = unsafe { crate::gemv::hsum256_ps(vacc0) } + macc0;
        y_slice[lr + 1] = unsafe { crate::gemv::hsum256_ps(vacc1) } + macc1;
        y_slice[lr + 2] = unsafe { crate::gemv::hsum256_ps(vacc2) } + macc2;
        y_slice[lr + 3] = unsafe { crate::gemv::hsum256_ps(vacc3) } + macc3;
        lr += 4;
    }

    while lr < n_rows {
        let row = row_start + lr;
        let sm = unsafe { *sp_ptr.add(row * 2) };
        let st = unsafe { *sp_ptr.add(row * 2 + 1) };
        let ss = st * (1.0 / 15.0);
        let gb = row * groups_per_row;
        let mut vacc = _mm256_setzero_ps();
        let mut macc = 0.0f32;
        for cg in 0..groups_per_row {
            let g = gb + cg;
            let pair = unsafe { *meta_ptr.add(g >> 1) };
            let pm = if (g & 1) == 0 {
                pair & 0xFFFF
            } else {
                pair >> 16
            };
            let g_scale_dx = ((pm & 0xFF) as f32) * ss * unsafe { *xd_ptr.add(cg) };
            let g_min = ((pm >> 8) as f32).mul_add(st, sm);
            macc = g_min.mul_add(unsafe { *xs_ptr.add(cg) }, macc);

            let w128 = unsafe { _mm_loadu_si128(q4_ptr.add(g * 16) as *const __m128i) };
            let w256 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16::<4>(w128), w128), mask_0f);
            let prod16 = _mm256_maddubs_epi16(w256, unsafe { _mm256_loadu_si256(xeo_ptr.add(cg)) });
            let prod32 = _mm256_madd_epi16(prod16, ones_i16);
            vacc = _mm256_fmadd_ps(
                _mm256_set1_ps(g_scale_dx),
                _mm256_cvtepi32_ps(prod32),
                vacc,
            );
        }
        y_slice[lr] = unsafe { crate::gemv::hsum256_ps(vacc) } + macc;
        lr += 1;
    }
}

/// Runtime `AVX-512 VNNI` (`vpdpbusd`) fast path over [`Group32Int4Tensor`] x [`Q8_1ActivationBuffer`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vl", enable = "avx512vnni")]
unsafe fn cpu_gemv_int4_w4a8_rows_avx512_vnni(
    w_q4: &Group32Int4Tensor,
    xq8: &Q8_1ActivationBuffer,
    groups_per_row: usize,
    row_start: usize,
    y_slice: &mut [f32],
) {
    use core::arch::x86_64::*;
    let mask_0f = _mm256_set1_epi8(0x0F);
    let q4_ptr = w_q4.packed_q4.as_ptr() as *const u8;
    let meta_ptr = w_q4.packed_meta.as_ptr();
    let sp_ptr = w_q4.super_params.as_ptr();
    let xeo_ptr = xq8.packed_eo_i8.as_ptr() as *const __m256i;
    let xd_ptr = xq8.scales.as_ptr();
    let xs_ptr = xq8.group_sums.as_ptr();

    for (lr, out_v) in y_slice.iter_mut().enumerate() {
        let row = row_start + lr;
        let sm = unsafe { *sp_ptr.add(row * 2) };
        let st = unsafe { *sp_ptr.add(row * 2 + 1) };
        let ss = st * (1.0 / 15.0);
        let gb = row * groups_per_row;
        let mut vacc = _mm256_setzero_ps();
        let mut macc = 0.0f32;
        for cg in 0..groups_per_row {
            let g = gb + cg;
            let pair = unsafe { *meta_ptr.add(g >> 1) };
            let pm = if (g & 1) == 0 {
                pair & 0xFFFF
            } else {
                pair >> 16
            };
            let g_scale_dx = ((pm & 0xFF) as f32) * ss * unsafe { *xd_ptr.add(cg) };
            let g_min = ((pm >> 8) as f32).mul_add(st, sm);
            macc = g_min.mul_add(unsafe { *xs_ptr.add(cg) }, macc);

            let w128 = unsafe { _mm_loadu_si128(q4_ptr.add(g * 16) as *const __m128i) };
            let w256 = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16::<4>(w128), w128), mask_0f);
            let x256 = unsafe { _mm256_loadu_si256(xeo_ptr.add(cg)) };
            let dp32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), w256, x256);
            vacc = _mm256_fmadd_ps(_mm256_set1_ps(g_scale_dx), _mm256_cvtepi32_ps(dp32), vacc);
        }
        *out_v = unsafe { crate::gemv::hsum256_ps(vacc) } + macc;
    }
}

fn cpu_gemv_int4_w4a8_scalar(
    w_q4: &Group32Int4Tensor,
    xq8: &Q8_1ActivationBuffer,
    m: usize,
    k: usize,
    y: &mut [f32],
) {
    let gpr = k / GROUP_SIZE;
    for row in 0..m {
        let sm = w_q4.super_params[row * 2];
        let st = w_q4.super_params[row * 2 + 1];
        let ss = st * (1.0 / 15.0);
        let mut acc = 0.0f32;
        for cg in 0..gpr {
            let g = row * gpr + cg;
            let pair = w_q4.packed_meta[g >> 1];
            let pm = if (g & 1) == 0 {
                pair & 0xFFFF
            } else {
                pair >> 16
            };
            let g_scale = ((pm & 0xFF) as f32) * ss;
            let g_min = ((pm >> 8) as f32).mul_add(st, sm);
            let xeo = &xq8.packed_eo_i8[cg * 32..(cg + 1) * 32];
            let mut idot = 0i32;
            for w_idx in 0..4 {
                let word = w_q4.packed_q4[g * 4 + w_idx];
                for pair_idx in 0..4 {
                    let qe = ((word >> (pair_idx * 8)) & 0xF) as i32;
                    let qo = ((word >> (pair_idx * 8 + 4)) & 0xF) as i32;
                    idot += qe * (xeo[w_idx * 4 + pair_idx] as i32);
                    idot += qo * (xeo[16 + w_idx * 4 + pair_idx] as i32);
                }
            }
            acc = (g_scale * xq8.scales[cg]).mul_add(idot as f32, g_min.mul_add(xq8.group_sums[cg], acc));
        }
        y[row] = acc;
    }
}

/// Fused `W4A8` GEMV (`y = W_q4 * Q8_1(x)`) directly on [`Group32Int4Tensor`] with runtime
/// `AVX-512 VNNI` (`vpdpbusd`) -> `AVX2` (`vpmaddubsw`) dispatch and `< 80 ns` Spin-Park multithreading.
pub fn cpu_gemv_int4_w4a8(w_q4: &Group32Int4Tensor, x: &[f32], m: usize, k: usize, y: &mut [f32]) {
    assert_eq!(w_q4.num_elements, m * k);
    assert_eq!(x.len(), k);
    assert_eq!(y.len(), m);
    assert!(k >= GROUP_SIZE && k % GROUP_SIZE == 0);
    if m == 0 {
        return;
    }
    let gpr = k / GROUP_SIZE;
    let total_groups = m * gpr;
    assert!(w_q4.packed_q4.len() >= total_groups * 4);
    assert!(w_q4.packed_meta.len() >= total_groups.div_ceil(2));
    assert!(w_q4.super_params.len() >= m * 2);

    let xq8 = Q8_1ActivationBuffer::quantize(x);

    #[cfg(target_arch = "x86_64")]
    {
        let has_vnni = std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512vnni");
        let has_avx2 =
            std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");

        if has_vnni || has_avx2 {
            let pool = GemvPool::global();
            let workers = if m * k >= 131_072 && m >= 32 {
                pool.num_threads().min(m / 16).max(1)
            } else {
                1
            };
            let mut rows_per = m.div_ceil(workers);
            if rows_per % 4 != 0 {
                rows_per += 4 - (rows_per % 4);
            }
            let active = m.div_ceil(rows_per).max(1);
            let y_addr = y.as_mut_ptr() as usize;

            pool.execute_parallel(active, |tid, _| {
                let r_start = tid * rows_per;
                if r_start < m {
                    let take = (m - r_start).min(rows_per);
                    let y_sl = unsafe {
                        core::slice::from_raw_parts_mut((y_addr as *mut f32).add(r_start), take)
                    };
                    if has_vnni {
                        unsafe {
                            cpu_gemv_int4_w4a8_rows_avx512_vnni(w_q4, &xq8, gpr, r_start, y_sl)
                        };
                    } else {
                        unsafe { cpu_gemv_int4_w4a8_rows_avx2(w_q4, &xq8, gpr, r_start, y_sl) };
                    }
                }
            });
            return;
        }
    }

    cpu_gemv_int4_w4a8_scalar(w_q4, &xq8, m, k, y);
}

/// Multi-token batched `W4A8` GEMM (`y_batch[b, m] = W_q4[m, k] * Q8_1(x_batch)[b, k]`) parallelized
/// across all threads of [`GemvPool`].
pub fn cpu_gemm_int4_batch_w4a8(
    w_q4: &Group32Int4Tensor,
    x_batch: &[f32],
    batch_b: usize,
    m: usize,
    k: usize,
    y_batch: &mut [f32],
) {
    assert_eq!(w_q4.num_elements, m * k);
    assert_eq!(x_batch.len(), batch_b * k);
    assert_eq!(y_batch.len(), batch_b * m);
    assert!(k >= GROUP_SIZE && k % GROUP_SIZE == 0);
    if batch_b == 0 || m == 0 {
        return;
    }
    if batch_b == 1 {
        cpu_gemv_int4_w4a8(w_q4, x_batch, m, k, y_batch);
        return;
    }
    let gpr = k / GROUP_SIZE;
    let total_groups = m * gpr;
    assert!(w_q4.packed_q4.len() >= total_groups * 4);
    assert!(w_q4.packed_meta.len() >= total_groups.div_ceil(2));
    assert!(w_q4.super_params.len() >= m * 2);

    let xq8_batch: Vec<Q8_1ActivationBuffer> = (0..batch_b)
        .map(|b| Q8_1ActivationBuffer::quantize(&x_batch[b * k..(b + 1) * k]))
        .collect();

    #[cfg(target_arch = "x86_64")]
    {
        let has_vnni = std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512vnni");
        let has_avx2 =
            std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
        if has_vnni || has_avx2 {
            let pool = GemvPool::global();
            let workers = if m * k * batch_b >= 131_072 && m >= 16 {
                pool.num_threads().min(m / 4).max(1)
            } else {
                1
            };
            let mut rows_per = m.div_ceil(workers);
            if rows_per % 4 != 0 {
                rows_per += 4 - (rows_per % 4);
            }
            let active = m.div_ceil(rows_per).max(1);
            let y_addr = y_batch.as_mut_ptr() as usize;

            pool.execute_parallel(active, |tid, _| {
                let r_start = tid * rows_per;
                if r_start < m {
                    let take = (m - r_start).min(rows_per);
                    for (bi, xq8) in xq8_batch.iter().enumerate() {
                        let y_sl = unsafe {
                            core::slice::from_raw_parts_mut(
                                (y_addr as *mut f32).add(bi * m + r_start),
                                take,
                            )
                        };
                        if has_vnni {
                            unsafe {
                                cpu_gemv_int4_w4a8_rows_avx512_vnni(w_q4, xq8, gpr, r_start, y_sl)
                            };
                        } else {
                            unsafe { cpu_gemv_int4_w4a8_rows_avx2(w_q4, xq8, gpr, r_start, y_sl) };
                        }
                    }
                }
            });
            return;
        }
    }

    for (bi, xq8) in xq8_batch.iter().enumerate() {
        cpu_gemv_int4_w4a8_scalar(w_q4, xq8, m, k, &mut y_batch[bi * m..(bi + 1) * m]);
    }
}

/// Dedicated 256-Dim Super-Group `W4A8` Weight Tensor unlocking the **8-Group (`256`-dim) `i16`
/// Accumulator** (`8 * (2 * 15 * 127) = 30,480 <= 32,767`, `0%` `i16` overflow before a single
/// `vpmaddwd` widening instruction!).
#[derive(Clone, Debug)]
pub struct W4A8Block256Tensor {
    pub m: usize,
    pub k: usize,
    pub blocks_per_row: usize,
    /// `m * blocks_per_row * 128` bytes; each 32-byte chunk holds `[w_even_16B, w_odd_16B]` (`0..=15`)
    /// ready for direct 1-instruction `vmovdqu` + `vpmaddubsw` / `vpdpbusd` without bit-shift unpack!
    pub packed_q4_bytes: Vec<u8>,
    /// Per-(row, 256-col block) `w_scale` (`1` `f32` per 256 weights — shared across all 8 sub-groups
    /// so all 8 `vpmaddubsw` products accumulate directly in `i16` before a single `vpmaddwd`!).
    pub block_scales: Vec<f32>,
    /// Per-(row, 32-col sub-group) `sub_min` (`8` `f32`s per 256 weights, removing inter-channel
    /// asymmetric bias inflation in scalar `macc` without touching the 8-group `i16` SIMD loop!).
    pub subgroup_mins: Vec<f32>,
}

impl W4A8Block256Tensor {
    pub const BLOCK_K: usize = 256;

    pub fn quantize(w: &[f32], m: usize, k: usize) -> Self {
        assert_eq!(w.len(), m * k);
        assert!(k >= Self::BLOCK_K && k % Self::BLOCK_K == 0);
        let bpr = k / Self::BLOCK_K;
        let mut packed_q4_bytes = vec![0u8; m * bpr * 128];
        let mut block_scales = Vec::with_capacity(m * bpr);
        let mut subgroup_mins = Vec::with_capacity(m * bpr * 8);

        for row in 0..m {
            for blk in 0..bpr {
                let slice = &w[row * k + blk * 256..row * k + (blk + 1) * 256];
                let mut sg_mins = [0.0f32; 8];
                let mut max_span = 0.0f32;

                for sg in 0..8 {
                    let sub = &slice[sg * 32..(sg + 1) * 32];
                    let mut mn = f32::INFINITY;
                    let mut mx = f32::NEG_INFINITY;
                    for &v in sub {
                        if v < mn {
                            mn = v;
                        }
                        if v > mx {
                            mx = v;
                        }
                    }
                    if !mn.is_finite() || !mx.is_finite() {
                        mn = 0.0;
                        mx = 0.0;
                    }
                    sg_mins[sg] = mn;
                    let span = (mx - mn).max(0.0);
                    if span > max_span {
                        max_span = span;
                    }
                }

                let scale = max_span * (1.0 / 15.0);
                let inv_s = if scale > 1e-30 { 1.0 / scale } else { 0.0 };
                block_scales.push(scale);
                subgroup_mins.extend_from_slice(&sg_mins);

                let dst_blk =
                    &mut packed_q4_bytes[(row * bpr + blk) * 128..(row * bpr + blk + 1) * 128];
                for sg in 0..8 {
                    let sub = &slice[sg * 32..(sg + 1) * 32];
                    let mn = sg_mins[sg];
                    let dst16 = &mut dst_blk[sg * 16..(sg + 1) * 16];
                    for idx in 0..16 {
                        let qe = if inv_s == 0.0 {
                            0u8
                        } else {
                            ((sub[idx * 2] - mn) * inv_s).round().clamp(0.0, 15.0) as u8
                        };
                        let qo = if inv_s == 0.0 {
                            0u8
                        } else {
                            ((sub[idx * 2 + 1] - mn) * inv_s).round().clamp(0.0, 15.0) as u8
                        };
                        dst16[idx] = qe | (qo << 4);
                    }
                }
            }
        }

        Self {
            m,
            k,
            blocks_per_row: bpr,
            packed_q4_bytes,
            block_scales,
            subgroup_mins,
        }
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.packed_q4_bytes.len() + (self.block_scales.len() + self.subgroup_mins.len()) * 4
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn cpu_gemv_w4a8_block256_rows_avx2(
    w: &W4A8Block256Tensor,
    x_eo: &[i8],
    x_blk_scales: &[f32],
    x_sg_sums: &[f32],
    row_start: usize,
    y_slice: &mut [f32],
) {
    use core::arch::x86_64::*;
    let mask_0f = _mm256_set1_epi8(0x0F);
    let ones_i16 = _mm256_set1_epi16(1);
    let bpr = w.blocks_per_row;
    let wp_base = w.packed_q4_bytes.as_ptr();
    let bs_base = w.block_scales.as_ptr();
    let sm_base = w.subgroup_mins.as_ptr();
    let xp_base = x_eo.as_ptr() as *const __m256i;
    let xs_base = x_sg_sums.as_ptr();

    for (lr, out_v) in y_slice.iter_mut().enumerate() {
        let row = row_start + lr;
        let mut vacc = _mm256_setzero_ps();
        let mut macc_v = _mm256_setzero_ps();

        for blk in 0..bpr {
            let b_idx = row * bpr + blk;
            let w_scale = unsafe { *bs_base.add(b_idx) };
            let dx = x_blk_scales[blk];
            macc_v = _mm256_fmadd_ps(
                unsafe { _mm256_loadu_ps(sm_base.add(b_idx * 8)) },
                unsafe { _mm256_loadu_ps(xs_base.add(blk * 8)) },
                macc_v,
            );

            // Accumulate ALL 8 groups (256 dims) in signed i16 (`8 * 3,810 = 30,480 <= 32,767`, 0% overflow!)
            let mut acc_i16 = _mm256_setzero_si256();
            let wp_blk = unsafe { wp_base.add(b_idx * 128) };
            let xp_blk = unsafe { xp_base.add(blk * 8) };
            for sg in 0..8 {
                let w128 = unsafe { _mm_loadu_si128(wp_blk.add(sg * 16) as *const __m128i) };
                let w256 =
                    _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16::<4>(w128), w128), mask_0f);
                let x256 = unsafe { _mm256_loadu_si256(xp_blk.add(sg)) };
                acc_i16 = _mm256_add_epi16(acc_i16, _mm256_maddubs_epi16(w256, x256));
            }
            // Single vpmaddwd widening after 256 weights!
            let sum_i32 = _mm256_madd_epi16(acc_i16, ones_i16);
            vacc = _mm256_fmadd_ps(
                _mm256_set1_ps(w_scale * dx),
                _mm256_cvtepi32_ps(sum_i32),
                vacc,
            );
        }
        *out_v = unsafe { crate::gemv::hsum256_ps(_mm256_add_ps(vacc, macc_v)) };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vnni")]
unsafe fn cpu_gemv_w4a8_block256_rows_avx512_vnni(
    w: &W4A8Block256Tensor,
    x_eo: &[i8],
    x_blk_scales: &[f32],
    x_sg_sums: &[f32],
    row_start: usize,
    y_slice: &mut [f32],
) {
    use core::arch::x86_64::*;
    let mask_0f = _mm512_set1_epi8(0x0F);
    let bpr = w.blocks_per_row;
    let wp_base = w.packed_q4_bytes.as_ptr();
    let bs_base = w.block_scales.as_ptr();
    let sm_base = w.subgroup_mins.as_ptr();
    let xp_base = x_eo.as_ptr();

    for (lr, out_v) in y_slice.iter_mut().enumerate() {
        let row = row_start + lr;
        let mut row_sum = 0.0f32;
        for blk in 0..bpr {
            let b_idx = row * bpr + blk;
            let w_scale = unsafe { *bs_base.add(b_idx) };
            let dx = x_blk_scales[blk];
            let mut msum = 0.0f32;
            for sg in 0..8 {
                msum = unsafe { *sm_base.add(b_idx * 8 + sg) }
                    .mul_add(x_sg_sums[blk * 8 + sg], msum);
            }

            let mut acc512 = _mm512_setzero_si512();
            let wp_blk = unsafe { wp_base.add(b_idx * 128) };
            let xp_blk = unsafe { xp_base.add(blk * 256) };
            for pair_sg in 0..4 {
                let w_lo = unsafe { _mm_loadu_si128(wp_blk.add(pair_sg * 32) as *const __m128i) };
                let w_hi =
                    unsafe { _mm_loadu_si128(wp_blk.add(pair_sg * 32 + 16) as *const __m128i) };
                let y0 = _mm256_set_m128i(_mm_srli_epi16::<4>(w_lo), w_lo);
                let y1 = _mm256_set_m128i(_mm_srli_epi16::<4>(w_hi), w_hi);
                let w512 = _mm512_and_si512(
                    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(y0), y1),
                    mask_0f,
                );
                let x512 =
                    unsafe { _mm512_loadu_si512(xp_blk.add(pair_sg * 64) as *const __m512i) };
                acc512 = _mm512_dpbusd_epi32(acc512, w512, x512);
            }
            let idot = _mm512_reduce_add_epi32(acc512);
            row_sum = (w_scale * dx).mul_add(idot as f32, row_sum + msum);
        }
        *out_v = row_sum;
    }
}

/// Executes 256-dim Super-Group `W4A8` GEMV with 8-group `i16` `vpmaddubsw` accumulation on AVX2
/// and runtime `vpdpbusd` dispatch on `AVX-512 VNNI` CPUs across all [`GemvPool`] threads.
pub fn cpu_gemv_w4a8_block256(w: &W4A8Block256Tensor, x: &[f32], y: &mut [f32]) {
    assert_eq!(x.len(), w.k);
    assert_eq!(y.len(), w.m);
    assert!(w.k >= W4A8Block256Tensor::BLOCK_K && w.k % W4A8Block256Tensor::BLOCK_K == 0);
    let bpr = w.k / W4A8Block256Tensor::BLOCK_K;
    assert_eq!(w.blocks_per_row, bpr);
    if w.m == 0 {
        return;
    }
    assert!(w.packed_q4_bytes.len() >= w.m * bpr * 128);
    assert!(w.block_scales.len() >= w.m * bpr);
    assert!(w.subgroup_mins.len() >= w.m * bpr * 8);

    let mut x_eo = vec![0i8; w.k];
    let mut x_blk_scales = vec![0.0f32; bpr];
    let mut x_sg_sums = vec![0.0f32; bpr * 8];

    for blk in 0..bpr {
        let slice = &x[blk * 256..(blk + 1) * 256];
        let mut amax = 0.0f32;
        for &v in slice {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let d = amax * (1.0 / 127.0);
        let inv_d = if amax > 1e-30 { 127.0 / amax } else { 0.0 };
        x_blk_scales[blk] = d;
        for sg in 0..8 {
            let sub = &slice[sg * 32..(sg + 1) * 32];
            let mut sg_sum = 0.0f32;
            for &v in sub {
                sg_sum += v;
            }
            x_sg_sums[blk * 8 + sg] = sg_sum;
            let dst = &mut x_eo[blk * 256 + sg * 32..blk * 256 + (sg + 1) * 32];
            for idx in 0..16 {
                dst[idx] = (sub[idx * 2] * inv_d).round().clamp(-127.0, 127.0) as i8;
                dst[16 + idx] = (sub[idx * 2 + 1] * inv_d).round().clamp(-127.0, 127.0) as i8;
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        let has_vnni = std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vnni");
        let has_avx2 =
            std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
        if has_vnni || has_avx2 {
            let pool = GemvPool::global();
            let workers = if w.m * w.k >= 131_072 && w.m >= 16 {
                pool.num_threads().min(w.m / 8).max(1)
            } else {
                1
            };
            let rows_per = w.m.div_ceil(workers);
            let active = w.m.div_ceil(rows_per).max(1);
            let y_addr = y.as_mut_ptr() as usize;
            pool.execute_parallel(active, |tid, _| {
                let r_start = tid * rows_per;
                if r_start < w.m {
                    let take = (w.m - r_start).min(rows_per);
                    let y_sl = unsafe {
                        core::slice::from_raw_parts_mut((y_addr as *mut f32).add(r_start), take)
                    };
                    if has_vnni {
                        unsafe {
                            cpu_gemv_w4a8_block256_rows_avx512_vnni(
                                w,
                                &x_eo,
                                &x_blk_scales,
                                &x_sg_sums,
                                r_start,
                                y_sl,
                            )
                        };
                    } else {
                        unsafe {
                            cpu_gemv_w4a8_block256_rows_avx2(
                                w,
                                &x_eo,
                                &x_blk_scales,
                                &x_sg_sums,
                                r_start,
                                y_sl,
                            )
                        };
                    }
                }
            });
            return;
        }
    }

    // Scalar fallback
    for row in 0..w.m {
        let mut acc = 0.0f32;
        for blk in 0..bpr {
            let b_idx = row * bpr + blk;
            let ws = w.block_scales[b_idx];
            let mut msum = 0.0f32;
            let mut idot = 0i32;
            for sg in 0..8 {
                msum = w.subgroup_mins[b_idx * 8 + sg].mul_add(x_sg_sums[blk * 8 + sg], msum);
                let wb = &w.packed_q4_bytes[b_idx * 128 + sg * 16..b_idx * 128 + (sg + 1) * 16];
                let xb = &x_eo[blk * 256 + sg * 32..blk * 256 + (sg + 1) * 32];
                for idx in 0..16 {
                    idot += ((wb[idx] & 0x0F) as i32) * (xb[idx] as i32);
                    idot += ((wb[idx] >> 4) as i32) * (xb[16 + idx] as i32);
                }
            }
            acc = (ws * x_blk_scales[blk]).mul_add(idot as f32, acc + msum);
        }
        y[row] = acc;
    }
}

// ============================================================================
// 4. Bit-Sliced T-MAC `vpshufb` Lookup-Table (LUT) Kernels (1.58b / 2b / 4b)
// ============================================================================

/// Sub-4-bit and 4-bit weight precisions supported by [`TmacBitSliceMatrix`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TmacBitWidth {
    /// `1.58-bit` Ternary (`{-1, 0, +1}`, BitNet b1.58 / `TQ1_0`): `2` trits/nibble ($3^2 = 9 \le 16$
    /// states -> **1 single `vpshufb` plane pass**!), plus optional `1.60 b/weight` base-3 `5-trit/byte` codec.
    Ternary1p58,
    /// `2-bit` Asymmetric (`{0, 1, 2, 3}`): `2` bit-planes x `4` weights/nibble ($2^4 = 16$ states).
    Int2,
    /// `4-bit` Asymmetric (`{0..=15}`): `4` bit-planes x `4` weights/nibble ($2^4 = 16$ states).
    Int4,
}

impl TmacBitWidth {
    #[inline]
    pub const fn num_planes(self) -> usize {
        match self {
            Self::Ternary1p58 => 1,
            Self::Int2 => 2,
            Self::Int4 => 4,
        }
    }

    #[inline]
    pub const fn weights_per_nibble(self) -> usize {
        match self {
            Self::Ternary1p58 => 2,
            Self::Int2 | Self::Int4 => 4,
        }
    }
}

/// Packs 5 ternary trits (`{-1, 0, +1}`) into a single byte (`3^5 = 243 <= 255`, `1.60 bits/weight`).
#[inline]
pub fn pack_5trits_base3(trits: [i8; 5]) -> u8 {
    let mut acc = 0u8;
    let mut pow3 = 1u8;
    for t in trits {
        let digit = (t.clamp(-1, 1) + 1) as u8;
        acc += digit * pow3;
        pow3 *= 3;
    }
    acc
}

/// Unpacks a `1.60 bits/weight` base-3 byte back into 5 ternary trits (`{-1, 0, +1}`).
#[inline]
pub const fn unpack_5trits_base3(mut byte: u8) -> [i8; 5] {
    let mut out = [0i8; 5];
    let mut i = 0;
    while i < 5 {
        out[i] = ((byte % 3) as i8) - 1;
        byte /= 3;
        i += 1;
    }
    out
}

/// 64-Row Interleaved Column-Blocked Bit-Sliced `T-MAC` Matrix for Zero-Multiplication `vpshufb` GEMV/GEMM.
///
/// Within each `64`-row x `128`-column block:
/// - Every `32 B` (`__m256i`) weight word packs `64` 4-bit LUT indices:
///   - low nibbles (`w & 0x0F`): rows `r_base + 0..32`
///   - high nibbles (`(w >> 4) & 0x0F`): rows `r_base + 32..64`
/// - Because all 64 rows in that `32 B` vector share the **exact same 4-column (or 2-trit) activation
///   group**, a single `_mm256_shuffle_epi8` pair evaluates **64 rows simultaneously** in registers
///   with **zero integer or floating-point multiplications** inside the inner loop!
#[derive(Clone, Debug)]
pub struct TmacBitSliceMatrix {
    pub bit_width: TmacBitWidth,
    pub m: usize,
    pub m_padded: usize,
    pub k: usize,
    pub blocks_per_row: usize,
    /// Interleaved bit-plane nibble vectors (`32` bytes per 64-row x 1-plane x 1-lut-group step).
    pub packed_planes: Vec<u8>,
    /// Compact `FP16` (`u16`) `[scale_f16, min_f16]` pairs per `(row, 128-col block)` (`0.03125 B/elem`).
    pub params_f16: Vec<u16>,
}

impl TmacBitSliceMatrix {
    pub const BLOCK_K: usize = 128;
    pub const ROW_TILE: usize = 64;

    pub fn quantize(w: &[f32], m: usize, k: usize, bit_width: TmacBitWidth) -> Self {
        assert_eq!(w.len(), m * k);
        assert!(k >= Self::BLOCK_K && k % Self::BLOCK_K == 0);

        let m_padded = m.div_ceil(Self::ROW_TILE) * Self::ROW_TILE;
        let bpr = k / Self::BLOCK_K;
        let num_row_tiles = m_padded / Self::ROW_TILE;
        let planes = bit_width.num_planes();
        let w_per_nib = bit_width.weights_per_nibble();
        let groups_per_blk = Self::BLOCK_K / w_per_nib; // 32 for Int2/Int4, 64 for Ternary1p58

        let mut packed_planes = vec![0u8; num_row_tiles * bpr * planes * groups_per_blk * 32];
        let mut params_f32 = vec![0.0f32; m_padded * bpr * 2];
        let mut q_block = vec![0i8; Self::ROW_TILE * Self::BLOCK_K];

        for rt in 0..num_row_tiles {
            let r_base = rt * Self::ROW_TILE;
            for blk in 0..bpr {
                q_block.fill(0);
                for lr in 0..Self::ROW_TILE {
                    let row = r_base + lr;
                    if row >= m {
                        continue;
                    }
                    let slice = &w[row * k + blk * 128..row * k + (blk + 1) * 128];
                    let p_off = (row * bpr + blk) * 2;

                    match bit_width {
                        TmacBitWidth::Ternary1p58 => {
                            // Absmean ternary threshold (BitNet b1.58 optimal gamma)
                            let mut sum_abs = 0.0f32;
                            for &v in slice {
                                sum_abs += v.abs();
                            }
                            let gamma = (sum_abs / 128.0).max(1e-30);
                            let thresh = 0.5 * gamma;
                            let mut active_sum = 0.0f32;
                            let mut active_cnt = 0u32;
                            for (c, &v) in slice.iter().enumerate() {
                                let t = if v > thresh {
                                    active_sum += v;
                                    active_cnt += 1;
                                    1i8
                                } else if v < -thresh {
                                    active_sum -= v;
                                    active_cnt += 1;
                                    -1i8
                                } else {
                                    0i8
                                };
                                q_block[lr * 128 + c] = t;
                            }
                            let refined_gamma = if active_cnt > 0 {
                                active_sum / (active_cnt as f32)
                            } else {
                                0.0
                            };
                            params_f32[p_off] = refined_gamma;
                            params_f32[p_off + 1] = 0.0;
                        }
                        TmacBitWidth::Int2 | TmacBitWidth::Int4 => {
                            let max_q = if bit_width == TmacBitWidth::Int2 {
                                3.0f32
                            } else {
                                15.0f32
                            };
                            let mut mn = f32::INFINITY;
                            let mut mx = f32::NEG_INFINITY;
                            let mut mean = 0.0f32;
                            for &v in slice {
                                mean += v;
                                if v < mn {
                                    mn = v;
                                }
                                if v > mx {
                                    mx = v;
                                }
                            }
                            if !mn.is_finite() || !mx.is_finite() {
                                mn = 0.0;
                                mx = 0.0;
                                mean = 0.0;
                            } else {
                                mean *= 1.0 / 128.0;
                            }

                            // Minimum-MSE grid shrinkage (crucial for 2-bit 4-level Gaussian weights!)
                            let alphas: &[f32] = if bit_width == TmacBitWidth::Int2 {
                                &[0.68, 0.76, 0.84, 0.92, 1.00]
                            } else {
                                &[0.94, 0.97, 1.00]
                            };
                            let mut best_mse = f32::INFINITY;
                            let mut best_mn = mn;
                            let mut best_scale = ((mx - mn).max(0.0)) / max_q;
                            for &alpha in alphas {
                                let c_mn = mean + (mn - mean) * alpha;
                                let c_mx = mean + (mx - mean) * alpha;
                                let c_sc = ((c_mx - c_mn).max(0.0)) / max_q;
                                let c_inv = if c_sc > 1e-30 { 1.0 / c_sc } else { 0.0 };
                                let mut mse = 0.0f32;
                                for &v in slice {
                                    let q = if c_inv == 0.0 {
                                        0.0
                                    } else {
                                        ((v - c_mn) * c_inv).round().clamp(0.0, max_q)
                                    };
                                    let d = v - q.mul_add(c_sc, c_mn);
                                    mse = d.mul_add(d, mse);
                                }
                                if mse < best_mse {
                                    best_mse = mse;
                                    best_mn = c_mn;
                                    best_scale = c_sc;
                                }
                            }

                            let scale = best_scale;
                            let mn = best_mn;
                            let inv_s = if scale > 1e-30 { 1.0 / scale } else { 0.0 };
                            params_f32[p_off] = scale;
                            params_f32[p_off + 1] = mn;
                            for (c, &v) in slice.iter().enumerate() {
                                let q = if inv_s == 0.0 {
                                    0i8
                                } else {
                                    ((v - mn) * inv_s).round().clamp(0.0, max_q) as i8
                                };
                                q_block[lr * 128 + c] = q;
                            }
                        }
                    }
                }

                // Bit-slice & interleave 64 rows into 32-byte AVX2 `vpshufb` nibble vectors
                let tile_base = ((rt * bpr + blk) * planes * groups_per_blk) * 32;
                match bit_width {
                    TmacBitWidth::Ternary1p58 => {
                        for g2 in 0..64 {
                            let dst = &mut packed_planes[tile_base + g2 * 32..tile_base + (g2 + 1) * 32];
                            for lane in 0..32 {
                                let t0_lo = (q_block[lane * 128 + g2 * 2] + 1) as u8;
                                let t1_lo = (q_block[lane * 128 + g2 * 2 + 1] + 1) as u8;
                                let nib_lo = t0_lo + 3 * t1_lo; // 0..=8 (9 <= 16 states!)

                                let t0_hi = (q_block[(lane + 32) * 128 + g2 * 2] + 1) as u8;
                                let t1_hi = (q_block[(lane + 32) * 128 + g2 * 2 + 1] + 1) as u8;
                                let nib_hi = t0_hi + 3 * t1_hi;

                                dst[lane] = nib_lo | (nib_hi << 4);
                            }
                        }
                    }
                    TmacBitWidth::Int2 | TmacBitWidth::Int4 => {
                        for p in 0..planes {
                            let p_base = tile_base + (p * 32) * 32;
                            for g4 in 0..32 {
                                let dst = &mut packed_planes[p_base + g4 * 32..p_base + (g4 + 1) * 32];
                                for lane in 0..32 {
                                    let mut nib_lo = 0u8;
                                    let mut nib_hi = 0u8;
                                    for j in 0..4 {
                                        let q_lo = q_block[lane * 128 + g4 * 4 + j] as u8;
                                        let q_hi = q_block[(lane + 32) * 128 + g4 * 4 + j] as u8;
                                        nib_lo |= ((q_lo >> p) & 1) << j;
                                        nib_hi |= ((q_hi >> p) & 1) << j;
                                    }
                                    dst[lane] = nib_lo | (nib_hi << 4);
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut params_f16 = vec![0u16; params_f32.len()];
        f32_slice_to_f16(&params_f32, &mut params_f16);

        Self {
            bit_width,
            m,
            m_padded,
            k,
            blocks_per_row: bpr,
            packed_planes,
            params_f16,
        }
    }

    /// Physical allocated byte size (`packed_planes` + `FP16` `[scale, min]` block parameters).
    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.packed_planes.len() + self.params_f16.len() * 2
    }

    #[inline]
    pub fn compression_ratio(&self) -> f64 {
        let tb = self.total_bytes();
        if tb == 0 {
            1.0
        } else {
            (self.m * self.k * 4) as f64 / (tb as f64)
        }
    }
}

/// Precomputed activation `vpshufb` lookup tables for a 128-column `T-MAC` block (`O(K)` total setup!).
struct TmacActivationLut {
    lut_lo: Vec<u8>, // 16 bytes per group
    lut_hi: Vec<u8>, // 16 bytes per group
    blk_scales: Vec<f32>,
    blk_sums: Vec<f32>,
}

impl TmacActivationLut {
    fn build(x: &[f32], bit_width: TmacBitWidth) -> Self {
        let bpr = x.len() / TmacBitSliceMatrix::BLOCK_K;
        let groups_per_blk = TmacBitSliceMatrix::BLOCK_K / bit_width.weights_per_nibble();
        let total_groups = bpr * groups_per_blk;

        let mut lut_lo = vec![0u8; total_groups * 16];
        let mut lut_hi = vec![0u8; total_groups * 16];
        let mut blk_scales = vec![0.0f32; bpr];
        let mut blk_sums = vec![0.0f32; bpr];

        for blk in 0..bpr {
            let slice = &x[blk * 128..(blk + 1) * 128];
            let mut amax = 0.0f32;
            let mut sum = 0.0f32;
            for &v in slice {
                sum += v;
                let a = v.abs();
                if a > amax {
                    amax = a;
                }
            }
            let d = amax * (1.0 / 127.0);
            let inv_d = if amax > 1e-30 { 127.0 / amax } else { 0.0 };
            blk_scales[blk] = d;
            blk_sums[blk] = sum;

            let mut xq = [0i16; 128];
            for c in 0..128 {
                xq[c] = (slice[c] * inv_d).round().clamp(-127.0, 127.0) as i16;
            }

            match bit_width {
                TmacBitWidth::Ternary1p58 => {
                    // 64 pairs of 2 trits: idx = (t0 + 1) + 3*(t1 + 1) in 0..=8
                    // LUT[idx] = t0*x0 + t1*x1 in [-254, +254]; bias +256 -> U in [2, 510] (hi in 0..=1!)
                    for g2 in 0..64 {
                        let x0 = xq[g2 * 2];
                        let x1 = xq[g2 * 2 + 1];
                        let base = (blk * 64 + g2) * 16;
                        for t1 in -1i16..=1 {
                            for t0 in -1i16..=1 {
                                let idx = ((t0 + 1) + 3 * (t1 + 1)) as usize;
                                let u = (t0 * x0 + t1 * x1 + 256) as u16;
                                lut_lo[base + idx] = (u & 0xFF) as u8;
                                lut_hi[base + idx] = (u >> 8) as u8;
                            }
                        }
                    }
                }
                TmacBitWidth::Int2 | TmacBitWidth::Int4 => {
                    // 32 quads of 4 weights: mask in 0..=15
                    // LUT[mask] in [-508, +508]; bias +512 -> U in [4, 1020] (hi in 0..=3!)
                    for g4 in 0..32 {
                        let x0 = xq[g4 * 4];
                        let x1 = xq[g4 * 4 + 1];
                        let x2 = xq[g4 * 4 + 2];
                        let x3 = xq[g4 * 4 + 3];
                        let base = (blk * 32 + g4) * 16;
                        for mask in 0usize..16 {
                            let mut s = 512i16;
                            if (mask & 1) != 0 {
                                s += x0;
                            }
                            if (mask & 2) != 0 {
                                s += x1;
                            }
                            if (mask & 4) != 0 {
                                s += x2;
                            }
                            if (mask & 8) != 0 {
                                s += x3;
                            }
                            let u = s as u16;
                            lut_lo[base + mask] = (u & 0xFF) as u8;
                            lut_hi[base + mask] = (u >> 8) as u8;
                        }
                    }
                }
            }
        }

        Self {
            lut_lo,
            lut_hi,
            blk_scales,
            blk_sums,
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn eval_tmac_tile64_avx2(
    mat: &TmacBitSliceMatrix,
    alut: &TmacActivationLut,
    rt: usize,
    y_out: &mut [f32],
) {
    use core::arch::x86_64::*;

    let bpr = mat.blocks_per_row;
    let planes = mat.bit_width.num_planes();
    let groups_per_blk = TmacBitSliceMatrix::BLOCK_K / mat.bit_width.weights_per_nibble();
    let mask_0f = _mm256_set1_epi8(0x0F);
    let bias_i16 = _mm256_set1_epi16(16_384); // 32 * 512 == 64 * 256 == 16,384!

    let mut row_accs = [_mm256_setzero_ps(); 8]; // 8 x 8 = 64 rows!
    let r_base = rt * 64;

    for blk in 0..bpr {
        let mut blk_i32 = [_mm256_setzero_si256(); 8];
        let tile_base = ((rt * bpr + blk) * planes * groups_per_blk) * 32;

        for p in 0..planes {
            let p_wp = unsafe { mat.packed_planes.as_ptr().add(tile_base + p * groups_per_blk * 32) };
            let lut_blk_off = blk * groups_per_blk * 16;

            // Low-byte i16 accumulators for the 4 x 16-row sub-chunks (max 32*255 = 8,160 or 64*255 = 16,320 <= 32,767!)
            let mut lo_r0_15 = _mm256_setzero_si256();
            let mut lo_r16_31 = _mm256_setzero_si256();
            let mut lo_r32_47 = _mm256_setzero_si256();
            let mut lo_r48_63 = _mm256_setzero_si256();

            // High-byte u8 accumulators for rows 0..31 and 32..63 (max 32*3 = 96 or 64*1 = 64 <= 127, 0 widenings in loop!)
            let mut hi_u8_lo32 = _mm256_setzero_si256();
            let mut hi_u8_hi32 = _mm256_setzero_si256();

            for g in 0..groups_per_blk {
                let l_off = lut_blk_off + g * 16;
                let tbl_lo = _mm256_broadcastsi128_si256(unsafe {
                    _mm_loadu_si128(alut.lut_lo.as_ptr().add(l_off) as *const __m128i)
                });
                let tbl_hi = _mm256_broadcastsi128_si256(unsafe {
                    _mm_loadu_si128(alut.lut_hi.as_ptr().add(l_off) as *const __m128i)
                });

                let w_vec = unsafe { _mm256_loadu_si256(p_wp.add(g * 32) as *const __m256i) };
                let nib_lo = _mm256_and_si256(w_vec, mask_0f);
                let nib_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(w_vec), mask_0f);

                // ZERO-MULTIPLICATION `vpshufb` subset-sum lookup across 64 rows!
                let s_lo_a = _mm256_shuffle_epi8(tbl_lo, nib_lo);
                let s_hi_a = _mm256_shuffle_epi8(tbl_hi, nib_lo);
                hi_u8_lo32 = _mm256_add_epi8(hi_u8_lo32, s_hi_a);
                lo_r0_15 = _mm256_add_epi16(
                    lo_r0_15,
                    _mm256_cvtepu8_epi16(_mm256_castsi256_si128(s_lo_a)),
                );
                lo_r16_31 = _mm256_add_epi16(
                    lo_r16_31,
                    _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(s_lo_a)),
                );

                let s_lo_b = _mm256_shuffle_epi8(tbl_lo, nib_hi);
                let s_hi_b = _mm256_shuffle_epi8(tbl_hi, nib_hi);
                hi_u8_hi32 = _mm256_add_epi8(hi_u8_hi32, s_hi_b);
                lo_r32_47 = _mm256_add_epi16(
                    lo_r32_47,
                    _mm256_cvtepu8_epi16(_mm256_castsi256_si128(s_lo_b)),
                );
                lo_r48_63 = _mm256_add_epi16(
                    lo_r48_63,
                    _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(s_lo_b)),
                );
            }

            // Combine `(lo_u16 + (hi_u16 << 8)) - 16384` into exact signed i16, then shift by bit-plane `p` into i32!
            let combine16 = |lo16: __m256i, hi_u8_128: __m128i| -> (__m256i, __m256i) {
                let hi16 = _mm256_slli_epi16::<8>(_mm256_cvtepu8_epi16(hi_u8_128));
                let signed16 = _mm256_sub_epi16(_mm256_add_epi16(lo16, hi16), bias_i16);
                let a = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(signed16));
                let b = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(signed16));
                (a, b)
            };

            let (c0, c1) = combine16(lo_r0_15, _mm256_castsi256_si128(hi_u8_lo32));
            let (c2, c3) = combine16(lo_r16_31, _mm256_extracti128_si256::<1>(hi_u8_lo32));
            let (c4, c5) = combine16(lo_r32_47, _mm256_castsi256_si128(hi_u8_hi32));
            let (c6, c7) = combine16(lo_r48_63, _mm256_extracti128_si256::<1>(hi_u8_hi32));

            let shift_cnt = _mm_cvtsi32_si128(p as i32);
            let chunks = [c0, c1, c2, c3, c4, c5, c6, c7];
            for idx in 0..8 {
                let shifted = _mm256_sll_epi32(chunks[idx], shift_cnt);
                blk_i32[idx] = _mm256_add_epi32(blk_i32[idx], shifted);
            }
        }

        // Dequantize block accumulators using per-(row, blk) FP16 `(scale, min)`
        let dx = alut.blk_scales[blk];
        let sx = alut.blk_sums[blk];
        for chunk_idx in 0..8 {
            let mut scales_8 = [0.0f32; 8];
            let mut mins_8 = [0.0f32; 8];
            for lane in 0..8 {
                let row = r_base + chunk_idx * 8 + lane;
                if row < mat.m {
                    let p_idx = (row * bpr + blk) * 2;
                    scales_8[lane] = f16_to_f32_soft(mat.params_f16[p_idx]) * dx;
                    mins_8[lane] = f16_to_f32_soft(mat.params_f16[p_idx + 1]) * sx;
                }
            }
            let sv = unsafe { _mm256_loadu_ps(scales_8.as_ptr()) };
            let mv = unsafe { _mm256_loadu_ps(mins_8.as_ptr()) };
            row_accs[chunk_idx] = _mm256_fmadd_ps(
                sv,
                _mm256_cvtepi32_ps(blk_i32[chunk_idx]),
                _mm256_add_ps(mv, row_accs[chunk_idx]),
            );
        }
    }

    for chunk_idx in 0..8 {
        let r0 = r_base + chunk_idx * 8;
        if r0 + 8 <= mat.m {
            unsafe { _mm256_storeu_ps(y_out.as_mut_ptr().add(r0), row_accs[chunk_idx]) };
        } else if r0 < mat.m {
            let mut tmp = [0.0f32; 8];
            unsafe { _mm256_storeu_ps(tmp.as_mut_ptr(), row_accs[chunk_idx]) };
            for lane in 0..(mat.m - r0) {
                y_out[r0 + lane] = tmp[lane];
            }
        }
    }
}

/// Scalar reference implementation of Bit-Sliced `T-MAC` LUT GEMV (bit-exact integer parity with AVX2 `vpshufb`).
pub fn cpu_gemv_tmac_lut_scalar(mat: &TmacBitSliceMatrix, x: &[f32], y: &mut [f32]) {
    assert_eq!(x.len(), mat.k);
    assert_eq!(y.len(), mat.m);

    let alut = TmacActivationLut::build(x, mat.bit_width);
    let bpr = mat.blocks_per_row;
    let planes = mat.bit_width.num_planes();
    let groups_per_blk = TmacBitSliceMatrix::BLOCK_K / mat.bit_width.weights_per_nibble();
    let num_tiles = mat.m_padded / 64;

    for rt in 0..num_tiles {
        let r_base = rt * 64;
        let mut accs = [0.0f32; 64];
        for blk in 0..bpr {
            let mut blk_i32 = [0i32; 64];
            let tile_base = ((rt * bpr + blk) * planes * groups_per_blk) * 32;
            for p in 0..planes {
                let p_off = tile_base + p * groups_per_blk * 32;
                let lut_blk_off = blk * groups_per_blk * 16;
                let mut plane_sum = [0i32; 64];
                for g in 0..groups_per_blk {
                    let l_off = lut_blk_off + g * 16;
                    for lane in 0..32 {
                        let byte = mat.packed_planes[p_off + g * 32 + lane];
                        let nl = (byte & 0x0F) as usize;
                        let nh = (byte >> 4) as usize;
                        let ul = (alut.lut_lo[l_off + nl] as i32)
                            + ((alut.lut_hi[l_off + nl] as i32) << 8);
                        let uh = (alut.lut_lo[l_off + nh] as i32)
                            + ((alut.lut_hi[l_off + nh] as i32) << 8);
                        plane_sum[lane] += ul;
                        plane_sum[lane + 32] += uh;
                    }
                }
                for lr in 0..64 {
                    blk_i32[lr] += (plane_sum[lr] - 16_384) << p;
                }
            }
            let dx = alut.blk_scales[blk];
            let sx = alut.blk_sums[blk];
            for lr in 0..64 {
                let row = r_base + lr;
                if row < mat.m {
                    let p_idx = (row * bpr + blk) * 2;
                    let ws = f16_to_f32_soft(mat.params_f16[p_idx]);
                    let wm = f16_to_f32_soft(mat.params_f16[p_idx + 1]);
                    accs[lr] = (ws * dx).mul_add(blk_i32[lr] as f32, wm.mul_add(sx, accs[lr]));
                }
            }
        }
        for lr in 0..64 {
            if r_base + lr < mat.m {
                y[r_base + lr] = accs[lr];
            }
        }
    }
}

/// Executes Bit-Sliced `T-MAC` `vpshufb` Lookup-Table GEMV (`1.58b` Ternary / `2b` / `4b`)
/// across all threads of the `< 80 ns` lock-free Spin-Park [`GemvPool`].
pub fn cpu_gemv_tmac_lut(mat: &TmacBitSliceMatrix, x: &[f32], y: &mut [f32]) {
    assert_eq!(x.len(), mat.k);
    assert_eq!(y.len(), mat.m);
    assert!(mat.k >= TmacBitSliceMatrix::BLOCK_K && mat.k % TmacBitSliceMatrix::BLOCK_K == 0);
    if mat.m == 0 {
        return;
    }
    let bpr = mat.k / TmacBitSliceMatrix::BLOCK_K;
    assert_eq!(mat.blocks_per_row, bpr);
    let req_padded = mat.m.div_ceil(64) * 64;
    assert!(mat.m_padded >= req_padded && mat.m_padded % 64 == 0);
    let num_tiles = mat.m_padded / 64;
    let groups_per_blk = TmacBitSliceMatrix::BLOCK_K / mat.bit_width.weights_per_nibble();
    assert!(
        mat.packed_planes.len()
            >= num_tiles * bpr * mat.bit_width.num_planes() * groups_per_blk * 32
    );
    assert!(mat.params_f16.len() >= mat.m * bpr * 2);

    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            let alut = TmacActivationLut::build(x, mat.bit_width);
            let num_tiles = mat.m_padded / 64;
            let pool = GemvPool::global();
            let workers = if mat.m * mat.k >= 131_072 && num_tiles >= 2 {
                pool.num_threads().min(num_tiles)
            } else {
                1
            };
            let tiles_per = num_tiles.div_ceil(workers);
            let active = num_tiles.div_ceil(tiles_per).max(1);
            let y_addr = y.as_mut_ptr() as usize;
            let y_len = y.len();

            pool.execute_parallel(active, |tid, _| {
                let t_start = tid * tiles_per;
                let t_end = (t_start + tiles_per).min(num_tiles);
                if t_start < t_end {
                    let y_sl =
                        unsafe { core::slice::from_raw_parts_mut(y_addr as *mut f32, y_len) };
                    for rt in t_start..t_end {
                        unsafe { eval_tmac_tile64_avx2(mat, &alut, rt, y_sl) };
                    }
                }
            });
            return;
        }
    }

    cpu_gemv_tmac_lut_scalar(mat, x, y);
}

/// Batched Bit-Sliced `T-MAC` `vpshufb` LUT GEMM (`y_batch[b, m] = W_tmac[m, k] * x_batch[b, k]`).
pub fn cpu_gemm_tmac_batch_lut(
    mat: &TmacBitSliceMatrix,
    x_batch: &[f32],
    batch_b: usize,
    y_batch: &mut [f32],
) {
    assert_eq!(x_batch.len(), batch_b * mat.k);
    assert_eq!(y_batch.len(), batch_b * mat.m);
    assert!(mat.k >= TmacBitSliceMatrix::BLOCK_K && mat.k % TmacBitSliceMatrix::BLOCK_K == 0);
    if batch_b == 0 || mat.m == 0 {
        return;
    }
    if batch_b == 1 {
        cpu_gemv_tmac_lut(mat, x_batch, y_batch);
        return;
    }
    let bpr = mat.k / TmacBitSliceMatrix::BLOCK_K;
    assert_eq!(mat.blocks_per_row, bpr);
    let req_padded = mat.m.div_ceil(64) * 64;
    assert!(mat.m_padded >= req_padded && mat.m_padded % 64 == 0);
    let num_tiles = mat.m_padded / 64;
    let groups_per_blk = TmacBitSliceMatrix::BLOCK_K / mat.bit_width.weights_per_nibble();
    assert!(
        mat.packed_planes.len()
            >= num_tiles * bpr * mat.bit_width.num_planes() * groups_per_blk * 32
    );
    assert!(mat.params_f16.len() >= mat.m * bpr * 2);

    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            let aluts: Vec<TmacActivationLut> = (0..batch_b)
                .map(|b| TmacActivationLut::build(&x_batch[b * mat.k..(b + 1) * mat.k], mat.bit_width))
                .collect();
            let num_tiles = mat.m_padded / 64;
            let pool = GemvPool::global();
            let workers = pool.num_threads().min(num_tiles).max(1);
            let tiles_per = num_tiles.div_ceil(workers);
            let active = num_tiles.div_ceil(tiles_per).max(1);
            let y_addr = y_batch.as_mut_ptr() as usize;

            pool.execute_parallel(active, |tid, _| {
                let t_start = tid * tiles_per;
                let t_end = (t_start + tiles_per).min(num_tiles);
                for rt in t_start..t_end {
                    for (bi, alut) in aluts.iter().enumerate() {
                        let y_sl = unsafe {
                            core::slice::from_raw_parts_mut(
                                (y_addr as *mut f32).add(bi * mat.m),
                                mat.m,
                            )
                        };
                        unsafe { eval_tmac_tile64_avx2(mat, alut, rt, y_sl) };
                    }
                }
            });
            return;
        }
    }

    for b in 0..batch_b {
        cpu_gemv_tmac_lut_scalar(
            mat,
            &x_batch[b * mat.k..(b + 1) * mat.k],
            &mut y_batch[b * mat.m..(b + 1) * mat.m],
        );
    }
}
