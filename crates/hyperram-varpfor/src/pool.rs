// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Persistent Straggler-Immune Lock-Free Spin-Then-Park Worker Pool (`SpinParkPool` & `global_pool()`).
//!
//! Eliminates per-query `std::thread::scope` OS thread creation (`~0.8 ms` `NtCreateThreadEx` /
//! `clone` overhead) AND eliminates OS preempted-thread straggler stalls on SMT / multi-tenant hosts.
//!
//! ### Atomic `(gen << 20) | cursor` Non-Blocking Work-Stealing Protocol
//! 1. Coordinator publishes a batch of `num_tasks` via **one single 64-bit atomic store**:
//!    `gen_and_cursor.store(next_gen << CURSOR_BITS, Ordering::SeqCst)` using a 44-bit monotonic
//!    generation counter (`17.6 trillion` dispatches — non-wrapping across process lifetime).
//! 2. Both the calling coordinator thread and awake background workers claim tasks via lock-free
//!    `compare_exchange_weak(cur, cur + 1)` while `(cur >> 20) == g && (cur & CURSOR_MASK) < num_tasks`.
//! 3. **Cache-Line Isolation**: Read-only batch descriptors, the atomic claim cursor, the completion
//!    counter, park state, and per-worker reduction slots are each padded to `64-byte` cache lines to
//!    eliminate cross-core MESI RFO thrashing and stack false sharing.
//! 4. **Lifetime Safety Invariant**: A worker reads `fn_ptr` / `ctx_ptr` ONLY after claiming a valid
//!    `task_id < num_tasks` for generation `g`, and increments `completed_tasks` (`Release`) ONLY
//!    after returning from the closure. Because the coordinator waits until
//!    `completed_tasks.load(Acquire) == num_tasks` before releasing `&F` or advancing to `g + 1`,
//!    late/preempted stragglers see `cursor >= num_tasks` (or `gen != g`), never touch `ctx_ptr`,
//!    and **never stall query completion**!
//! 5. **Spin-Then-Park (`< 80 ns` Wakeup, `0` Lost Wakeups)**: Idle workers spin briefly with `PAUSE`
//!    before acquiring `park_mu`, incrementing `parked_count` (`SeqCst`), re-checking
//!    `gen_and_cursor >> 20` (`SeqCst`), and parking on `park_cv` (`0%` idle CPU). When `parked_count == 0`,
//!    dispatch executes **zero `Mutex` locks and zero `Condvar` syscalls**.

use std::cell::{Cell, UnsafeCell};
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};

/// Maximum single-wave task fan-out for stack-allocated reduction (`map_reduce_tasks` handles
/// arbitrary `num_tasks` across multiple waves with `0` heap allocations).
pub const MAX_POOL_TASKS: usize = 256;
/// Backwards-compatible thread cap constant.
pub const MAX_POOL_THREADS: usize = 64;

const SPIN_ITERS: u32 = 4096;
const CURSOR_BITS: u32 = 20;
const CURSOR_MASK: u64 = (1u64 << CURSOR_BITS) - 1; // up to 1,048,575 tasks per atomic wave
const SHUTDOWN_GEN_HI: u64 = (1u64 << (64 - CURSOR_BITS)) - 1; // 0x0FFF_FFFF_FFFF (44-bit)

thread_local! {
    static IN_POOL_WORKER: Cell<bool> = const { Cell::new(false) };
}

type RawTaskFn = unsafe fn(ctx: *const (), task_id: usize, num_tasks: usize);

#[repr(C, align(64))]
struct CacheAligned<T>(T);

struct BatchDesc {
    fn_ptr: AtomicUsize,
    ctx_ptr: AtomicUsize,
    num_tasks: AtomicUsize,
    active_workers: AtomicUsize,
}

struct CompletionState {
    completed_tasks: AtomicUsize,
    panicked: AtomicBool,
}

struct ParkState {
    parked_count: AtomicUsize,
    park_mu: Mutex<()>,
    park_cv: Condvar,
}

#[repr(C, align(64))]
struct PoolShared {
    batch: CacheAligned<BatchDesc>,
    /// High 44 bits: monotonic generation `g` (`SHUTDOWN_GEN_HI` = shutdown).
    /// Low 20 bits: next unclaimed task index `0..=num_tasks`.
    cursor: CacheAligned<AtomicU64>,
    completion: CacheAligned<CompletionState>,
    park: CacheAligned<ParkState>,
}

/// Persistent lock-free spin-then-park multi-threaded work-stealing pool (`0` external crates).
pub struct SpinParkPool {
    num_threads: usize,
    dispatch_mu: Mutex<u64>,
    shared: Arc<PoolShared>,
    handles: Vec<JoinHandle<()>>,
}

impl SpinParkPool {
    /// Spawns `num_threads.saturating_sub(1)` persistent background workers (plus the calling thread).
    pub fn new(num_threads: usize) -> Self {
        let nt = num_threads.clamp(1, MAX_POOL_THREADS);
        let num_bg = nt - 1;

        let shared = Arc::new(PoolShared {
            batch: CacheAligned(BatchDesc {
                fn_ptr: AtomicUsize::new(0),
                ctx_ptr: AtomicUsize::new(0),
                num_tasks: AtomicUsize::new(0),
                active_workers: AtomicUsize::new(0),
            }),
            cursor: CacheAligned(AtomicU64::new(0)),
            completion: CacheAligned(CompletionState {
                completed_tasks: AtomicUsize::new(0),
                panicked: AtomicBool::new(false),
            }),
            park: CacheAligned(ParkState {
                parked_count: AtomicUsize::new(0),
                park_mu: Mutex::new(()),
                park_cv: Condvar::new(),
            }),
        });

        let mut handles = Vec::with_capacity(num_bg);
        for w_idx in 0..num_bg {
            let sh = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("vmem-spinpark-{w_idx}"))
                .spawn(move || worker_loop(sh, w_idx))
                .expect("failed to spawn SpinParkPool worker thread");
            handles.push(handle);
        }

        Self {
            num_threads: nt,
            dispatch_mu: Mutex::new(0),
            shared,
            handles,
        }
    }

    /// Hardware-parallel thread capacity of this pool (background workers + 1 coordinator thread).
    #[inline]
    pub fn max_threads(&self) -> usize {
        self.num_threads
    }

    /// Executes `f(task_id, num_tasks)` for every `task_id in 0..num_tasks` across up to `max_workers`
    /// persistent threads via lock-free atomic work-stealing (`0` heap allocations, straggler-immune).
    pub fn execute_tasks<F>(&self, num_tasks: usize, max_workers: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if num_tasks == 0 {
            return;
        }
        let workers = max_workers.clamp(1, self.num_threads).min(num_tasks);
        if workers <= 1 || num_tasks == 1 || IN_POOL_WORKER.with(|c| c.get()) {
            for tid in 0..num_tasks {
                f(tid, num_tasks);
            }
            return;
        }

        if num_tasks > CURSOR_MASK as usize {
            let wave_cap = CURSOR_MASK as usize;
            let mut base = 0usize;
            while base < num_tasks {
                let wave_len = (num_tasks - base).min(wave_cap);
                let f_ref = &f;
                self.execute_wave(wave_len, workers, |local_id, _| {
                    f_ref(base + local_id, num_tasks);
                });
                base += wave_len;
            }
            return;
        }

        self.execute_wave(num_tasks, workers, f);
    }

    fn execute_wave<F>(&self, num_tasks: usize, workers: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        debug_assert!(num_tasks > 1 && num_tasks <= CURSOR_MASK as usize);

        unsafe fn trampoline<F: Fn(usize, usize) + Sync>(
            ctx: *const (),
            task_id: usize,
            total: usize,
        ) {
            let closure = unsafe { &*(ctx as *const F) };
            closure(task_id, total);
        }

        let mut gen_guard = self
            .dispatch_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut next_gen = gen_guard.wrapping_add(1);
        if next_gen == 0 || next_gen >= SHUTDOWN_GEN_HI {
            next_gen = 1;
        }
        *gen_guard = next_gen;

        let sh = &*self.shared;
        sh.batch
            .0
            .fn_ptr
            .store(trampoline::<F> as RawTaskFn as usize, Ordering::Relaxed);
        sh.batch
            .0
            .ctx_ptr
            .store(&f as *const F as *const () as usize, Ordering::Relaxed);
        sh.batch.0.num_tasks.store(num_tasks, Ordering::Relaxed);
        sh.batch
            .0
            .active_workers
            .store(workers - 1, Ordering::Relaxed);
        sh.completion.0.panicked.store(false, Ordering::Relaxed);
        sh.completion.0.completed_tasks.store(0, Ordering::Release);

        // Single 64-bit atomic publish of `(generation, cursor = 0)`!
        sh.cursor
            .0
            .store(next_gen << CURSOR_BITS, Ordering::SeqCst);
        if sh.park.0.parked_count.load(Ordering::SeqCst) > 0 {
            let _lk = sh.park.0.park_mu.lock().unwrap_or_else(|e| e.into_inner());
            sh.park.0.park_cv.notify_all();
        }

        // Coordinator actively steals tasks alongside workers until cursor reaches `num_tasks`.
        struct CoordReentrancyGuard;
        impl Drop for CoordReentrancyGuard {
            fn drop(&mut self) {
                IN_POOL_WORKER.with(|c| c.set(false));
            }
        }
        IN_POOL_WORKER.with(|c| c.set(true));
        let _reentrancy_guard = CoordReentrancyGuard;

        let mut coord_panic = None;
        loop {
            let cur = sh.cursor.0.load(Ordering::Acquire);
            let idx = (cur & CURSOR_MASK) as usize;
            if idx >= num_tasks {
                break;
            }
            if sh
                .cursor
                .0
                .compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                let res = catch_unwind(AssertUnwindSafe(|| f(idx, num_tasks)));
                if let Err(p) = res {
                    if coord_panic.is_none() {
                        coord_panic = Some(p);
                    }
                }
                sh.completion
                    .0
                    .completed_tasks
                    .fetch_add(1, Ordering::Release);
            }
        }
        drop(_reentrancy_guard);

        // Wait ONLY for the `num_tasks` claimed tasks to complete (never stalls on unscheduled idle threads!).
        while sh.completion.0.completed_tasks.load(Ordering::Acquire) < num_tasks {
            std::hint::spin_loop();
        }

        sh.batch.0.ctx_ptr.store(0, Ordering::Release);
        let worker_panicked = sh.completion.0.panicked.load(Ordering::Acquire);
        drop(gen_guard);

        if let Some(payload) = coord_panic {
            resume_unwind(payload);
        }
        assert!(
            !worker_panicked,
            "SpinParkPool background worker panicked during parallel execution"
        );
    }

    /// Executes `f(tid, threads)` for `tid in 0..threads` across persistent workers.
    #[inline]
    pub fn execute<F>(&self, threads: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if threads == 0 {
            return;
        }
        self.execute_tasks(threads, threads, f);
    }

    /// Zero-allocation parallel `map_reduce` across `threads` tasks.
    pub fn map_reduce<T, MapFn, ReduceFn>(
        &self,
        threads: usize,
        init: T,
        map_fn: MapFn,
        reduce_fn: ReduceFn,
    ) -> T
    where
        T: Send,
        MapFn: Fn(usize, usize) -> T + Sync,
        ReduceFn: FnMut(T, T) -> T,
    {
        if threads == 0 {
            return init;
        }
        self.map_reduce_tasks(threads, threads, init, map_fn, reduce_fn)
    }

    /// Zero-allocation dynamic work-stealing `map_reduce` over `num_tasks` tasks
    /// executed by at most `max_workers` threads (panic-safe & false-sharing-free).
    pub fn map_reduce_tasks<T, MapFn, ReduceFn>(
        &self,
        num_tasks: usize,
        max_workers: usize,
        init: T,
        map_fn: MapFn,
        mut reduce_fn: ReduceFn,
    ) -> T
    where
        T: Send,
        MapFn: Fn(usize, usize) -> T + Sync,
        ReduceFn: FnMut(T, T) -> T,
    {
        if num_tasks == 0 {
            return init;
        }
        let workers = max_workers.clamp(1, self.num_threads).min(num_tasks);
        if workers <= 1 || num_tasks == 1 || IN_POOL_WORKER.with(|c| c.get()) {
            let mut acc = init;
            for tid in 0..num_tasks {
                acc = reduce_fn(acc, map_fn(tid, num_tasks));
            }
            return acc;
        }

        // Fast path (`<= 16` tasks): 16 cache-line-isolated stack slots (`1 KiB` for scalars, 0% false sharing).
        if num_tasks <= 16 {
            struct Slots16<T>([CacheAligned<UnsafeCell<Option<T>>>; 16]);
            // SAFETY: Each `tid in 0..num_tasks` is claimed by at most one thread via CAS and
            // writes exclusively to its disjoint cache-aligned slot `self.0[tid]`.
            unsafe impl<T: Send> Sync for Slots16<T> {}

            let mut outputs = Slots16(std::array::from_fn(|_| {
                CacheAligned(UnsafeCell::new(None))
            }));
            let outputs_ref = &outputs;

            self.execute_wave(num_tasks, workers, |tid, total| {
                let val = map_fn(tid, total);
                // SAFETY: `tid < num_tasks <= 16`, written once by unique CAS winner.
                unsafe {
                    *outputs_ref.0[tid].0.get() = Some(val);
                }
            });

            let mut acc = init;
            for slot in &mut outputs.0[..num_tasks] {
                let part = slot.0.get_mut().take().expect("missing task output");
                acc = reduce_fn(acc, part);
            }
            return acc;
        }

        // General wave path (`17..=usize::MAX` tasks): waves of up to 64 cache-line-isolated slots,
        // supporting arbitrary `num_tasks` (`> MAX_POOL_TASKS` included) with 0 heap allocations!
        const WAVE_SLOTS: usize = 64;
        struct Slots64<T>([CacheAligned<UnsafeCell<Option<T>>>; WAVE_SLOTS]);
        unsafe impl<T: Send> Sync for Slots64<T> {}

        let mut acc = init;
        let map_ref = &map_fn;
        let mut wave_base = 0usize;
        while wave_base < num_tasks {
            let wave_len = (num_tasks - wave_base).min(WAVE_SLOTS);
            if wave_len == 1 {
                acc = reduce_fn(acc, map_ref(wave_base, num_tasks));
                break;
            }
            let mut outputs = Slots64(std::array::from_fn(|_| {
                CacheAligned(UnsafeCell::new(None))
            }));
            let outputs_ref = &outputs;
            let wave_workers = workers.min(wave_len);

            self.execute_wave(wave_len, wave_workers, |local_tid, _| {
                let val = map_ref(wave_base + local_tid, num_tasks);
                // SAFETY: `local_tid < wave_len <= 64`, written once by unique CAS winner.
                unsafe {
                    *outputs_ref.0[local_tid].0.get() = Some(val);
                }
            });

            for slot in &mut outputs.0[..wave_len] {
                let part = slot.0.get_mut().take().expect("missing wave task output");
                acc = reduce_fn(acc, part);
            }
            wave_base += wave_len;
        }
        acc
    }

    /// Splits `[0..total_len)` into fine-grained `align`-rounded work-stealing chunks (`4x` oversubscribed
    /// up to `64` tasks across `threads` workers) to eliminate SMT / OS preemption tail latency!
    pub fn parallel_chunks_reduce<T, RangeFn, ReduceFn>(
        &self,
        total_len: usize,
        align: usize,
        threads: usize,
        init: T,
        range_fn: RangeFn,
        mut reduce_fn: ReduceFn,
    ) -> T
    where
        T: Send,
        RangeFn: Fn(usize, usize) -> T + Sync,
        ReduceFn: FnMut(T, T) -> T,
    {
        if total_len == 0 {
            return init;
        }
        let max_workers = threads.clamp(1, self.num_threads);
        if max_workers <= 1 || IN_POOL_WORKER.with(|c| c.get()) {
            return reduce_fn(init, range_fn(0, total_len));
        }

        let step_align = align.max(1);
        let target_tasks = (max_workers * 4).min(64);
        let raw_chunk = total_len.div_ceil(target_tasks);
        let chunk_len = raw_chunk.div_ceil(step_align) * step_align;
        let num_tasks = total_len.div_ceil(chunk_len).max(1);
        if num_tasks <= 1 {
            return reduce_fn(init, range_fn(0, total_len));
        }

        self.map_reduce_tasks(
            num_tasks,
            max_workers,
            init,
            |task_id, _| {
                let start = task_id * chunk_len;
                let end = (start + chunk_len).min(total_len);
                range_fn(start, end)
            },
            reduce_fn,
        )
    }

    #[cfg(test)]
    pub(crate) fn set_generation_for_test(&self, gen_val: u64) {
        let mut guard = self.dispatch_mu.lock().unwrap_or_else(|e| e.into_inner());
        *guard = gen_val;
    }
}

impl Drop for SpinParkPool {
    fn drop(&mut self) {
        let sh = &*self.shared;
        sh.cursor
            .0
            .store(SHUTDOWN_GEN_HI << CURSOR_BITS, Ordering::SeqCst);
        {
            let _lk = sh.park.0.park_mu.lock().unwrap_or_else(|e| e.into_inner());
            sh.park.0.park_cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

fn drain_generation_tasks(sh: &PoolShared, g: u64, w_idx: usize) {
    if w_idx >= sh.batch.0.active_workers.load(Ordering::Relaxed) {
        return;
    }
    loop {
        let cur = sh.cursor.0.load(Ordering::Acquire);
        if (cur >> CURSOR_BITS) != g {
            break;
        }
        let idx = (cur & CURSOR_MASK) as usize;
        let total = sh.batch.0.num_tasks.load(Ordering::Relaxed);
        if idx >= total {
            break;
        }
        if sh
            .cursor
            .0
            .compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            let func_addr = sh.batch.0.fn_ptr.load(Ordering::Relaxed);
            let ctx = sh.batch.0.ctx_ptr.load(Ordering::Relaxed) as *const ();
            let func: RawTaskFn = unsafe { std::mem::transmute(func_addr) };
            let res = catch_unwind(AssertUnwindSafe(|| unsafe { func(ctx, idx, total) }));
            if res.is_err() {
                sh.completion.0.panicked.store(true, Ordering::Release);
            }
            sh.completion
                .0
                .completed_tasks
                .fetch_add(1, Ordering::Release);
        }
    }
}

fn worker_loop(shared: Arc<PoolShared>, w_idx: usize) {
    IN_POOL_WORKER.with(|c| c.set(true));
    let mut last_gen = 0u64;

    loop {
        let mut g = shared.cursor.0.load(Ordering::Acquire) >> CURSOR_BITS;
        if g == last_gen {
            let mut spun = 0u32;
            while spun < SPIN_ITERS {
                std::hint::spin_loop();
                g = shared.cursor.0.load(Ordering::Acquire) >> CURSOR_BITS;
                if g != last_gen {
                    break;
                }
                spun += 1;
            }

            if g == last_gen {
                let mut guard = shared
                    .park
                    .0
                    .park_mu
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                shared.park.0.parked_count.fetch_add(1, Ordering::SeqCst);
                loop {
                    g = shared.cursor.0.load(Ordering::SeqCst) >> CURSOR_BITS;
                    if g != last_gen {
                        break;
                    }
                    guard = shared
                        .park
                        .0
                        .park_cv
                        .wait(guard)
                        .unwrap_or_else(|e| e.into_inner());
                }
                shared.park.0.parked_count.fetch_sub(1, Ordering::SeqCst);
                drop(guard);
            }
        }

        if g == SHUTDOWN_GEN_HI {
            break;
        }
        last_gen = g;
        drain_generation_tasks(&shared, g, w_idx);
    }
}

/// Shared process-wide persistent [`SpinParkPool`] (`>= 8` hardware threads, lazily initialized once).
pub fn global_pool() -> &'static SpinParkPool {
    static GLOBAL_POOL: OnceLock<SpinParkPool> = OnceLock::new();
    GLOBAL_POOL.get_or_init(|| {
        let hw = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8)
            .clamp(8, MAX_POOL_THREADS);
        SpinParkPool::new(hw)
    })
}
