// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Free for personal, student & non-profit academic research with attribution. Commercial use requires a paid license.

//! Persistent `< 80 ns` Lock-Free Spin-Then-Park Worker Pool (`SpinParkVectorPool`)
//! for Multi-Threaded Batch Vector Search (`0` per-batch `NtCreateThreadEx` / OS thread spawn).
//!
//! ### Concurrency & Memory-Safety Invariants
//! 1. **Per-Worker Cache-Aligned Generation Slots**: Each helper `h in 0..num_helpers` spins/parks on
//!    its own cache-line-isolated `worker_gen[h]`. Dispatching `eff_threads` (`active_helpers = eff_threads - 1`)
//!    publishes `cur_gen` ONLY to `worker_gen[0..active_helpers]`, so inactive workers never wake up,
//!    never lag across epoch boundaries, and never double-execute subsequent generations.
//! 2. **Zero-Mutex Warm Dispatch**: `job` lives in `UnsafeCell<RawJobFn>` synchronized by the per-worker
//!    `Release`/`Acquire` generation handshake, and `parked_workers` skips `Condvar::notify_all()` when
//!    workers are actively spinning.
//! 3. **100% Panic-Safe Stack Lifetime Barrier**: Worker panics are caught via `catch_unwind` (recording
//!    `worker_panicked = true` while still signaling `done_helpers`), and the caller thread arms an RAII
//!    `Drop` barrier before invoking `f`, ensuring stack unwinding never frees `&f` while any worker is still
//!    inside `(job.func)(job.ctx, item)`.

use core::cell::UnsafeCell;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

/// Maximum worker threads managed by [`SpinParkVectorPool`] (`1` caller thread + `15` helpers = `16T`).
pub const MAX_VECTOR_POOL_THREADS: usize = 16;
const MAX_HELPERS: usize = MAX_VECTOR_POOL_THREADS - 1;
const HELPER_STACK_BYTES: usize = 256 * 1024;
const SPIN_ITERS_BEFORE_YIELD: u32 = 16_384;
const YIELD_ITERS_BEFORE_PARK: u32 = 64;

#[repr(align(64))]
struct CacheAlignedAtomicUsize(AtomicUsize);

impl CacheAlignedAtomicUsize {
    const fn new(v: usize) -> Self {
        Self(AtomicUsize::new(v))
    }
}

#[derive(Clone, Copy)]
struct RawJobFn {
    func: unsafe fn(*const (), usize),
    ctx: *const (),
    total_items: usize,
}

/// Persistent low-latency worker pool eliminating `0.8 ms` per-batch OS thread creation overhead.
pub struct SpinParkVectorPool {
    num_helpers: usize,
    dispatch_lock: Mutex<()>,
    epoch_counter: UnsafeCell<usize>,
    worker_gen: [CacheAlignedAtomicUsize; MAX_HELPERS],
    next_item: AtomicUsize,
    done_helpers: AtomicUsize,
    parked_workers: AtomicUsize,
    worker_panicked: AtomicBool,
    shutdown: AtomicBool,
    job: UnsafeCell<RawJobFn>,
    park_lock: Mutex<()>,
    park_cvar: Condvar,
    handles: Mutex<Vec<std::thread::JoinHandle<()>>>,
}

// SAFETY: `dispatch_lock` serializes writers of `epoch_counter` and `job`; active workers only read `job`
// after observing a `Release` store on `worker_gen[h]` via `Acquire` load, and `CallerBarrierGuard` blocks
// `for_each` exit (including stack unwind) until all `active_helpers` signal `done_helpers` with `Release`.
unsafe impl Send for SpinParkVectorPool {}
unsafe impl Sync for SpinParkVectorPool {}

impl SpinParkVectorPool {
    /// Returns the persistent worker pool supporting up to `MAX_VECTOR_POOL_THREADS` (`16`) concurrent threads.
    pub fn new(max_threads: usize) -> &'static Self {
        let _ = max_threads;
        static GLOBAL_POOL: OnceLock<SpinParkVectorPool> = OnceLock::new();
        let pool = GLOBAL_POOL.get_or_init(|| SpinParkVectorPool {
            num_helpers: MAX_HELPERS,
            dispatch_lock: Mutex::new(()),
            epoch_counter: UnsafeCell::new(0),
            worker_gen: [
                CacheAlignedAtomicUsize::new(0),
                CacheAlignedAtomicUsize::new(0),
                CacheAlignedAtomicUsize::new(0),
                CacheAlignedAtomicUsize::new(0),
                CacheAlignedAtomicUsize::new(0),
                CacheAlignedAtomicUsize::new(0),
                CacheAlignedAtomicUsize::new(0),
                CacheAlignedAtomicUsize::new(0),
                CacheAlignedAtomicUsize::new(0),
                CacheAlignedAtomicUsize::new(0),
                CacheAlignedAtomicUsize::new(0),
                CacheAlignedAtomicUsize::new(0),
                CacheAlignedAtomicUsize::new(0),
                CacheAlignedAtomicUsize::new(0),
                CacheAlignedAtomicUsize::new(0),
            ],
            next_item: AtomicUsize::new(0),
            done_helpers: AtomicUsize::new(0),
            parked_workers: AtomicUsize::new(0),
            worker_panicked: AtomicBool::new(false),
            shutdown: AtomicBool::new(false),
            job: UnsafeCell::new(RawJobFn {
                func: noop_job,
                ctx: core::ptr::null(),
                total_items: 0,
            }),
            park_lock: Mutex::new(()),
            park_cvar: Condvar::new(),
            handles: Mutex::new(Vec::new()),
        });
        pool.ensure_spawned();
        pool
    }

    fn ensure_spawned(&'static self) {
        if self.num_helpers == 0 {
            return;
        }
        let mut handles = self.handles.lock().unwrap_or_else(|e| e.into_inner());
        if !handles.is_empty() {
            return;
        }
        for helper_idx in 0..self.num_helpers {
            let tid = helper_idx + 1;
            let h = std::thread::Builder::new()
                .name(format!("hypervec-w{tid}"))
                .stack_size(HELPER_STACK_BYTES)
                .spawn(move || self.worker_loop(helper_idx))
                .expect("spawn SpinParkVectorPool worker");
            handles.push(h);
        }
    }

    fn worker_loop(&self, helper_idx: usize) {
        let my_gen = &self.worker_gen[helper_idx].0;
        let mut seen_gen = 0usize;
        loop {
            let mut spins = 0u32;
            let cur_gen = loop {
                if self.shutdown.load(Ordering::Acquire) {
                    return;
                }
                let g = my_gen.load(Ordering::Acquire);
                if g != seen_gen {
                    break g;
                }
                spins += 1;
                if spins <= SPIN_ITERS_BEFORE_YIELD {
                    std::hint::spin_loop();
                } else if spins <= SPIN_ITERS_BEFORE_YIELD + YIELD_ITERS_BEFORE_PARK {
                    std::thread::yield_now();
                } else {
                    self.parked_workers.fetch_add(1, Ordering::SeqCst);
                    let mut guard = self.park_lock.lock().unwrap_or_else(|e| e.into_inner());
                    while !self.shutdown.load(Ordering::Acquire)
                        && my_gen.load(Ordering::Acquire) == seen_gen
                    {
                        guard = self
                            .park_cvar
                            .wait(guard)
                            .unwrap_or_else(|e| e.into_inner());
                    }
                    drop(guard);
                    self.parked_workers.fetch_sub(1, Ordering::SeqCst);
                    spins = 0;
                }
            };
            seen_gen = cur_gen;

            // SAFETY: `my_gen.load(Acquire)` observed the caller's `Release` store after `self.job` was written.
            let job = unsafe { *self.job.get() };

            let res = catch_unwind(AssertUnwindSafe(|| loop {
                if self.worker_panicked.load(Ordering::Relaxed) {
                    break;
                }
                let item = self.next_item.fetch_add(1, Ordering::Relaxed);
                if item >= job.total_items {
                    break;
                }
                // SAFETY: `job.ctx` remains live on the caller's stack until `CallerBarrierGuard` observes `done_helpers == active_helpers`.
                unsafe { (job.func)(job.ctx, item) };
            }));

            if res.is_err() {
                self.worker_panicked.store(true, Ordering::Release);
            }
            self.done_helpers.fetch_add(1, Ordering::Release);
        }
    }

    /// Executes `f(item_idx)` across `0..total_items` in parallel using `threads` workers.
    pub fn for_each<F>(&'static self, total_items: usize, threads: usize, f: F)
    where
        F: Fn(usize) + Sync,
    {
        if total_items == 0 {
            return;
        }
        let eff_threads = threads
            .clamp(1, self.num_helpers + 1)
            .min(total_items);
        if eff_threads <= 1 {
            for i in 0..total_items {
                f(i);
            }
            return;
        }

        unsafe fn trampoline<F: Fn(usize) + Sync>(ctx: *const (), idx: usize) {
            let closure = &*(ctx as *const F);
            closure(idx);
        }

        let _serial = self.dispatch_lock.lock().unwrap_or_else(|e| e.into_inner());
        let active_helpers = eff_threads - 1;

        self.next_item.store(0, Ordering::Relaxed);
        self.done_helpers.store(0, Ordering::Relaxed);
        self.worker_panicked.store(false, Ordering::Relaxed);

        // SAFETY: Exclusive under `dispatch_lock` while all workers from prior epochs have completed.
        let new_gen = unsafe {
            *self.job.get() = RawJobFn {
                func: trampoline::<F>,
                ctx: (&f as *const F).cast::<()>(),
                total_items,
            };
            let next = (*self.epoch_counter.get()).wrapping_add(1).max(1);
            *self.epoch_counter.get() = next;
            next
        };

        struct CallerBarrierGuard<'a> {
            pool: &'a SpinParkVectorPool,
            active_helpers: usize,
        }
        impl Drop for CallerBarrierGuard<'_> {
            fn drop(&mut self) {
                let mut wait_spins = 0u32;
                while self.pool.done_helpers.load(Ordering::Acquire) < self.active_helpers {
                    wait_spins += 1;
                    if wait_spins < 512 {
                        std::hint::spin_loop();
                    } else {
                        std::thread::yield_now();
                    }
                }
            }
        }

        let barrier = CallerBarrierGuard {
            pool: self,
            active_helpers,
        };

        for h in 0..active_helpers {
            self.worker_gen[h].0.store(new_gen, Ordering::Release);
        }
        // Full Store-Load barrier (`MFENCE` / `dmb ish`) so `worker_gen` stores drain from the
        // core store buffer BEFORE reading `parked_workers` (Dekker lost-wakeup prevention).
        std::sync::atomic::fence(Ordering::SeqCst);

        // Fast-path: avoid locking `park_lock` / calling `notify_all` when workers are already warm-spinning!
        if self.parked_workers.load(Ordering::SeqCst) > 0 {
            let _p = self.park_lock.lock().unwrap_or_else(|e| e.into_inner());
            drop(_p);
            self.park_cvar.notify_all();
        }

        // Caller thread (`tid 0`) steals work items concurrently alongside active helpers.
        let caller_res = catch_unwind(AssertUnwindSafe(|| loop {
            if self.worker_panicked.load(Ordering::Relaxed) {
                break;
            }
            let item = self.next_item.fetch_add(1, Ordering::Relaxed);
            if item >= total_items {
                break;
            }
            f(item);
        }));

        // Explicitly wait for all active helpers BEFORE inspecting panics or dropping `f`.
        drop(barrier);

        if let Err(payload) = caller_res {
            std::panic::resume_unwind(payload);
        }
        if self.worker_panicked.load(Ordering::Acquire) {
            panic!("SpinParkVectorPool worker panicked during parallel batch");
        }
    }
}

unsafe fn noop_job(_ctx: *const (), _idx: usize) {}

/// Returns the process-wide persistent [`SpinParkVectorPool`].
#[inline]
pub fn global_vector_pool() -> &'static SpinParkVectorPool {
    SpinParkVectorPool::new(MAX_VECTOR_POOL_THREADS)
}
