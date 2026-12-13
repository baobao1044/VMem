// SPDX-License-Identifier: GPL-2.0
// VMem — Virtual Memory (`vmem_zram.ko` Linux x86_64 Ring-0 Block/Swap Shim)
// Copyright (c) 2026 Bui Gia Bao (@baobao1044)
//
// Bridges Linux 5.15..6.14+ `gendisk` / `submit_bio` / `REQ_OP_DISCARD` and `/proc/vmem_zram`
// directly into VMem's `#![no_std]` Pure-Rust 64-stripe 4-tier compressed swap engine
// (`TAG_ZERO` / `TAG_SAME64` / `TAG_BDI16` / `TAG_LZ4K` / `TAG_RAW4K`).

#include <linux/module.h>
#include <linux/kernel.h>
#include <linux/init.h>
#include <linux/version.h>
#include <linux/blkdev.h>
#include <linux/bio.h>
#include <linux/highmem.h>
#include <linux/slab.h>
#include <linux/vmalloc.h>
#include <linux/mm.h>
#include <linux/spinlock.h>
#include <linux/proc_fs.h>
#include <linux/seq_file.h>

#define VMEM_ZRAM_STRIPES   64
#define VMEM_ZRAM_PAGE_SIZE 4096

static unsigned long disksize_mb = 8192;
module_param(disksize_mb, ulong, 0444);
MODULE_PARM_DESC(disksize_mb, "Logical /dev/vmem_zram0 swap disk size in MiB (default: 8192)");

static unsigned long max_pool_mb = 4096;
module_param(max_pool_mb, ulong, 0444);
MODULE_PARM_DESC(max_pool_mb, "Hard physical compressed RAM pool ceiling in MiB (default: 4096)");

struct vmem_zram_driver_stats {
    u64 disk_logical_bytes;
    u64 active_non_zero_pages;
    u64 zero_elided_pages;
    u64 compressed_pool_bytes;
    u64 total_read_requests;
    u64 total_write_requests;
};

/* Direct `#![no_std]` Rust FFI symbols from `crates/vmem-zram/src/lib.rs` (`linux_ring0`) */
extern int  vmem_zram_rust_init(size_t num_pages, u64 max_pool_bytes,
                                void *(*alloc_fn)(size_t),
                                void (*free_fn)(void *, size_t));
extern void vmem_zram_rust_exit(void);
extern int  vmem_zram_rust_write_page(size_t p_idx, size_t in_page, const u8 *src, size_t len);
extern int  vmem_zram_rust_read_page(size_t p_idx, size_t in_page, u8 *dst, size_t len);
extern void vmem_zram_rust_discard_page(size_t p_idx);
extern void vmem_zram_rust_query_stats(struct vmem_zram_driver_stats *out);

static int g_major = -1;
static struct gendisk *g_disk;
static struct proc_dir_entry *g_proc;
static size_t g_num_pages;
static bool g_in_module_init;
static spinlock_t g_stripe_locks[VMEM_ZRAM_STRIPES];

static void *vmem_linux_pool_alloc(size_t size)
{
    if (unlikely(size == 0))
        return NULL;
    if (unlikely(g_in_module_init || size > PAGE_SIZE))
        return vzalloc(size);
    return kmalloc(size, GFP_NOWAIT | __GFP_NOWARN | __GFP_NOMEMALLOC);
}

static void vmem_linux_pool_free(void *ptr, size_t size)
{
    (void)size;
    if (likely(ptr != NULL))
        kvfree(ptr);
}

static void vmem_zram_handle_discard(u64 byte_off, u64 byte_len)
{
    u64 aligned_start = ALIGN(byte_off, VMEM_ZRAM_PAGE_SIZE);
    u64 end = byte_off + byte_len;
    u64 cur;

    for (cur = aligned_start; cur + VMEM_ZRAM_PAGE_SIZE <= end; cur += VMEM_ZRAM_PAGE_SIZE) {
        size_t p_idx = (size_t)(cur >> 12);
        if (unlikely(p_idx >= g_num_pages))
            break;
        spin_lock_bh(&g_stripe_locks[p_idx & (VMEM_ZRAM_STRIPES - 1)]);
        vmem_zram_rust_discard_page(p_idx);
        spin_unlock_bh(&g_stripe_locks[p_idx & (VMEM_ZRAM_STRIPES - 1)]);
    }
}

#if LINUX_VERSION_CODE >= KERNEL_VERSION(5, 16, 0)
static void vmem_zram_submit_bio(struct bio *bio)
#else
static blk_qc_t vmem_zram_submit_bio(struct bio *bio)
#endif
{
    enum req_op op = bio_op(bio);
    struct bio_vec bvec;
    struct bvec_iter iter;
    u64 cur_byte = (u64)bio->bi_iter.bi_sector << 9;

    if (op == REQ_OP_DISCARD || op == REQ_OP_WRITE_ZEROES) {
        vmem_zram_handle_discard(cur_byte, (u64)bio->bi_iter.bi_size);
        bio_endio(bio);
#if LINUX_VERSION_CODE >= KERNEL_VERSION(5, 16, 0)
        return;
#else
        return BLK_QC_T_NONE;
#endif
    }

    if (op == REQ_OP_FLUSH) {
        bio_endio(bio);
#if LINUX_VERSION_CODE >= KERNEL_VERSION(5, 16, 0)
        return;
#else
        return BLK_QC_T_NONE;
#endif
    }

    if (unlikely(op != REQ_OP_READ && op != REQ_OP_WRITE)) {
        bio_io_error(bio);
#if LINUX_VERSION_CODE >= KERNEL_VERSION(5, 16, 0)
        return;
#else
        return BLK_QC_T_NONE;
#endif
    }

    bio_for_each_segment(bvec, bio, iter) {
        u8 *base = kmap_local_page(bvec.bv_page);
        u8 *ptr = base + bvec.bv_offset;
        unsigned int rem = bvec.bv_len;
        int rc = 0;

        while (rem > 0) {
            size_t p_idx = (size_t)(cur_byte >> 12);
            size_t in_page = (size_t)(cur_byte & (VMEM_ZRAM_PAGE_SIZE - 1));
            size_t chunk = VMEM_ZRAM_PAGE_SIZE - in_page;

            if (chunk > rem)
                chunk = rem;
            if (unlikely(p_idx >= g_num_pages)) {
                rc = -EIO;
                break;
            }
            spin_lock_bh(&g_stripe_locks[p_idx & (VMEM_ZRAM_STRIPES - 1)]);
            if (op == REQ_OP_WRITE)
                rc = vmem_zram_rust_write_page(p_idx, in_page, ptr, chunk);
            else
                rc = vmem_zram_rust_read_page(p_idx, in_page, ptr, chunk);
            spin_unlock_bh(&g_stripe_locks[p_idx & (VMEM_ZRAM_STRIPES - 1)]);

            if (unlikely(rc != 0))
                break;
            cur_byte += chunk;
            ptr += chunk;
            rem -= (unsigned int)chunk;
        }
        kunmap_local(base);

        if (unlikely(rc != 0)) {
            bio_io_error(bio);
#if LINUX_VERSION_CODE >= KERNEL_VERSION(5, 16, 0)
            return;
#else
            return BLK_QC_T_NONE;
#endif
        }
    }

    bio_endio(bio);
#if LINUX_VERSION_CODE < KERNEL_VERSION(5, 16, 0)
    return BLK_QC_T_NONE;
#endif
}

static const struct block_device_operations vmem_zram_fops = {
    .owner      = THIS_MODULE,
    .submit_bio = vmem_zram_submit_bio,
};

static int vmem_zram_proc_show(struct seq_file *m, void *v)
{
    struct vmem_zram_driver_stats st;
    int i;
    (void)v;

    /* Snapshot consistent stats across all 64 stripes */
    for (i = 0; i < VMEM_ZRAM_STRIPES; i++)
        spin_lock_bh(&g_stripe_locks[i]);
    vmem_zram_rust_query_stats(&st);
    for (i = VMEM_ZRAM_STRIPES - 1; i >= 0; i--)
        spin_unlock_bh(&g_stripe_locks[i]);

    seq_printf(m,
        "disk_logical_bytes=%llu\n"
        "active_non_zero_pages=%llu\n"
        "zero_elided_pages=%llu\n"
        "compressed_pool_bytes=%llu\n"
        "total_read_requests=%llu\n"
        "total_write_requests=%llu\n",
        (unsigned long long)st.disk_logical_bytes,
        (unsigned long long)st.active_non_zero_pages,
        (unsigned long long)st.zero_elided_pages,
        (unsigned long long)st.compressed_pool_bytes,
        (unsigned long long)st.total_read_requests,
        (unsigned long long)st.total_write_requests);
    return 0;
}

static int __init vmem_zram_module_init(void)
{
    int i, err;
    u64 disk_bytes;
    u64 pool_cap_bytes;
#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 9, 0)
    struct queue_limits lim = {
        .logical_block_size     = VMEM_ZRAM_PAGE_SIZE,
        .physical_block_size    = VMEM_ZRAM_PAGE_SIZE,
        .io_min                 = VMEM_ZRAM_PAGE_SIZE,
        .io_opt                 = VMEM_ZRAM_PAGE_SIZE,
        .max_hw_discard_sectors = UINT_MAX,
        .discard_granularity    = VMEM_ZRAM_PAGE_SIZE,
#ifdef BLK_FEAT_SYNCHRONOUS
        .features               = BLK_FEAT_SYNCHRONOUS
#ifdef BLK_FEAT_NOWAIT
                                | BLK_FEAT_NOWAIT
#endif
        ,
#endif
    };
#endif

    if (disksize_mb < 16)
        disksize_mb = 16;
    if (max_pool_mb < 16)
        max_pool_mb = 16;

    disk_bytes = (u64)disksize_mb * 1024ULL * 1024ULL;
    pool_cap_bytes = (u64)max_pool_mb * 1024ULL * 1024ULL;
    g_num_pages = (size_t)(disk_bytes / VMEM_ZRAM_PAGE_SIZE);

    for (i = 0; i < VMEM_ZRAM_STRIPES; i++)
        spin_lock_init(&g_stripe_locks[i]);

    g_in_module_init = true;
    err = vmem_zram_rust_init(g_num_pages, pool_cap_bytes,
                              vmem_linux_pool_alloc, vmem_linux_pool_free);
    g_in_module_init = false;
    if (err != 0)
        return err;

    g_major = register_blkdev(0, "vmem_zram");
    if (g_major < 0) {
        vmem_zram_rust_exit();
        return g_major;
    }

#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 9, 0)
    g_disk = blk_alloc_disk(&lim, NUMA_NO_NODE);
#else
    g_disk = blk_alloc_disk(NUMA_NO_NODE);
#endif
    if (!g_disk || IS_ERR(g_disk)) {
        err = g_disk ? (int)PTR_ERR(g_disk) : -ENOMEM;
        g_disk = NULL;
        unregister_blkdev(g_major, "vmem_zram");
        vmem_zram_rust_exit();
        return err;
    }

    g_disk->major = g_major;
    g_disk->first_minor = 0;
    g_disk->minors = 1;
    g_disk->fops = &vmem_zram_fops;
    g_disk->flags |= GENHD_FL_NO_PART;
    snprintf(g_disk->disk_name, DISK_NAME_LEN, "vmem_zram0");
    set_capacity(g_disk, (sector_t)g_num_pages * 8);

#if LINUX_VERSION_CODE < KERNEL_VERSION(6, 9, 0)
    blk_queue_logical_block_size(g_disk->queue, VMEM_ZRAM_PAGE_SIZE);
    blk_queue_physical_block_size(g_disk->queue, VMEM_ZRAM_PAGE_SIZE);
    blk_queue_io_min(g_disk->queue, VMEM_ZRAM_PAGE_SIZE);
    blk_queue_io_opt(g_disk->queue, VMEM_ZRAM_PAGE_SIZE);
    g_disk->queue->limits.discard_granularity = VMEM_ZRAM_PAGE_SIZE;
    blk_queue_max_discard_sectors(g_disk->queue, UINT_MAX);
#ifdef QUEUE_FLAG_NONROT
    set_bit(QUEUE_FLAG_NONROT, &g_disk->queue->queue_flags);
#endif
#ifdef QUEUE_FLAG_SYNCHRONOUS
    set_bit(QUEUE_FLAG_SYNCHRONOUS, &g_disk->queue->queue_flags);
#endif
#ifdef QUEUE_FLAG_NOWAIT
    set_bit(QUEUE_FLAG_NOWAIT, &g_disk->queue->queue_flags);
#endif
#endif

    err = add_disk(g_disk);
    if (err) {
        put_disk(g_disk);
        g_disk = NULL;
        unregister_blkdev(g_major, "vmem_zram");
        vmem_zram_rust_exit();
        return err;
    }

    g_proc = proc_create_single("vmem_zram", 0444, NULL, vmem_zram_proc_show);
    pr_info("vmem_zram: active /dev/vmem_zram0 (%lu MiB logical, %lu MiB pool cap, 64-stripe Rust engine)\n",
            disksize_mb, max_pool_mb);
    return 0;
}

static void __exit vmem_zram_module_exit(void)
{
    if (g_proc) {
        remove_proc_entry("vmem_zram", NULL);
        g_proc = NULL;
    }
    if (g_disk) {
        del_gendisk(g_disk);
        put_disk(g_disk);
        g_disk = NULL;
    }
    if (g_major > 0) {
        unregister_blkdev(g_major, "vmem_zram");
        g_major = -1;
    }
    vmem_zram_rust_exit();
    pr_info("vmem_zram: unloaded /dev/vmem_zram0 cleanly\n");
}

module_init(vmem_zram_module_init);
module_exit(vmem_zram_module_exit);

MODULE_LICENSE("GPL");
MODULE_AUTHOR("Bui Gia Bao (@baobao1044)");
MODULE_DESCRIPTION("VMem 64-Stripe Pure-Rust Ring-0 Compressed RAM Block & Swap Driver (/dev/vmem_zram0)");
