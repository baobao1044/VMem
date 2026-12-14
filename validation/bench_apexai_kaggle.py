#!/usr/bin/env python3
"""
VMem ApexAI Kaggle Multi-GPU (2x Tesla T4 / 30 GiB VRAM + 30 GiB RAM) Benchmark Runner.

Pits `crates/vmem-ai` directly against unmodified PyTorch (`torch.cuda` BF16/FP16 & SDPA)
on real hardware without pruning, dropping experts, or altering weights:
  1. Exact Branch-and-Bound `1,048,576`-Token (`1M`) Attention (<= 0.5 ULP FP16, 100% Needle Recall).
  2. GPU In-SRAM `TW-DF11` Bit-Exact `BF16` GEMV/GEMM (`B = 1, 8, 16`) vs `PyTorch BF16/FP16`.
  3. Dual-Queue Ping-Pong `DMA || Compute` Out-of-VRAM Weight Streaming.
  4. Single-Pass Lossless `Exact-Tree-Spec` Verification (`100.000%` greedy parity).
"""

import os
import subprocess
import sys
import time


def run(cmd: str, check: bool = True) -> int:
    print(f"\n>>> {cmd}", flush=True)
    p = subprocess.run(cmd, shell=True, text=True)
    if check and p.returncode != 0:
        sys.exit(p.returncode)
    return p.returncode


def bench_pytorch_baselines() -> None:
    try:
        import torch
        import torch.nn.functional as F
    except Exception as exc:
        print(f"[PyTorch Baseline] Skipping (torch unavailable: {exc})", flush=True)
        return

    if not torch.cuda.is_available():
        print("[PyTorch Baseline] No CUDA device visible to PyTorch.", flush=True)
        return

    n_gpus = torch.cuda.device_count()
    print(f"\n=== PyTorch {torch.__version__} Baseline Across {n_gpus} CUDA GPU(s) ===", flush=True)
    for g in range(n_gpus):
        props = torch.cuda.get_device_properties(g)
        print(f"  GPU {g}: {props.name} | {props.total_memory / (1024**3):.2f} GiB VRAM | SMs={props.multi_processor_count}", flush=True)

    dev = torch.device("cuda:0")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    M, K = 4096, 4096
    w = torch.randn((M, K), device=dev, dtype=dtype) * 0.02
    print(f"\n--- [PyTorch {dtype} Reference GEMV/GEMM ({M}x{K})] ---", flush=True)
    for b in (1, 8, 16):
        x = torch.randn((b, K), device=dev, dtype=dtype)
        for _ in range(5):
            _ = F.linear(x, w)
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(20):
            _ = F.linear(x, w)
        end.record()
        torch.cuda.synchronize()
        ms = start.elapsed_time(end) / 20.0
        bw = ((M * K * 2 * b) / 1e9) / (ms / 1000.0)
        print(f"  PyTorch {dtype} Batch={b:2d}: {ms:.4f} ms | {bw:.2f} GB/s | VRAM={M*K*2/(1024**2):.2f} MiB", flush=True)

    # PyTorch Full Unpruned SDPA Memory-Scaling Baseline
    print("\n--- [PyTorch SDPA Attention Scaling (D=64, Full Scan)] ---", flush=True)
    for seq_len in (16384, 65536, 131072):
        try:
            q = torch.randn((1, 1, 1, 64), device=dev, dtype=torch.float16)
            k = torch.randn((1, 1, seq_len, 64), device=dev, dtype=torch.float16)
            v = torch.randn((1, 1, seq_len, 64), device=dev, dtype=torch.float16)
            for _ in range(3):
                _ = F.scaled_dot_product_attention(q, k, v)
            torch.cuda.synchronize()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(10):
                _ = F.scaled_dot_product_attention(q, k, v)
            e.record()
            torch.cuda.synchronize()
            ms = s.elapsed_time(e) / 10.0
            print(f"  PyTorch SDPA seq={seq_len:6d}: {ms:.4f} ms ({(seq_len*64*4/1e6):.2f} MiB KV/head)", flush=True)
            del k, v, q
            torch.cuda.empty_cache()
        except Exception as oom_e:
            print(f"  PyTorch SDPA seq={seq_len:6d}: FAILED ({oom_e})", flush=True)


def main() -> None:
    print("=== VMem ApexAI Kaggle Multi-GPU Suite ===", flush=True)
    run("nvidia-smi || true", check=False)
    run("lscpu | head -n 20", check=False)
    run("free -h", check=False)

    os.environ["RUSTFLAGS"] = "-D warnings"
    run("cargo test -p vmem-ai --release -- --test-threads=1")
    run("cargo build --release -p vmem-ai")

    bin_path = os.path.join("target", "release", "vmem-ai.exe" if os.name == "nt" else "vmem-ai")
    run(f"{bin_path} bench-1m-exact --tokens 1048576 --dim 64 --needle 524288")
    run(f"{bin_path} bench-twdf11 --rows 4096 --cols 4096 --batches 1,8,16")
    run(f"{bin_path} bench-stream --layers 16 --rows 2048 --cols 4096 --batch 16")
    run(f"{bin_path} bench-tree --steps 64 --nodes 16")
    bench_pytorch_baselines()


if __name__ == "__main__":
    main()
