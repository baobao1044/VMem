#!/usr/bin/env bash
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
# End-to-End Colab / Linux CUDA Verification for VMem Resonant-ColSlab (`v7` + RTL + `vmem-ai`):
#   1. Verilator (-Wall) cycle-accurate RTL simulation + Yosys standard-cell silicon synthesis
#   2. Pure-Rust `vmem-ai` tests + CUDA `sm_75` PTX `bench-resonant` & `bench-resonant-real` on Qwen4-35B-A3B
#   3. Zero-spill `nvcc --ptxas-options=-v` build of `vmem_sm75_iq_smem.cu` (`v7`) + `-lm dio -lzm on` `llama-bench` (`v6` vs `v7`)
set -euo pipefail

REPO_DIR="${REPO_DIR:-/content/VMem}"
LLAMA_SRC="${LLAMA_SRC:-/content/llama.cpp}"
LLAMA_BIN="${LLAMA_BIN:-/content/llama_bin}"
MODEL_GGUF="${MODEL_GGUF:-/content/models/qwen4_iq1m/Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf}"

echo "=== [1/4] Verilator (-Wall) RTL Simulation & Yosys Standard-Cell Synthesis ==="
verilator --cc --exe --build -j 2 -Wall -Mdir /tmp/obj_rtl \
  "$REPO_DIR/rtl/resonant_colslab_top.v" \
  "$REPO_DIR/rtl/l2_phase_cam_unit.v" \
  "$REPO_DIR/rtl/colslab_gate_abort_pe.v" \
  "$REPO_DIR/rtl/tb_resonant_colslab.cpp"
/tmp/obj_rtl/Vresonant_colslab_top

yosys -q -p "read_verilog $REPO_DIR/rtl/l2_phase_cam_unit.v $REPO_DIR/rtl/colslab_gate_abort_pe.v $REPO_DIR/rtl/resonant_colslab_top.v; synth -top resonant_colslab_top; abc -g cmos2; opt_clean; stat"

echo "=== [2/4] VMem ApexAI CUDA-PTX + OpenCL Tests & Resonant Benchmark ==="
CARGO_BIN="${CARGO_BIN:-$HOME/.cargo/bin/cargo}"
(cd "$REPO_DIR" && "$CARGO_BIN" test -p vmem-ai --release -- --test-threads=1)
(cd "$REPO_DIR" && "$CARGO_BIN" run --release -p vmem-ai -- bench-resonant --vocab 65536 --dim 1024 --ffn 2048 --bits 128 --topk-pct 4)
if [ -f "$MODEL_GGUF" ]; then
  (cd "$REPO_DIR" && "$CARGO_BIN" run --release -p vmem-ai -- bench-resonant-real "$MODEL_GGUF" --bits 128 --topk-pct 5)
fi

echo "=== [3/4] Compile vmem_sm75_iq_smem.cu v7 (SM_75 + ptxas register/spill check) ==="
nvcc -O3 -DNDEBUG -std=c++17 -arch=sm_75 -use_fast_math --ptxas-options=-v \
  --compiler-options '-fPIC -O3' -DGGML_USE_CUDA -DGGML_CUDA_USE_GRAPHS \
  -I"$LLAMA_SRC/ggml/include" -I"$LLAMA_SRC/ggml/src" -I"$LLAMA_SRC/ggml/src/ggml-cuda" \
  -c "$REPO_DIR/crates/vmem-gguf/cuda/vmem_sm75_iq_smem.cu" -o /tmp/vmem_sm75_v7.o

g++ -shared -o /tmp/libvmem_sm75_v7.so /tmp/vmem_sm75_v7.o \
  -L"$LLAMA_BIN" -L/usr/local/cuda/lib64 -l:libggml-cuda.so -l:libggml-base.so -lcudart -ldl -Wl,--no-as-needed

if [ -f "$MODEL_GGUF" ] && [ -x "$LLAMA_BIN/llama-bench" ]; then
  export LD_LIBRARY_PATH="$LLAMA_BIN:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
  echo "=== [4/4] Real Qwen4-35B-A3B End-to-End llama-bench (-lm dio -lzm on prevents 12 GiB host OOM) ==="
  echo "--- Baseline v6 behavior (Gate-Abort=0, Phase-CAM=0) ---"
  VMEM_GATE_ABORT=0 VMEM_DOWN_ZERO_SKIP=0 VMEM_PHASE_CAM=0 \
    LD_PRELOAD=/tmp/libvmem_sm75_v7.so "$LLAMA_BIN/llama-bench" \
    -m "$MODEL_GGUF" -lm dio -lzm on -ngl 99 -ot per_layer_token_embd=CPU -fa 1 -ctk q4_0 -ctv q4_0 -p 8 -n 64 -r 2
  echo "--- Resonant-ColSlab v7 (Gate-Abort=1 + DownZeroSkip=1) ---"
  VMEM_GATE_ABORT=1 VMEM_GATE_TAU=0.025 VMEM_DOWN_ZERO_SKIP=1 VMEM_PHASE_CAM=0 \
    LD_PRELOAD=/tmp/libvmem_sm75_v7.so "$LLAMA_BIN/llama-bench" \
    -m "$MODEL_GGUF" -lm dio -lzm on -ngl 99 -ot per_layer_token_embd=CPU -fa 1 -ctk q4_0 -ctv q4_0 -p 8 -n 64 -r 2
  echo "--- Resonant-ColSlab v7 (+ L2 Phase-CAM=1 15%) ---"
  VMEM_GATE_ABORT=1 VMEM_GATE_TAU=0.025 VMEM_DOWN_ZERO_SKIP=1 VMEM_PHASE_CAM=1 VMEM_CAM_PCT=15 \
    LD_PRELOAD=/tmp/libvmem_sm75_v7.so "$LLAMA_BIN/llama-bench" \
    -m "$MODEL_GGUF" -lm dio -lzm on -ngl 99 -ot per_layer_token_embd=CPU -fa 1 -ctk q4_0 -ctv q4_0 -p 8 -n 64 -r 2
fi
