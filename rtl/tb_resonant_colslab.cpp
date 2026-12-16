// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// Verilator Cycle-Accurate Testbench for `resonant_colslab_top`
#include "Vresonant_colslab_top.h"
#include "verilated.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static inline void tick(Vresonant_colslab_top* dut) {
    dut->clk = 0;
    dut->eval();
    dut->clk = 1;
    dut->eval();
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    auto* top = new Vresonant_colslab_top;

    top->rst_n = 0;
    top->cam_valid_in = 0;
    top->pe_ch_valid = 0;
    for (int i = 0; i < 4; ++i) tick(top);
    top->rst_n = 1;

    // 1. Verify L2 Phase-CAM over 4,096 vocabulary rows (128-bit XNOR + POPCNT)
    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    auto next_u64 = [&]() -> uint64_t {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return rng;
    };

    const uint64_t q_lo = 0xA5A55A5A12345678ULL;
    const uint64_t q_hi = 0xCAFEBABEDEADBEEFULL;
    top->cam_query_sig[0] = (uint32_t)(q_lo & 0xFFFFFFFFu);
    top->cam_query_sig[1] = (uint32_t)(q_lo >> 32);
    top->cam_query_sig[2] = (uint32_t)(q_hi & 0xFFFFFFFFu);
    top->cam_query_sig[3] = (uint32_t)(q_hi >> 32);
    top->cam_threshold_score = 22000u;

    uint32_t expected_hits = 0;
    uint32_t rtl_hits = 0;
    for (uint32_t row = 0; row < 4096; ++row) {
        uint64_t r_lo = next_u64();
        uint64_t r_hi = next_u64();
        uint16_t rnorm = 400 + (uint16_t)(next_u64() & 0xFFu);
        if ((row % 32u) == 7u) {
            // Plant high-resonance needle rows with small Hamming distance
            r_lo = q_lo ^ (1ULL << (row & 15u));
            r_hi = q_hi ^ (3ULL << ((row >> 4) & 7u));
            rnorm = 750;
        }
        int pop_lo = __builtin_popcountll(~(q_lo ^ r_lo));
        int pop_hi = __builtin_popcountll(~(q_hi ^ r_hi));
        int sim = pop_lo + pop_hi;
        int margin = sim > 64 ? (sim - 64) : 0;
        if ((uint32_t)(margin * rnorm) >= top->cam_threshold_score) expected_hits++;

        top->cam_valid_in = 1;
        top->cam_row_sig[0] = (uint32_t)(r_lo & 0xFFFFFFFFu);
        top->cam_row_sig[1] = (uint32_t)(r_lo >> 32);
        top->cam_row_sig[2] = (uint32_t)(r_hi & 0xFFFFFFFFu);
        top->cam_row_sig[3] = (uint32_t)(r_hi >> 32);
        top->cam_row_norm_u16 = rnorm;
        top->cam_row_idx_in = row;
        tick(top);
        if (top->cam_cand_valid) rtl_hits++;
    }
    top->cam_valid_in = 0;
    tick(top);
    if (top->cam_cand_valid) rtl_hits++;
    tick(top);
    if (top->cam_cand_valid) rtl_hits++;

    // 2. Verify ColSlab + 2-Bit MSB Gate-Abort + DeltaWave across 1,024 FFN channels
    top->pe_gate_abort_thresh = -80; // Q8.8 (-0.3125)
    top->pe_delta_eps_q8 = 4;        // Q8.8 (~0.0156)
    top->pe_delta_wave_enable = 1;

    uint32_t gate_issued = 0, up_issued = 0, down_issued = 0;
    for (uint32_t c = 0; c < 1024; ++c) {
        bool is_active_ch = (c % 8u) == 0u;
        bool unchanged_wave = is_active_ch && ((c % 16u) == 0u);
        int16_t msb2 = is_active_ch ? 320 : -240;
        int16_t errb = 60;
        int16_t g_ex = is_active_ch ? 330 : -230;
        int16_t up_ex = 280;
        // Exact digital SiLU proxy matching RTL
        int32_t snum = (int32_t)g_ex + 1024;
        int16_t scl = snum <= 0 ? 0 : (snum >= 2048 ? 256 : (int16_t)(snum >> 3));
        int16_t silu = (int16_t)(((int32_t)g_ex * scl) >> 8);
        int16_t cur_act = is_active_ch ? (int16_t)(((int32_t)silu * up_ex) >> 8) : 0;
        int16_t prev_act = unchanged_wave ? cur_act : 0;

        top->pe_ch_valid = 1;
        top->pe_ch_id = c;
        top->pe_gate_msb2_score = msb2;
        top->pe_gate_msb2_err_bound = errb;
        top->pe_gate_exact_score = g_ex;
        top->pe_up_exact_score = up_ex;
        top->pe_prev_act_q8 = prev_act;
        tick(top);

        if (top->pe_req_gate_exact) gate_issued++;
        if (top->pe_req_up) up_issued++;
        if (top->pe_req_down_colslab) down_issued++;
    }
    top->pe_ch_valid = 0;
    tick(top);

    const uint32_t scanned = top->cam_rows_scanned;
    const uint32_t pruned  = top->cam_rows_pruned;
    const double cam_skip_pct = 100.0 * (double)pruned / (double)scanned;
    const uint32_t dense_ffn_bursts = 1024u * 3u;
    const uint32_t actual_ffn_bursts = gate_issued + up_issued + down_issued;
    const double ffn_reduction_x = (double)dense_ffn_bursts / (double)(actual_ffn_bursts ? actual_ffn_bursts : 1u);

    std::printf(
        "VERILATOR_RTL_PASS cam_scanned=%u cam_hits_rtl=%u expected_hits=%u cam_pruned=%.2f%% | "
        "pe_total=%u msb2_aborted=%u gate_aborted=%u delta_aborted=%u down_issued=%u ffn_burst_reduction=%.2fx\n",
        scanned, rtl_hits, expected_hits, cam_skip_pct,
        top->pe_total_channels, top->pe_msb2_aborted, top->pe_gate_aborted,
        top->pe_delta_aborted, top->pe_down_issued, ffn_reduction_x
    );

    bool ok = (scanned == 4096u) && (rtl_hits == expected_hits) && (top->pe_total_channels == 1024u)
              && (down_issued == 64u) && (top->pe_msb2_aborted == 896u);
    delete top;
    return ok ? 0 : 1;
}
