// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Synthesizable Top-Level SoC Tile: Resonant-ColSlab Hardware Accelerator

`timescale 1ns/1ps

module resonant_colslab_top (
    input  wire               clk,
    input  wire               rst_n,
    // Port A: L2 Phase-CAM Streaming Filter
    input  wire               cam_valid_in,
    input  wire [127:0]       cam_query_sig,
    input  wire [127:0]       cam_row_sig,
    input  wire [15:0]        cam_row_norm_u16,
    input  wire [17:0]        cam_row_idx_in,
    input  wire [23:0]        cam_threshold_score,
    output wire               cam_cand_valid,
    output wire [17:0]        cam_cand_row_idx,
    output wire [23:0]        cam_cand_score,
    output wire [31:0]        cam_rows_scanned,
    output wire [31:0]        cam_rows_pruned,
    // Port B: Column-Slab Gate-Abort + DeltaWave Processing Element
    input  wire               pe_ch_valid,
    input  wire [13:0]        pe_ch_id,
    input  wire signed [15:0] pe_gate_msb2_score,
    input  wire signed [15:0] pe_gate_msb2_err_bound,
    input  wire signed [15:0] pe_gate_abort_thresh,
    input  wire signed [15:0] pe_gate_exact_score,
    input  wire signed [15:0] pe_up_exact_score,
    input  wire signed [15:0] pe_prev_act_q8,
    input  wire signed [15:0] pe_delta_eps_q8,
    input  wire               pe_delta_wave_enable,
    output wire               pe_req_gate_exact,
    output wire               pe_req_up,
    output wire               pe_req_down_colslab,
    output wire [13:0]        pe_active_ch_out,
    output wire signed [15:0] pe_coeff_out,
    output wire signed [15:0] pe_updated_act_out,
    output wire [31:0]        pe_total_channels,
    output wire [31:0]        pe_msb2_aborted,
    output wire [31:0]        pe_gate_aborted,
    output wire [31:0]        pe_delta_aborted,
    output wire [31:0]        pe_down_issued,
    output wire [31:0]        pe_down_saved
);

    l2_phase_cam_unit #(
        .SIG_BITS(128),
        .IDX_WIDTH(18)
    ) u_cam (
        .clk              (clk),
        .rst_n            (rst_n),
        .valid_in         (cam_valid_in),
        .query_sig        (cam_query_sig),
        .row_sig          (cam_row_sig),
        .row_norm_u16     (cam_row_norm_u16),
        .row_idx_in       (cam_row_idx_in),
        .threshold_score  (cam_threshold_score),
        .cand_valid       (cam_cand_valid),
        .cand_row_idx     (cam_cand_row_idx),
        .cand_score       (cam_cand_score),
        .rows_scanned_ctr (cam_rows_scanned),
        .rows_pruned_ctr  (cam_rows_pruned)
    );

    colslab_gate_abort_pe #(
        .CH_WIDTH(14)
    ) u_pe (
        .clk                   (clk),
        .rst_n                 (rst_n),
        .ch_valid              (pe_ch_valid),
        .ch_id                 (pe_ch_id),
        .gate_msb2_score       (pe_gate_msb2_score),
        .gate_msb2_err_bound   (pe_gate_msb2_err_bound),
        .gate_abort_thresh     (pe_gate_abort_thresh),
        .gate_exact_score      (pe_gate_exact_score),
        .up_exact_score        (pe_up_exact_score),
        .prev_act_q8           (pe_prev_act_q8),
        .delta_eps_q8          (pe_delta_eps_q8),
        .delta_wave_enable     (pe_delta_wave_enable),
        .req_gate_exact_burst  (pe_req_gate_exact),
        .req_up_burst          (pe_req_up),
        .req_down_colslab_burst(pe_req_down_colslab),
        .active_ch_out         (pe_active_ch_out),
        .coeff_out             (pe_coeff_out),
        .updated_act_out       (pe_updated_act_out),
        .total_channels_ctr    (pe_total_channels),
        .msb2_aborted_ctr      (pe_msb2_aborted),
        .gate_aborted_ctr      (pe_gate_aborted),
        .delta_aborted_ctr     (pe_delta_aborted),
        .down_bursts_issued_ctr(pe_down_issued),
        .down_bursts_saved_ctr (pe_down_saved)
    );

endmodule
