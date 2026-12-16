// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Synthesizable Digital Hardware Block: L2 Phase-CAM (128-bit XNOR + POPCNT Streaming Unit)

`timescale 1ns/1ps

module l2_phase_cam_unit #(
    parameter integer SIG_BITS = 128,
    parameter integer IDX_WIDTH = 18
) (
    input  wire                   clk,
    input  wire                   rst_n,
    input  wire                   valid_in,
    input  wire [SIG_BITS-1:0]    query_sig,
    input  wire [SIG_BITS-1:0]    row_sig,
    input  wire [15:0]            row_norm_u16,
    input  wire [IDX_WIDTH-1:0]   row_idx_in,
    input  wire [23:0]            threshold_score,
    output reg                    cand_valid,
    output reg  [IDX_WIDTH-1:0]   cand_row_idx,
    output reg  [23:0]            cand_score,
    output reg  [31:0]            rows_scanned_ctr,
    output reg  [31:0]            rows_pruned_ctr
);

    // Stage 1: Combinational XNOR + balanced 128-bit popcount tree
    wire [SIG_BITS-1:0] xnor_vec = ~(query_sig ^ row_sig);

    reg [7:0] popcnt_stage1;
    integer i;
    reg [7:0] acc_tmp;
    always @(*) begin
        acc_tmp = 8'd0;
        for (i = 0; i < SIG_BITS; i = i + 1) begin
            acc_tmp = acc_tmp + {7'd0, xnor_vec[i]};
        end
        popcnt_stage1 = acc_tmp;
    end

    reg                 s1_valid;
    reg [7:0]           s1_sim;
    reg [15:0]          s1_norm;
    reg [IDX_WIDTH-1:0] s1_idx;

    localparam [31:0] SIG_BITS_U32 = SIG_BITS;
    localparam [7:0] HALF_BITS = SIG_BITS_U32[8:1];
    wire [7:0] pos_margin = (popcnt_stage1 > HALF_BITS) ? (popcnt_stage1 - HALF_BITS) : 8'd0;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1_valid <= 1'b0;
            s1_sim   <= 8'd0;
            s1_norm  <= 16'd0;
            s1_idx   <= {IDX_WIDTH{1'b0}};
        end else begin
            s1_valid <= valid_in;
            s1_sim   <= pos_margin;
            s1_norm  <= row_norm_u16;
            s1_idx   <= row_idx_in;
        end
    end

    // Stage 2: Pipelined norm * angular-alignment score + DRAM fetch gate comparator
    wire [23:0] est_score = {16'd0, s1_sim} * {8'd0, s1_norm};

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cand_valid       <= 1'b0;
            cand_row_idx     <= {IDX_WIDTH{1'b0}};
            cand_score       <= 24'd0;
            rows_scanned_ctr <= 32'd0;
            rows_pruned_ctr  <= 32'd0;
        end else begin
            cand_valid <= 1'b0;
            if (s1_valid) begin
                rows_scanned_ctr <= rows_scanned_ctr + 32'd1;
                if (est_score >= threshold_score) begin
                    cand_valid   <= 1'b1;
                    cand_row_idx <= s1_idx;
                    cand_score   <= est_score;
                end else begin
                    // Pruned row: never issues a 128B GDDR6/HBM weight read burst!
                    rows_pruned_ctr <= rows_pruned_ctr + 32'd1;
                end
            end
        end
    end

endmodule
