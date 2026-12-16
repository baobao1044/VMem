// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0 OR LicenseRef-Commercial
// VMem — Virtual Memory | Copyright (c) 2026 Bui Gia Bao (@baobao1044)
// Synthesizable Digital Hardware Block: 2-Bit MSB Gate-Abort + 128B Column-Slab + DeltaWave PE

`timescale 1ns/1ps

module colslab_gate_abort_pe #(
    parameter integer CH_WIDTH = 14
) (
    input  wire                clk,
    input  wire                rst_n,
    input  wire                ch_valid,
    input  wire [CH_WIDTH-1:0] ch_id,
    // Pre-accumulated 2-bit MSB gate estimate & exact signed gate/up/delta inputs (Q8.8 fixed-point)
    input  wire signed [15:0]  gate_msb2_score,
    input  wire signed [15:0]  gate_msb2_err_bound,
    input  wire signed [15:0]  gate_abort_thresh,
    input  wire signed [15:0]  gate_exact_score,
    input  wire signed [15:0]  up_exact_score,
    input  wire signed [15:0]  prev_act_q8,
    input  wire signed [15:0]  delta_eps_q8,
    input  wire                delta_wave_enable,
    // Bus request strobes (model physical HBM/GDDR6 cache-sector fetches!)
    output reg                 req_gate_exact_burst,
    output reg                 req_up_burst,
    output reg                 req_down_colslab_burst,
    output reg  [CH_WIDTH-1:0] active_ch_out,
    output reg  signed [15:0]  coeff_out,
    output reg  signed [15:0]  updated_act_out,
    // Hardware telemetry counters proving real cycle & burst savings
    output reg  [31:0]         total_channels_ctr,
    output reg  [31:0]         msb2_aborted_ctr,
    output reg  [31:0]         gate_aborted_ctr,
    output reg  [31:0]         delta_aborted_ctr,
    output reg  [31:0]         down_bursts_issued_ctr,
    output reg  [31:0]         down_bursts_saved_ctr
);

    wire signed [16:0] msb2_upper = $signed(gate_msb2_score) + $signed(gate_msb2_err_bound);
    wire msb2_can_abort = (msb2_upper <= $signed({gate_abort_thresh[15], gate_abort_thresh}));

    // Piecewise linear fast digital SiLU(g) = g * clamp((g + 4)/8, 0, 1) in Q8.8 for branchless RTL
    wire signed [15:0] sig_num = gate_exact_score + 16'sd1024; // g + 4.0 in Q8.8 (4 * 256)
    wire signed [15:0] sig_clamp = (sig_num <= 16'sd0) ? 16'sd0 :
                                   (sig_num >= 16'sd2048) ? 16'sd256 : (sig_num >>> 3);
    wire signed [31:0] silu_prod = $signed(gate_exact_score) * $signed(sig_clamp);
    /* verilator lint_off UNUSEDSIGNAL */
    wire signed [15:0] silu_q8 = silu_prod[23:8];

    wire gate_exact_dead = (gate_exact_score <= gate_abort_thresh) || (silu_q8 == 16'sd0);

    wire signed [31:0] swiglu_prod = $signed(silu_q8) * $signed(up_exact_score);
    wire signed [15:0] cur_act_q8 = (msb2_can_abort || gate_exact_dead) ? 16'sd0 : swiglu_prod[23:8];
    /* verilator lint_on UNUSEDSIGNAL */

    wire signed [15:0] delta_val_q8 = delta_wave_enable ? (cur_act_q8 - prev_act_q8) : cur_act_q8;
    wire signed [15:0] abs_delta = (delta_val_q8 < 16'sd0) ? (-delta_val_q8) : delta_val_q8;
    wire delta_too_small = (abs_delta <= delta_eps_q8);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            req_gate_exact_burst   <= 1'b0;
            req_up_burst           <= 1'b0;
            req_down_colslab_burst <= 1'b0;
            active_ch_out          <= {CH_WIDTH{1'b0}};
            coeff_out              <= 16'sd0;
            updated_act_out        <= 16'sd0;
            total_channels_ctr     <= 32'd0;
            msb2_aborted_ctr       <= 32'd0;
            gate_aborted_ctr       <= 32'd0;
            delta_aborted_ctr      <= 32'd0;
            down_bursts_issued_ctr <= 32'd0;
            down_bursts_saved_ctr  <= 32'd0;
        end else begin
            req_gate_exact_burst   <= 1'b0;
            req_up_burst           <= 1'b0;
            req_down_colslab_burst <= 1'b0;

            if (ch_valid) begin
                total_channels_ctr <= total_channels_ctr + 32'd1;
                active_ch_out      <= ch_id;
                updated_act_out    <= cur_act_q8;

                if (msb2_can_abort) begin
                    // Early-Abort Tier 1: skips exact W_gate LSBs, skips W_up, skips W_down unless delta fires!
                    msb2_aborted_ctr <= msb2_aborted_ctr + 32'd1;
                    if (!delta_wave_enable || delta_too_small) begin
                        delta_aborted_ctr     <= delta_aborted_ctr + 32'd1;
                        down_bursts_saved_ctr <= down_bursts_saved_ctr + 32'd1;
                    end else begin
                        req_down_colslab_burst <= 1'b1;
                        coeff_out              <= delta_val_q8;
                        down_bursts_issued_ctr <= down_bursts_issued_ctr + 32'd1;
                    end
                end else begin
                    req_gate_exact_burst <= 1'b1;
                    if (gate_exact_dead) begin
                        gate_aborted_ctr <= gate_aborted_ctr + 32'd1;
                        if (!delta_wave_enable || delta_too_small) begin
                            delta_aborted_ctr     <= delta_aborted_ctr + 32'd1;
                            down_bursts_saved_ctr <= down_bursts_saved_ctr + 32'd1;
                        end else begin
                            req_down_colslab_burst <= 1'b1;
                            coeff_out              <= delta_val_q8;
                            down_bursts_issued_ctr <= down_bursts_issued_ctr + 32'd1;
                        end
                    end else begin
                        req_up_burst <= 1'b1;
                        if (delta_too_small) begin
                            delta_aborted_ctr     <= delta_aborted_ctr + 32'd1;
                            down_bursts_saved_ctr <= down_bursts_saved_ctr + 32'd1;
                        end else begin
                            req_down_colslab_burst <= 1'b1;
                            coeff_out              <= delta_val_q8;
                            down_bursts_issued_ctr <= down_bursts_issued_ctr + 32'd1;
                        end
                    end
                end
            end
        end
    end

endmodule
