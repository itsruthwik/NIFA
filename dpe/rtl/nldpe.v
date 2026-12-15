// nldpe.v - behavioral model of `dpe`, the NL-DPE crossbar hard block (spec: dpe/spec/xbar.md).
//
// A pass: P input bit planes in, LSB first, one per cycle (w_buf_en high); each plane is multiplied by the R x C
// int8 weights and shift-added into a 32-bit accumulator per column, the MSB plane subtracted; the ACAM applies the
// mode's form and keeps the low P bits; the result drains as P bit planes, one per cycle (reg_full high).
// Weights and mode are loaded with the weight strobe (load_input_reg) or written through the hierarchy
// (`weights`, `mode_q`) by a testbench.

`timescale 1ns / 1ps

module dpe #(
    parameter KERNEL_WIDTH = 256,            // R: rows
    parameter NUM_COLS     = 256,            // C: columns
    parameter PRECISION    = 8,              // P: bits per element, 2..8
    parameter ROWS_USED    = KERNEL_WIDTH,   // rows >= ROWS_USED read as zero
    parameter COLS_USED    = NUM_COLS        // columns >= COLS_USED output zero
)(
    input  wire                    clk,
    input  wire                    reset,
    input  wire [KERNEL_WIDTH-1:0] data_in,
    input  wire [1:0]              nl_dpe_control,
    input  wire                    shift_add_control,   // reserved
    input  wire                    w_buf_en,
    input  wire                    shift_add_bypass,    // reserved
    input  wire                    load_output_reg,     // reserved
    input  wire                    load_input_reg,
    output reg                     MSB_SA_Ready,
    output wire [NUM_COLS-1:0]     data_out,
    output reg                     dpe_done,
    output reg                     reg_full,
    output wire                    shift_add_done,
    output wire                    shift_add_bypass_ctrl
);

    localparam R  = KERNEL_WIDTH;
    localparam C  = NUM_COLS;
    localparam P  = PRECISION;
    localparam BW = $clog2(P);
    localparam [31:0]   P_1  = P - 1;
    localparam [BW-1:0] LAST = P_1[BW-1:0];           // index of the MSB plane

    localparam [1:0] REGULAR = 2'd0, ACTIVATION = 2'd1, EXP = 2'd2, LOG = 2'd3;

    initial begin
        if (P < 2 || P > 8 || ROWS_USED < 1 || ROWS_USED > R || COLS_USED < 1 || COLS_USED > C) begin
            $display("ERROR dpe: PRECISION=%0d ROWS_USED=%0d COLS_USED=%0d outside 2..8, 1..%0d, 1..%0d",
                     P, ROWS_USED, COLS_USED, R, C);
            $finish;
        end
    end

    // ---- weights and mode --------------------------------------------------------------------------------------
    reg signed [P-1:0] weights [0:R*C-1];             // W[r][c] at r*C + c
    reg        [1:0]   mode_q;
    integer            wr_ptr;

    always @(posedge clk) begin
        if (reset) begin
            wr_ptr <= 0;
            mode_q <= REGULAR;
        end else if (load_input_reg) begin             // one weight per cycle, row-major
            weights[wr_ptr] <= data_in[P-1:0];
            wr_ptr          <= (wr_ptr == R*C - 1) ? 0 : wr_ptr + 1;
            mode_q          <= nl_dpe_control;
        end
    end

    // ---- input: register each plane; it fires into the accumulator the next cycle -----------------------------
    reg [R-1:0]  plane_q;
    reg          fire_v;                               // plane_q fires this cycle
    reg [BW-1:0] fire_b;                               // its plane index
    reg [BW-1:0] ld_cnt;                               // next plane index of the burst (0: between bursts)
    reg          err;                                  // protocol error, sticky (simulation only)
    reg          acam_fire;
    reg          draining;
    integer      r;

    always @(posedge clk) begin
        if (reset) begin
            fire_v <= 1'b0;
            fire_b <= 0;
            ld_cnt <= 0;
            err    <= 1'b0;
        end else begin
            fire_v <= w_buf_en;
            if (w_buf_en) begin
                for (r = 0; r < R; r = r + 1)
                    plane_q[r] <= (r < ROWS_USED) ? data_in[r] : 1'b0;
                fire_b <= ld_cnt;
                ld_cnt <= (ld_cnt == LAST) ? 0 : ld_cnt + 1'b1;
                if (ld_cnt == 0 && !MSB_SA_Ready) err <= 1'b1;   // burst started while not ready
            end else if (ld_cnt != 0) begin
                err <= 1'b1;                                       // gap inside a burst
            end
            if (acam_fire && draining) err <= 1'b1;                // output register still draining
        end
    end

    // ---- accumulator: acc[c] = sum_b +-(s_b[c] << b), s_b[c] = sum of W[r][c] over the rows set in plane b --------
    reg signed [31:0] acc [0:C-1];
    reg signed [31:0] s;
    integer           c, k;

    always @(posedge clk) begin
        if (fire_v) begin
            for (c = 0; c < C; c = c + 1) begin
                s = 0;
                for (k = 0; k < R; k = k + 1)
                    if (plane_q[k]) s = s + {{(32 - P){weights[k*C + c][P-1]}}, weights[k*C + c]};
                if (fire_b == 0)         acc[c] <= s;
                else if (fire_b == LAST) acc[c] <= acc[c] - (s <<< LAST);   // the MSB plane carries the sign
                else                     acc[c] <= acc[c] + (s <<< fire_b);
            end
        end
    end

    // ---- ACAM: the mode's form of y, clamped to int32, low P bits ----------------------------------------------
    function [P-1:0] acam;
        input [1:0]        mode;
        input signed [31:0] y;
        reg   signed [63:0] y64, z;
        begin
            y64 = {{32{y[31]}}, y};
            case (mode)
                REGULAR:    z = y64;
                ACTIVATION: z = y[31] ? 64'sd0 : y64;
                EXP:        z = 64'sd1 + y64 + ((y64 * y64) >>> 1);
                LOG:        z = y64 - 64'sd1;
            endcase
            if      (z >  64'sd2147483647) z =  64'sd2147483647;
            else if (z < -64'sd2147483648) z = -64'sd2147483648;
            acam = z[P-1:0];
        end
    endfunction

    reg [P-1:0] obuf [0:C-1];
    integer     j;

    always @(posedge clk) begin
        if (acam_fire)
            for (j = 0; j < C; j = j + 1)
                obuf[j] <= (j < COLS_USED) ? acam(mode_q, acc[j]) : {P{1'b0}};
    end

    // ---- control: ACAM the cycle after the MSB plane fires, then drain P planes --------------------------------
    reg [BW-1:0] drain_b;

    always @(posedge clk) begin
        if (reset) begin
            acam_fire    <= 1'b0;
            MSB_SA_Ready <= 1'b1;
            draining     <= 1'b0;
            drain_b      <= 0;
            reg_full     <= 1'b0;
            dpe_done     <= 1'b0;
        end else begin
            acam_fire <= fire_v && fire_b == LAST;
            dpe_done  <= 1'b0;
            if (w_buf_en && ld_cnt == LAST) MSB_SA_Ready <= 1'b0;   // low from the MSB fire
            if (acam_fire)                  MSB_SA_Ready <= 1'b1;   // high from the cycle after the ACAM
            if (acam_fire) begin
                draining <= 1'b1;
                reg_full <= 1'b1;
                drain_b  <= 0;
            end else if (draining) begin
                if (drain_b == LAST) begin
                    draining <= 1'b0;
                    reg_full <= 1'b0;
                    dpe_done <= 1'b1;
                end else begin
                    drain_b <= drain_b + 1'b1;
                end
            end
        end
    end

    assign shift_add_done        = acam_fire;
    assign shift_add_bypass_ctrl = 1'b0;

    genvar g;
    generate
        for (g = 0; g < C; g = g + 1) begin : g_out
            assign data_out[g] = draining & obuf[g][drain_b];
        end
    endgenerate

endmodule
