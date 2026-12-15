// ============================================================================
// tb_dpe.v — testbench of the `dpe` behavior model (dpe/rtl/dpe_nldpe.v, dpe/spec/xbar.md). The runner
// dpe/tb/run_dpe.py writes the case files and compares this testbench's lines with the block model (dpe/utils/nldpe.py).
//
// The producer: pass m is offered at cycle offer_m; its burst starts at the first cycle >= offer_m with MSB_SA_Ready
// high and no burst in progress, P plane words one per cycle under w_buf_en (plane b = bit b of every input).
// Logged, one line per event, cycle tc (cycle 0 is the first cycle after reset):
//   EV <tc> <m> load_start | load_end        the burst's first and last plane
//   EV <tc> <m> compute_start | msb_fire     the first and the MSB plane fire (dut.fire_v, dut.fire_b)
//   EV <tc> <m> acam_done                    the ACAM fires (dut.acam_fire)
//   EV <tc> <m> drain_start | drain_end      the first and last cycle of reg_full
//   EV <tc> <m> busy | ready                MSB_SA_Ready falls; it rises again
//   EV <tc> <m> shift_add_done | dpe_done   the two status pulses
//   OUT <m> <b> <hex>                        drain plane b of pass m (data_out, C bits)
// Also checked: the sticky `err` flag (a burst while not ready, a gap, the output register binding), a watchdog.
// Weights and mode: preloaded through the hierarchy after reset from w.mem (row-major) and +MODE (spec §3).
// ============================================================================
`timescale 1ns / 1ps

`ifndef R_TB
  `define R_TB 16
`endif
`ifndef C_TB
  `define C_TB 8
`endif
`ifndef P_TB
  `define P_TB 8
`endif
`ifndef RU_TB
  `define RU_TB `R_TB
`endif
`ifndef CU_TB
  `define CU_TB `C_TB
`endif

module tb_dpe;
    localparam R = `R_TB, C = `C_TB, P = `P_TB, RU = `RU_TB, CU = `CU_TB;
    localparam MAXM = 16;

    reg clk = 1'b0;
    always #5 clk = ~clk;
    reg reset = 1'b1;

    reg  [R-1:0] data_in = 0;
    reg          w_buf_en = 1'b0;
    wire         MSB_SA_Ready, dpe_done, reg_full, shift_add_done, shift_add_bypass_ctrl;
    wire [C-1:0] data_out;

    dpe #(.KERNEL_WIDTH(R), .NUM_COLS(C), .PRECISION(P), .ROWS_USED(RU), .COLS_USED(CU)) dut (
        .clk(clk), .reset(reset), .data_in(data_in), .nl_dpe_control(2'b00), .shift_add_control(1'b0),
        .w_buf_en(w_buf_en), .shift_add_bypass(1'b0), .load_output_reg(1'b0), .load_input_reg(1'b0),
        .MSB_SA_Ready(MSB_SA_Ready), .data_out(data_out), .dpe_done(dpe_done), .reg_full(reg_full),
        .shift_add_done(shift_add_done), .shift_add_bypass_ctrl(shift_add_bypass_ctrl));

    // ---- case files ------------------------------------------------------------------------------------------------
    reg [8*256-1:0] vdir, fn;
    reg [P-1:0] wmem [0:R*C-1];
    reg [R-1:0] planes [0:MAXM*P-1];                 // pass m, plane b
    integer offer [0:MAXM-1];
    integer M, mode, tmax, fd, rc, i, k;

    task load;
        begin
            $sformat(fn, "%0s/w.mem", vdir);
            $readmemh(fn, wmem);
            $sformat(fn, "%0s/x.mem", vdir);
            $readmemh(fn, planes, 0, M*P - 1);
            $sformat(fn, "%0s/offers.txt", vdir);
            fd = $fopen(fn, "r");
            for (i = 0; i < M; i = i + 1) rc = $fscanf(fd, "%d", offer[i]);
            $fclose(fd);
        end
    endtask

    // ---- monitor + driver (cycle tc, just after the edge) ----------------------------------------------------------
    integer tc = 0;
    always @(posedge clk) if (!reset) tc <= tc + 1;
    integer sent = 0, plane = -1;                    // the pass being sent and its plane (-1: none)
    integer fired = 0, acams = 0, drains = 0, drain_b = 0, busies = 0, readies = 0, sads = 0, dones = 0;
    reg rdy_d = 1'b1, full_d = 1'b0, running = 1'b0;
    always @(posedge clk) begin
        #2;
        if (running) begin
            // -- the block's outputs and state in this cycle --
            if (dut.fire_v && dut.fire_b == 0) $display("EV %0d %0d compute_start", tc, fired);
            if (dut.fire_v && dut.fire_b == P - 1) begin
                $display("EV %0d %0d msb_fire", tc, fired);
                fired = fired + 1;
            end
            if (dut.acam_fire) begin $display("EV %0d %0d acam_done", tc, acams); acams = acams + 1; end
            if (reg_full) begin
                if (!full_d) $display("EV %0d %0d drain_start", tc, drains);
                $display("OUT %0d %0d %h", drains, drain_b, data_out);
                drain_b = drain_b + 1;
                if (drain_b == P) begin
                    $display("EV %0d %0d drain_end", tc, drains);
                    drains = drains + 1;
                    drain_b = 0;
                end
            end
            full_d = reg_full;
            if (!MSB_SA_Ready && rdy_d) begin $display("EV %0d %0d busy", tc, busies); busies = busies + 1; end
            if (MSB_SA_Ready && !rdy_d) begin $display("EV %0d %0d ready", tc, readies); readies = readies + 1; end
            rdy_d = MSB_SA_Ready;
            if (shift_add_done) begin $display("EV %0d %0d shift_add_done", tc, sads); sads = sads + 1; end
            if (dpe_done) begin $display("EV %0d %0d dpe_done", tc, dones); dones = dones + 1; end
            // -- the producer --
            w_buf_en = 1'b0;
            data_in = 0;
            if (plane < 0 && sent < M && tc >= offer[sent] && MSB_SA_Ready) begin
                $display("EV %0d %0d load_start", tc, sent);
                plane = 0;
            end
            if (plane >= 0) begin
                w_buf_en = 1'b1;
                data_in = planes[sent * P + plane];
                if (plane == P - 1) begin $display("EV %0d %0d load_end", tc, sent); plane = -1; sent = sent + 1; end
                else plane = plane + 1;
            end
        end
    end

    // ---- main ------------------------------------------------------------------------------------------------------
    initial begin
        if (!$value$plusargs("VDIR=%s", vdir)) begin $display("[tb_dpe] ERROR: +VDIR required"); $finish; end
        if (!$value$plusargs("M=%d", M)) M = 1;
        if (!$value$plusargs("MODE=%d", mode)) mode = 0;
        if (!$value$plusargs("TMAX=%d", tmax)) tmax = 10000;
        if (M > MAXM) begin $display("[tb_dpe] ERROR: M %0d > MAXM %0d", M, MAXM); $finish; end
        load;
        repeat (3) @(posedge clk);
        #1 reset = 1'b0;
        for (k = 0; k < R*C; k = k + 1) dut.weights[k] = wmem[k];
        dut.mode_q = mode;
        running = 1'b1;
        while (dones < M && tc < tmax) @(posedge clk);
        repeat (2) @(posedge clk);                   // a late stray event would still be logged
        #3;
        if (dut.err) $display("[tb_dpe] ERROR: err flag set");
        else if (tc >= tmax) $display("[tb_dpe] ERROR: watchdog at %0d", tc);
        else $display("[tb_dpe] DONE");
        $finish;
    end
endmodule
