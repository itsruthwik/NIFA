// nldpe_blackbox.v - the port list of the `dpe` hard block for VTR (spec: dpe/spec/xbar.md §3); no body.
//
// VTR binds every `dpe` instance to the architecture's <model name="dpe"> (vtr/arch/nl_dpe_<R>x<C>_auto.xml), whose
// pins give the widths. The ports must equal nldpe.v's (rtl/tools/check_twins.py checks this).

`timescale 1ns / 1ps

(* blackbox *)
module dpe #(
    parameter KERNEL_WIDTH = 256,     // R
    parameter NUM_COLS     = 256      // C
)(
    input  wire                    clk,
    input  wire                    reset,
    input  wire [KERNEL_WIDTH-1:0] data_in,
    input  wire [1:0]              nl_dpe_control,
    input  wire                    shift_add_control,
    input  wire                    w_buf_en,
    input  wire                    shift_add_bypass,
    input  wire                    load_output_reg,
    input  wire                    load_input_reg,
    output wire                    MSB_SA_Ready,
    output wire [NUM_COLS-1:0]     data_out,
    output wire                    dpe_done,
    output wire                    reg_full,
    output wire                    shift_add_done,
    output wire                    shift_add_bypass_ctrl
);
    // No body: VTR maps every instance to the <model name="dpe"> hard block.
endmodule
