`timescale 1ns / 1ps

// DSP-backed variable multiplier. The combination of a registered output
// and the `use_dsp = "yes"` attribute is the canonical pattern Vivado
// matches when inferring a DSP48E2. Uses the P-register only for a
// one-cycle internal latency; the codegen drops the wrapper's stage_inp
// register on stages containing this module so the cost is identical to
// a non-DSP stage.
//
// `keep_hierarchy` is deliberately omitted so Vivado can pack multiple
// small multiplies into one slice or downgrade tiny ones to LUTs.
module multiplier_dsp #(
    parameter BW_INPUT0 = 32,
    parameter BW_INPUT1 = 32,
    parameter SIGNED0 = 0,
    parameter SIGNED1 = 0,
    parameter BW_OUT = 32
) (
    input                  clk,
    input  [BW_INPUT0-1:0] in0,
    input  [BW_INPUT1-1:0] in1,
    output [BW_OUT-1:0]    out
);

  localparam BW_BUF = BW_INPUT0 + BW_INPUT1;

  // verilator lint_off UNUSEDSIGNAL
  (* use_dsp = "yes" *)
  reg [BW_BUF-1:0] out_reg;
  // verilator lint_on UNUSEDSIGNAL

  generate
    if (SIGNED0 == 1 && SIGNED1 == 1) begin : signed_signed
      always @(posedge clk) out_reg <= $signed(in0) * $signed(in1);
    end else if (SIGNED0 == 1 && SIGNED1 == 0) begin : signed_unsigned
      always @(posedge clk) out_reg <= $signed(in0) * $signed({1'b0, in1});
    end else if (SIGNED0 == 0 && SIGNED1 == 1) begin : unsigned_signed
      always @(posedge clk) out_reg <= $signed({1'b0, in0}) * $signed(in1);
    end else begin : unsigned_unsigned
      always @(posedge clk) out_reg <= in0 * in1;
    end
  endgenerate

  assign out = out_reg[BW_OUT-1:0];

endmodule
