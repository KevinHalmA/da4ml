`timescale 1ns / 1ps

// Two unrelated ROMs packed into one RAMB18 via the dual-port pattern.
// Each port serves one lookup; the high address bit selects the table
// (lower half = A, upper half = B). The codegen emits this module when
// mark_bram(pair_within_stage=True) tags two same-stage BRAM lookups
// with matching (BW_IN, BW_OUT) geometry. Functional behaviour is
// identical to a pair of `lookup_table_block` instances; only the
// physical tile mapping changes.
module lookup_table_block_paired #(
    parameter BW_IN  = 8,
    parameter BW_OUT = 8,
    parameter MEM_FILE = "whatever_paired.mem"
) (
    input                clk,
    input  [BW_IN-1:0]   in_a,
    input  [BW_IN-1:0]   in_b,
    output [BW_OUT-1:0]  out_a,
    output [BW_OUT-1:0]  out_b
);

  (* rom_style = "block", ram_style = "block" *)
  reg [BW_OUT-1:0] lut_rom [0:(2<<BW_IN)-1];
  reg [BW_OUT-1:0] reg_a, reg_b;

  initial begin
    $readmemh(MEM_FILE, lut_rom);
  end

  assign out_a = reg_a;
  assign out_b = reg_b;

  always @(posedge clk) begin
    reg_a <= lut_rom[{1'b0, in_a}];
    reg_b <= lut_rom[{1'b1, in_b}];
  end

endmodule
