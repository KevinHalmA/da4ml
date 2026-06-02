`timescale 1ns / 1ps

// Synchronous BRAM-backed ROM. The clocked `readout` register is the
// BRAM's mandatory output flop and provides the 1-cycle read latency
// that Vivado / Quartus require for RAMB18 / RAMB36 inference. The
// codegen places lookups using this module in dedicated clocked stages
// (see trace/pipeline.py::mark_bram) so that the read latency aligns
// with the inter-stage register.
//
// `keep_hierarchy` is deliberately omitted: combined with rom_style,
// it would force one BRAM tile per instance and prevent Vivado from
// packing two small ROMs into a single tile or downgrading tiny ROMs
// to distributed LUT.
module lookup_table_block #(
    parameter BW_IN  = 8,
    parameter BW_OUT = 8,
    parameter MEM_FILE = "whatever.mem"
) (
    input                clk,
    input  [BW_IN-1:0]   in,
    output [BW_OUT-1:0]  out
);

  (* rom_style = "block", ram_style = "block" *)
  reg [BW_OUT-1:0] lut_rom [0:(1<<BW_IN)-1];
  reg [BW_OUT-1:0] readout;

  initial begin
    $readmemh(MEM_FILE, lut_rom);
  end

  assign out = readout;

  always @(posedge clk) begin
    readout <= lut_rom[in];
  end

endmodule
