`timescale 1ns / 1ps

module lookup_table_block #(
    parameter BW_IN  = 8,
    parameter BW_OUT = 8,
    parameter MEM_FILE = "whatever.mem"
) (
    input                  clk,
    input  [BW_IN-1:0]     in,
    output [BW_OUT-1:0]    out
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