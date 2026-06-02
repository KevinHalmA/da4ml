library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use std.textio.all;
use ieee.std_logic_textio.all;

-- Synchronous BRAM-backed ROM. Vivado/Quartus only infer BRAM from a clocked
-- read pattern; a purely combinational ROM goes to LUTRAM. The output register
-- adds one clock of read latency. The pipeliner places BRAM lookups in dedicated
-- stages so this latency aligns with the inter-stage register.
entity lookup_table_block is
	generic (
		BW_IN    : positive := 8;
		BW_OUT   : positive := 8;
		MEM_FILE : string   := "whatever.mem"
	);
	port (
		clk  : in  std_logic;
		inp  : in  std_logic_vector(BW_IN - 1 downto 0);
		outp : out std_logic_vector(BW_OUT - 1 downto 0)
	);
end entity lookup_table_block;

architecture rtl of lookup_table_block is
	subtype rom_index_t is natural range 0 to (2 ** BW_IN) - 1;
	type rom_array_t is array (rom_index_t) of std_logic_vector(BW_OUT - 1 downto 0);

	impure function init_rom return rom_array_t is
		file rom_file : text;
		variable rom_data : rom_array_t := (others => (others => '0'));
		variable line_in  : line;
		variable idx      : integer := 0;
		variable temp_val : std_logic_vector(((BW_OUT + 3) / 4) * 4 - 1 downto 0);
	begin
		file_open(rom_file, MEM_FILE, read_mode);

	while not endfile(rom_file) loop
		exit when idx > rom_index_t'high;
		readline(rom_file, line_in);
		hread(line_in, temp_val);
		rom_data(idx) := temp_val(BW_OUT - 1 downto 0);
		idx := idx + 1;
	end loop;

	file_close(rom_file);
	return rom_data;
	end function init_rom;

	signal ROM_CONTENTS : rom_array_t := init_rom;
	signal readout      : std_logic_vector(BW_OUT - 1 downto 0) := (others => '0');

	attribute rom_style : string;
	attribute rom_style of ROM_CONTENTS : signal is "block";
	attribute ram_style : string;
	attribute ram_style of ROM_CONTENTS : signal is "block";
begin
	process(clk)
	begin
		if rising_edge(clk) then
			readout <= ROM_CONTENTS(to_integer(unsigned(inp)));
		end if;
	end process;
	outp <= readout;
end architecture rtl;
