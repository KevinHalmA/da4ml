from ....types import Pipeline, minimal_kif
from .comb import _stage_has_bram, comb_logic_gen


def pipeline_logic_gen(
    csol: Pipeline,
    name: str,
    print_latency=False,
    timescale: str | None = None,
    register_layers: int = 1,
    resource_optimizations: dict[str, str | dict] | None = None,
):
    N = len(csol.solutions)
    inp_bits = [sum(map(sum, map(minimal_kif, sol.inp_qint))) for sol in csol.solutions]
    out_bits = inp_bits[1:] + [sum(map(sum, map(minimal_kif, csol.out_qint)))]
    bram_stages = [_stage_has_bram(sol) for sol in csol.solutions]

    # See verilog/pipeline.py: drop the stage_inp register for BRAM stages so
    # the BRAM internal flop becomes the inter-stage register.
    drop_stage_inp = (register_layers == 1)

    registers = [f'signal stage{i}_inp:std_logic_vector({width - 1} downto 0);' for i, width in enumerate(inp_bits)]
    for i in range(0, register_layers - 1):
        registers += [f'signal stage{j}_inp_copy{i}:std_logic_vector({width - 1} downto 0);' for j, width in enumerate(inp_bits)]
    wires = [f'signal stage{i}_out:std_logic_vector({width - 1} downto 0);' for i, width in enumerate(out_bits)]

    comb_logic = []
    combinational_assigns = []
    for i in range(N):
        clk_bind = 'clk=>clk,' if bram_stages[i] else ''
        comb_logic.append(
            f'stage{i}:entity work.{name}_stage{i} port map({clk_bind}model_inp=>stage{i}_inp,model_out=>stage{i}_out);'
        )
        if drop_stage_inp and bram_stages[i]:
            src = 'model_inp' if i == 0 else f'stage{i - 1}_out'
            combinational_assigns.append(f'stage{i}_inp <= {src};')

    if register_layers == 1:
        serial_logic = []
        if not (drop_stage_inp and bram_stages[0]):
            serial_logic.append('stage0_inp <= model_inp;')
        for i in range(1, N):
            if not (drop_stage_inp and bram_stages[i]):
                serial_logic.append(f'stage{i}_inp <= stage{i - 1}_out;')
    else:
        serial_logic = ['stage0_inp_copy0 <= model_inp;']
        for j in range(1, register_layers - 1):
            serial_logic.append(f'stage0_inp_copy{j} <= stage0_inp_copy{j - 1};')
        serial_logic.append(f'stage0_inp <= stage0_inp_copy{register_layers - 2};')
        for i in range(1, N):
            serial_logic.append(f'stage{i}_inp_copy0 <= stage{i - 1}_out;')
            for j in range(1, register_layers - 1):
                serial_logic.append(f'stage{i}_inp_copy{j} <= stage{i}_inp_copy{j - 1};')
            serial_logic.append(f'stage{i}_inp <= stage{i}_inp_copy{register_layers - 2};')

    serial_logic += [f'model_out <= stage{N - 1}_out;']

    blk = '\n    '

    module = f"""library ieee;
use ieee.std_logic_1164.all;
entity {name} is port(
    clk:in std_logic;
    model_inp:in std_logic_vector({inp_bits[0] - 1} downto 0);
    model_out:out std_logic_vector({out_bits[-1] - 1} downto 0));
end entity {name};

architecture rtl of {name} is
    {blk.join(registers)}
    {blk.join(wires)}

begin
    {blk.join(combinational_assigns + comb_logic)}

    process(clk) begin
        if rising_edge(clk) then
            {f'{blk}        '.join(serial_logic)}
        end if;
    end process;
end architecture rtl;
"""

    ret: dict[str, str] = {}
    for i, s in enumerate(csol.solutions):
        stage_name = f'{name}_stage{i}'
        ret[stage_name] = comb_logic_gen(s, stage_name, print_latency=print_latency, timescale=timescale, resource_optimizations=resource_optimizations)
    ret[name] = module
    return ret
