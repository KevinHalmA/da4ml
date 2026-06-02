from ....types import Pipeline, minimal_kif
from .comb import _stage_has_clocked, comb_logic_gen


def pipeline_logic_gen(
    csol: Pipeline,
    name: str,
    print_latency=False,
    timescale: str | None = '`timescale 1 ns / 1 ps',
    register_layers: int = 1,
    resource_optimizations: dict[str, str] | None = None,
):
    N = len(csol.solutions)
    inp_bits = [sum(map(sum, map(minimal_kif, sol.inp_qint))) for sol in csol.solutions]
    out_bits = inp_bits[1:] + [sum(map(sum, map(minimal_kif, csol.out_qint)))]
    clocked_stages = [_stage_has_clocked(sol) for sol in csol.solutions]

    # Drop the wrapper's stage_inp register on clocked stages: the BRAM
    # readout / DSP P-register replaces it, saving one cycle of latency
    # and ``width`` FFs per clocked stage. Incompatible with
    # ``register_layers > 1`` (those delay layers assume a registered
    # stage_inp), so fall back to the regular register in that case.
    drop_stage_inp = (register_layers == 1)

    registers = []
    combinational_assigns = []
    for i, width in enumerate(inp_bits):
        if drop_stage_inp and clocked_stages[i]:
            registers.append(f'wire [{width - 1}:0] stage{i}_inp;')
            src = 'model_inp' if i == 0 else f'stage{i - 1}_out'
            combinational_assigns.append(f'assign stage{i}_inp = {src};')
        else:
            registers.append(f'reg [{width - 1}:0] stage{i}_inp;')
    for layer in range(0, register_layers - 1):
        registers += [f'reg [{width - 1}:0] stage{j}_inp_copy{layer};' for j, width in enumerate(inp_bits)]
    wires = [f'wire [{width - 1}:0] stage{i}_out;' for i, width in enumerate(out_bits)]

    # Clocked stages need ``clk`` bound; combinational stages do not, so
    # non-clocked designs stay byte-identical to before.
    comb_logic = []
    for i in range(N):
        clk_bind = '.clk(clk), ' if clocked_stages[i] else ''
        comb_logic.append(
            f'{name}_stage{i} stage{i} ({clk_bind}.model_inp(stage{i}_inp), .model_out(stage{i}_out));'
        )

    if register_layers == 1:
        serial_logic = []
        # stage0_inp register only if not dropped
        if not (drop_stage_inp and clocked_stages[0]):
            serial_logic.append('stage0_inp <= model_inp;')
        for i in range(1, N):
            if not (drop_stage_inp and clocked_stages[i]):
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

    sep0 = '\n    '
    sep1 = '\n        '

    comb_assign_block = (sep0.join(combinational_assigns) + sep0) if combinational_assigns else ''

    module = f"""module {name} (
    input clk,
    input [{inp_bits[0] - 1}:0] model_inp,
    output reg [{out_bits[-1] - 1}:0] model_out
);

    {sep0.join(registers)}
    {sep0.join(wires)}

    {comb_assign_block}{sep0.join(comb_logic)}

    always @(posedge clk) begin
        {sep1.join(serial_logic)}
    end
endmodule
"""

    if timescale:
        module = f'{timescale}\n\n{module}'

    ret: dict[str, str] = {}
    for i, s in enumerate(csol.solutions):
        stage_name = f'{name}_stage{i}'
        ret[stage_name] = comb_logic_gen(s, stage_name, print_latency=print_latency, timescale=timescale, resource_optimizations=resource_optimizations)
    ret[name] = module
    return ret
