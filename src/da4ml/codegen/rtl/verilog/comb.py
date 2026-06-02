from hashlib import sha256
from math import ceil, log2
from uuid import UUID

import numpy as np

from ....types import CombLogic, Op, QInterval, minimal_kif


def make_neg(lines: list[str], idx: int, qint: QInterval, v0_name: str, neg_repo: dict[int, tuple[int, str]]):
    if idx == 21568:
        pass
    if idx in neg_repo:
        return neg_repo[idx]
    _min, _max, step = qint
    bw0 = sum(minimal_kif(qint))
    bw_neg = sum(minimal_kif(QInterval(-_max, -_min, step)))
    was_signed = int(_min < 0)
    lines.append(
        f'wire [{bw_neg - 1}:0] v{idx}_neg; negative #({bw0}, {bw_neg}, {was_signed}) op_neg_{idx} ({v0_name}, v{idx}_neg);'
    )
    bw0 = bw_neg
    v0_name = f'v{idx}_neg'
    neg_repo[idx] = (bw0, v0_name)
    return bw0, v0_name


def gen_memfile(sol: CombLogic, op: Op) -> str:
    assert op.opcode == 8
    assert sol.lookup_tables is not None
    # Lookup op.data carries the table index in bits [31:0] and codegen-only
    # flags (e.g. impl in bit 32) in the upper bits.
    table_idx = op.data & 0xFFFFFFFF
    table = sol.lookup_tables[table_idx]
    width = sum(table.spec.out_kif)
    ndigits = ceil(width / 4)
    data = table.padded_table(sol.ops[op.id0].qint)
    mem_lines = [f'{hex(value)[2:].upper().zfill(ndigits)}' for value in data & ((1 << width) - 1)]
    return '\n'.join(mem_lines)


def get_table_name_memfile(sol: CombLogic, op: Op) -> tuple[str, str]:
    memfile = gen_memfile(sol, op)
    hash_obj = sha256(memfile.encode('utf-8'))
    _int = int(hash_obj.hexdigest()[:32], 16)
    uuid = UUID(int=_int, version=4)
    return f'table_{str(uuid)}.mem', memfile


def gen_paired_memfile(sol: CombLogic, op_a: Op, op_b: Op) -> str:
    """Concatenated memfile for a paired BRAM: table A in the lower half
    of the address space, table B in the upper half."""
    return gen_memfile(sol, op_a) + '\n' + gen_memfile(sol, op_b)


def get_paired_table_name_memfile(sol: CombLogic, op_a: Op, op_b: Op) -> tuple[str, str]:
    memfile = gen_paired_memfile(sol, op_a, op_b)
    hash_obj = sha256(memfile.encode('utf-8'))
    _int = int(hash_obj.hexdigest()[:32], 16)
    uuid = UUID(int=_int, version=4)
    return f'table_paired_{str(uuid)}.mem', memfile


_BRAM_PAIR_HINT_BIT = 1 << 4   # mirrors trace/pipeline.py
_RAMB18_BITS = 18432           # capacity bound for pair eligibility


def _compute_bram_pairings(sol: CombLogic) -> tuple[dict[int, int], dict[int, int]]:
    """Group same-stage BRAM-promoted lookups with matching
    ``(bw_in, bw_out)`` into pairs that fit one RAMB18 tile.

    Returns ``(pair_a_of, pair_b_of)``: each pair has the lower-index op
    as A (emits the paired module) and the higher-index op as B (skipped
    at emission)."""
    from collections import defaultdict

    groups: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i, op in enumerate(sol.ops):
        if op.opcode != 8 or not ((op.data >> 32) & 1):
            continue
        if not (op.impl & _BRAM_PAIR_HINT_BIT):
            continue
        bw_in = sum(minimal_kif(sol.ops[op.id0].qint))
        bw_out = sum(minimal_kif(op.qint))
        if (2 << bw_in) * bw_out > _RAMB18_BITS:
            continue
        groups[(bw_in, bw_out)].append(i)

    pair_a_of: dict[int, int] = {}
    pair_b_of: dict[int, int] = {}
    for idxs in groups.values():
        for j in range(0, len(idxs) - 1, 2):
            a, b = idxs[j], idxs[j + 1]
            pair_a_of[a] = b
            pair_b_of[b] = a
    return pair_a_of, pair_b_of


def ssa_gen(sol: CombLogic, neg_repo: dict[int, tuple[int, str]], print_latency: bool = False, resource_optimizations: dict[str, str | dict] | None = None,) -> list[str]:
    ops = sol.ops
    kifs = list(map(minimal_kif, (op.qint for op in ops)))
    widths: list[int] = list(map(sum, kifs))
    inp_kifs = [minimal_kif(qint) for qint in sol.inp_qint]
    inp_widths = list(map(sum, inp_kifs))
    _inp_widths = np.cumsum([0] + inp_widths)
    inp_idxs = np.stack([_inp_widths[1:] - 1, _inp_widths[:-1]], axis=1)

    # Clocked stages (BRAM lookup, DSP-mul, clocked DSP-adder) add one
    # cycle of internal delay. Any non-clocked path passing through a
    # clocked stage must be registered once inside the stage so the
    # inter-stage register sees aligned cycle-K data; ``clocked_input_indices``
    # records every passthrough that is consumed by a clocked op and so does
    # not need that extra register.
    has_clocked = _stage_has_clocked(sol)
    clocked_input_indices: set[int] = set()
    output_indices: set[int] = set(sol.out_idxs)
    if has_clocked:
        for op in ops:
            if op.opcode == 8 and (op.data >> 32) & 1:
                clocked_input_indices.add(op.id0)
            elif op.opcode == 7 and (op.data >> 33) & 1:
                clocked_input_indices.add(op.id0)
                clocked_input_indices.add(op.id1)
            elif op.opcode in (0, 1, 4) and (op.impl & 1):
                clocked_input_indices.add(op.id0)
                if op.id1 >= 0:
                    clocked_input_indices.add(op.id1)

    # Same-stage BRAM pairings: indices are local to ``sol``, so this
    # has to be decided once per stage.
    pair_a_of, pair_b_of = _compute_bram_pairings(sol)

    # Dual-use passthroughs feed a clocked op AND reach model_out: emit
    # both ``v{i}`` (combinational, for the clocked op) and ``v{i}_d``
    # (registered, for model_out alignment).
    dual_use_ops: set[int] = set()
    if has_clocked:
        for i, op in enumerate(ops):
            if op.opcode == -1 and i in clocked_input_indices and i in output_indices:
                dual_use_ops.add(i)

    lines: list[str] = []
    ref_count = sol.ref_count

    for i, op in enumerate(ops):
        if ref_count[i] == 0:
            continue

        bw = widths[i]
        v = f'v{i}[{bw - 1}:0]'
        _def = f'wire [{bw - 1}:0] v{i};'
        if bw == 0:
            continue

        match op.opcode:
            case -1:  # Input marker / passthrough copy
                i0, i1 = inp_idxs[op.id0]
                if has_clocked and i in dual_use_ops:
                    # Combinational copy for the clocked op + registered
                    # shadow ``v{i}_d`` for model_out alignment.
                    line = (
                        f'{_def} assign {v} = model_inp[{i0}:{i1}];'
                        f' reg [{bw - 1}:0] v{i}_d;'
                        f' always @(posedge clk) v{i}_d <= v{i};'
                    )
                elif has_clocked and i not in clocked_input_indices:
                    # Pure bypass through a clocked stage; register it once
                    # so it aligns with the clocked op's internal flop.
                    line = f'reg [{bw - 1}:0] v{i}; always @(posedge clk) v{i} <= model_inp[{i0}:{i1}];'
                else:
                    line = f'{_def} assign {v} = model_inp[{i0}:{i1}];'

            case 0 | 1:  # Common a+/-b<<shift oprs
                p0, p1 = kifs[op.id0], kifs[op.id1]  # precision -> keep_neg, integers (no sign), fractional

                bw0, bw1 = widths[op.id0], widths[op.id1]  # width
                s0, f0, s1, f1 = int(p0[0]), p0[2], int(p1[0]), p1[2]
                shift = op.data + f0 - f1
                v0, v1 = f'v{op.id0}[{bw0 - 1}:0]', f'v{op.id1}[{bw1 - 1}:0]'

                if op.impl & 1:
                    line = f'{_def} shift_adder_dsp #({bw0}, {bw1}, {s0}, {s1}, {bw}, {shift}, {op.opcode}) op_{i} (clk, {v0}, {v1}, {v});'
                elif op.impl & 2:
                    line = f'{_def} shift_adder_dsp_comb #({bw0}, {bw1}, {s0}, {s1}, {bw}, {shift}, {op.opcode}) op_{i} ({v0}, {v1}, {v});'
                else:
                    line = f'{_def} shift_adder #({bw0}, {bw1}, {s0}, {s1}, {bw}, {shift}, {op.opcode}) op_{i} ({v0}, {v1}, {v});'

            case 2 | -2:  # ReLU
                lsb_bias = kifs[op.id0][2] - kifs[i][2]
                i0, i1 = bw + lsb_bias - 1, lsb_bias

                v0_name = f'v{op.id0}'
                bw0 = widths[op.id0]

                if op.opcode == -2:
                    bw0, v0_name = make_neg(lines, op.id0, ops[op.id0].qint, v0_name, neg_repo)
                if ops[op.id0].qint.min < 0:
                    line = f'{_def} assign {v} = {v0_name}[{i0}:{i1}] & {{{bw}{{~{v0_name}[{bw0 - 1}]}}}};'
                else:
                    line = f'{_def} assign {v} = {v0_name}[{i0}:{i1}];'

            case 3 | -3:  # Explicit quantization
                lsb_bias = kifs[op.id0][2] - kifs[i][2]
                i0, i1 = bw + lsb_bias - 1, lsb_bias
                v0_name = f'v{op.id0}'
                bw0 = widths[op.id0]

                if op.opcode == -3:
                    bw0, v0_name = make_neg(lines, op.id0, ops[op.id0].qint, v0_name, neg_repo)

                if i0 >= bw0:
                    if op.opcode == 3:
                        assert ops[op.id0].qint.min < 0, f'{i}, {op.id0}'
                    else:
                        assert ops[op.id0].qint.max > 0, f'{i}, {op.id0}'

                    if i1 >= bw0:
                        v0_name = f'{{{i0 - i1 + 1}{{{v0_name}[{bw0 - 1}]}}}}'
                    else:
                        v0_name = f'{{{{{i0 - bw0 + 1}{{{v0_name}[{bw0 - 1}]}}}}, {v0_name}[{bw0 - 1}:{i1}]}}'
                    line = f'{_def} assign {v} = {v0_name};'
                else:
                    line = f'{_def} assign {v} = {v0_name}[{i0}:{i1}];'

            case 4:  # constant addition
                num = op.data
                sign, mag = int(num < 0), abs(num)
                bw1 = ceil(log2(mag + 1))
                bw0 = widths[op.id0]
                s0 = int(kifs[op.id0][0])
                v0 = f'v{op.id0}[{bw0 - 1}:0]'
                v1 = f"{bw1}'{bin(mag)[1:]}"
                shift = kifs[op.id0][2] - kifs[i][2]

                if op.impl & 1:
                    line = f'{_def} shift_adder_dsp #({bw0}, {bw1}, {s0}, 0, {bw}, {shift}, {sign}) op_{i} (clk, {v0}, {v1}, {v});'
                elif op.impl & 2:
                    line = f'{_def} shift_adder_dsp_comb #({bw0}, {bw1}, {s0}, 0, {bw}, {shift}, {sign}) op_{i} ({v0}, {v1}, {v});'
                else:
                    line = f'{_def} shift_adder #({bw0}, {bw1}, {s0}, 0, {bw}, {shift}, {sign}) op_{i} ({v0}, {v1}, {v});'

            case 5:  # constant
                num = op.data
                if num < 0:
                    num = 2**bw + num
                line = f"{_def} assign {v} = '{bin(num)[1:]};"

            case 6 | -6:  # MSB Muxing
                k, a, b = op.data & 0xFFFFFFFF, op.id0, op.id1
                p0, p1 = kifs[a], kifs[b]
                inv = '1' if op.opcode == -6 else '0'
                bwk, bw0, bw1 = widths[k], widths[a], widths[b]
                s0, f0, s1, f1 = int(p0[0]), p0[2], int(p1[0]), p1[2]
                fo = kifs[i][2]
                _shift = (op.data >> 32) & 0xFFFFFFFF
                _shift = _shift if _shift < 0x80000000 else _shift - 0x100000000
                shift1 = fo - f1 + _shift
                shift0 = fo - f0
                assert shift0 == 0 or shift1 == 0, f'{i}, {op}, shift0={shift0}, shift1={shift1}'
                shift = shift1 * (shift1 > 0) - shift0 * (shift0 > 0)
                vk, v0, v1 = f'v{k}[{bwk - 1}]', f'v{a}[{bw0 - 1}:0]', f'v{b}[{bw1 - 1}:0]'
                if bw0 == 0:
                    v0, bw0 = "1'b0", 1
                if bw1 == 0:
                    v1, bw1 = "1'b0", 1

                line = f'{_def} mux #({bw0}, {bw1}, {s0}, {s1}, {bw}, {shift}, {inv}) op_{i} ({vk}, {v0}, {v1}, {v});'

            case 7:  # Multiplication
                bw0, bw1 = widths[op.id0], widths[op.id1]
                s0, s1 = int(kifs[op.id0][0]), int(kifs[op.id1][0])
                v0, v1 = f'v{op.id0}[{bw0 - 1}:0]', f'v{op.id1}[{bw1 - 1}:0]'
                use_dsp = bool((op.data >> 33) & 1)
                if use_dsp:
                    line = f'{_def} multiplier_dsp #({bw0}, {bw1}, {s0}, {s1}, {bw}) op_{i} (clk, {v0}, {v1}, {v});'
                else:
                    line = f'{_def} multiplier #({bw0}, {bw1}, {s0}, {s1}, {bw}) op_{i} ({v0}, {v1}, {v});'

            case 8:  # Lookup Table
                bw0 = widths[op.id0]
                use_bram = bool((op.data >> 32) & 1)

                # B-side of a paired BRAM: its wire was declared by the
                # A-side's emission below, nothing to do here.
                if use_bram and i in pair_b_of:
                    continue

                if use_bram and i in pair_a_of:
                    b = pair_a_of[i]
                    op_b = ops[b]
                    bw_b = widths[b]  # equals bw by construction (same geometry)
                    name_pair = get_paired_table_name_memfile(sol, op, op_b)[0]
                    line = (
                        f'wire [{bw - 1}:0] v{i};'
                        f' wire [{bw_b - 1}:0] v{b};'
                        f' lookup_table_block_paired #({bw0}, {bw}, "{name_pair}")'
                        f' op_pair_{i}_{b}'
                        f' (clk, v{op.id0}, v{op_b.id0}, v{i}, v{b});'
                    )
                elif use_bram:
                    name = get_table_name_memfile(sol, op)[0]
                    line = f'{_def} lookup_table_block #({bw0}, {bw}, "{name}") op_{i} (clk, v{op.id0}, {v});'
                else:
                    name = get_table_name_memfile(sol, op)[0]
                    line = f'{_def} lookup_table #({bw0}, {bw}, "{name}") op_{i} (v{op.id0}, {v});'

            case 9 | -9:  # Bitwise Unary
                if op.opcode == -9 and op.data != 1:
                    _, v0_name = make_neg(lines, op.id0, ops[op.id0].qint, f'v{op.id0}', neg_repo)
                else:
                    v0_name = f'v{op.id0}'
                match op.data:
                    case 0:  # NOT
                        line = f'{_def} assign {v} = ~{v0_name};'
                    case 1:  # OR with self (reduction)
                        line = f'{_def} assign {v} = |{v0_name};'
                    case 2:  # AND with self (reduction)
                        line = f'{_def} assign {v} = &{v0_name};'
                    case _:
                        raise ValueError(f'Unknown bitwise operation {op.data} for operation {i} ({op})')

            case 10:  # Bitwise Binary
                # data: {subopcode[63:56], pad0, v1_neg[33], v0_neg[32], shift[31:0]}
                data = op.data
                subop, _shift = (data >> 56) & 0xFF, data & 0xFFFFFFFF
                shift = (_shift + 0x80000000) % 0x100000000 - 0x80000000 + kifs[op.id0][2] - kifs[op.id1][2]
                v0_neg, v1_neg = (data >> 32) & 1, (data >> 33) & 1
                if v0_neg:
                    bw0, v0_name = make_neg(lines, op.id0, ops[op.id0].qint, f'v{op.id0}', neg_repo)
                    s0 = ops[op.id0].qint.max > 0
                else:
                    bw0, v0_name = widths[op.id0], f'v{op.id0}'
                    s0 = ops[op.id0].qint.min < 0
                if v1_neg:
                    bw1, v1_name = make_neg(lines, op.id1, ops[op.id1].qint, f'v{op.id1}', neg_repo)
                    s1 = ops[op.id1].qint.max > 0
                else:
                    bw1, v1_name = widths[op.id1], f'v{op.id1}'
                    s1 = ops[op.id1].qint.min < 0

                s0, s1 = int(s0), int(s1)

                line = f'{_def} binop #({bw0}, {bw1}, {s0}, {s1}, {bw}, {shift}, {subop}) op_{i} ({v0_name}, {v1_name}, {v});'

            case _:
                raise ValueError(f'Unknown opcode {op.opcode} for operation {i} ({op})')

        if print_latency:
            line += f' // {op.latency}'
        lines.append(line)
    return lines


def output_gen(sol: CombLogic, neg_repo: dict[int, tuple[int, str]]) -> list[str]:
    lines = []
    widths = list(map(sum, map(minimal_kif, sol.out_qint)))
    _widths = np.cumsum([0] + widths)
    out_idxs = np.stack([_widths[1:] - 1, _widths[:-1]], axis=1)

    # Dual-use passthroughs route through ``v{i}_d`` (registered) so model_out
    # stays aligned with the clocked op's internal output flop.
    has_clocked = _stage_has_clocked(sol)
    clocked_input_indices: set[int] = set()
    output_indices: set[int] = set(sol.out_idxs)
    if has_clocked:
        for op in sol.ops:
            if op.opcode == 8 and (op.data >> 32) & 1:
                clocked_input_indices.add(op.id0)
            elif op.opcode == 7 and (op.data >> 33) & 1:
                clocked_input_indices.add(op.id0)
                clocked_input_indices.add(op.id1)
            elif op.opcode in (0, 1, 4) and (op.impl & 1):
                clocked_input_indices.add(op.id0)
                if op.id1 >= 0:
                    clocked_input_indices.add(op.id1)
    dual_use_ops: set[int] = set()
    if has_clocked:
        for i, op in enumerate(sol.ops):
            if op.opcode == -1 and i in clocked_input_indices and i in output_indices:
                dual_use_ops.add(i)

    def _v_for_output(idx: int) -> str:
        return f'v{idx}_d' if idx in dual_use_ops else f'v{idx}'

    for i, idx in enumerate(sol.out_idxs):
        if idx < 0:
            continue
        i0, i1 = out_idxs[i]
        if i0 == i1 - 1:
            continue
        bw = widths[i]
        if sol.out_negs[i]:
            _, name = make_neg(lines, idx, sol.ops[idx].qint, _v_for_output(idx), neg_repo)
            lines.append(f'assign model_out[{i0}:{i1}] = {name}[{bw - 1}:0];')

        else:
            lines.append(f'assign model_out[{i0}:{i1}] = {_v_for_output(idx)}[{bw - 1}:0];')
    return lines


def _stage_has_bram(sol: CombLogic) -> bool:
    return any(op.opcode == 8 and (op.data >> 32) & 1 for op in sol.ops)


def _stage_has_dsp(sol: CombLogic) -> bool:
    return any(op.opcode == 7 and (op.data >> 33) & 1 for op in sol.ops)


def _stage_has_dsp_adder(sol: CombLogic) -> bool:
    return any(op.opcode in (0, 1, 4) and (op.impl & 1) for op in sol.ops)


def _stage_has_clocked(sol: CombLogic) -> bool:
    """True if the stage contains any op with a 1-cycle internal output
    flop (BRAM readout, DSP P-register for mul or for clocked adder).
    The combinational DSP-adder hint does not count."""
    return _stage_has_bram(sol) or _stage_has_dsp(sol) or _stage_has_dsp_adder(sol)


def comb_logic_gen(
    sol: CombLogic,
    fn_name: str,
    print_latency: bool = False,
    timescale: str | None = None,
    resource_optimizations: dict[str, str | dict] | None = None,
) -> str:
    inp_bits = sum(map(sum, map(minimal_kif, sol.inp_qint)))
    out_bits = sum(map(sum, map(minimal_kif, sol.out_qint)))

    # Only stages with a clocked op need the clk port; pure combinational
    # stages stay byte-identical to the pre-BRAM codegen.
    has_clocked = _stage_has_clocked(sol)
    clk_port_line = '    input clk,\n' if has_clocked else ''

    fn_signature = [
        f'module {fn_name} (',
        f'    input [{inp_bits - 1}:0] model_inp,',
        f'    output [{out_bits - 1}:0] model_out',
        ');',
    ]

    neg_repo: dict[int, tuple[int, str]] = {}
    ssa_lines = ssa_gen(sol, neg_repo=neg_repo, print_latency=print_latency, resource_optimizations=resource_optimizations)
    output_lines = output_gen(sol, neg_repo)

    indent = '    '
    base_indent = '\n'
    body_indent = base_indent + indent
    sig_str = base_indent.join(fn_signature)
    if has_clocked:
        sig_str = sig_str.replace('(\n', '(\n' + clk_port_line, 1)

    code = f"""{base_indent[1:]}{sig_str}

    // verilator lint_off UNUSEDSIGNAL
    // Explicit quantization operation will drop bits if exists

    {body_indent.join(ssa_lines)}

    // verilator lint_on UNUSEDSIGNAL

    {body_indent.join(output_lines)}

endmodule
"""
    if timescale is not None:
        code = f'{timescale}\n\n{code}'
    return code


def table_mem_gen(sol: CombLogic) -> dict[str, str]:
    if not sol.lookup_tables:
        return {}
    # Mirror ssa_gen's pairing decisions so paired modules read their
    # combined memfile and unpaired BRAM / LUT ops keep their per-op file.
    pair_a_of, pair_b_of = _compute_bram_pairings(sol)
    mem_files: dict[str, str] = {}
    for i, op in enumerate(sol.ops):
        if op.opcode != 8:
            continue
        if i in pair_b_of:
            continue
        if i in pair_a_of:
            op_b = sol.ops[pair_a_of[i]]
            name, memfile = get_paired_table_name_memfile(sol, op, op_b)
        else:
            name, memfile = get_table_name_memfile(sol, op)
        mem_files[name] = memfile
    return mem_files
