"""End-to-end test for mark_dsp_adder: DSP-backed wide adders for
vadd/vsub/cadd ops via the shift_adder_dsp module.

Validates: codegen emits shift_adder_dsp, clocked stages place correctly,
RTL simulation matches comb.predict bit-exact, mark_dsp_adder coexists
with mark_bram and mark_dsp.
"""
import os
import shutil
import sys
import tempfile
from collections import Counter

import numpy as np

from da4ml.codegen import RTLModel
from da4ml.cmvm import dsp_offload
from da4ml.trace import (
    FixedVariableArray,
    HWConfig,
    comb_trace,
    mark_bram,
    mark_dsp,
    mark_dsp_adder,
)


# Skip under pytest when verilator is unavailable (e.g. CI runners).
if shutil.which('verilator') is None:
    import pytest

    pytest.skip('verilator not found', allow_module_level=True)

CUTOFF = 5.0
TRACE_HWCONF = HWConfig(1, -1, -1)


def _inp(rng, n, b_low=4, b_high=10):
    b = rng.integers(b_low, b_high, size=n)
    i = rng.integers(0, 4, size=n)
    k = rng.integers(0, 2, size=n)
    return FixedVariableArray.from_kif(k, i, b - i, hwconf=TRACE_HWCONF).reshape((n,))


def _weights(rng, n_in, n_out, scale=0.3, frac=6):
    w = rng.standard_normal((n_in, n_out)) * scale
    return (w * (1 << frac)).astype(np.int32).astype(np.float32) / (1 << frac)


def _check(name, comb, cutoff=CUTOFF, n_samples=256, seed=42):
    tmp = tempfile.mkdtemp(prefix=f'da4ml_dspadd_{name}_')
    rng = np.random.default_rng(seed)
    inp_size, _ = comb.shape
    data = (rng.standard_normal((n_samples, inp_size)) * 1.5).astype(np.float32)
    try:
        rtl = RTLModel(comb, prj_name=name, path=tmp, flavor='verilog', latency_cutoff=cutoff)
        rtl.compile(nproc=1)
        print(f'\n=== {name} ===')
        print(rtl)
        comb_pred = comb.predict(data, n_threads=1)
        rtl_pred = rtl.predict(data, n_threads=1)
        np.testing.assert_equal(rtl_pred, comb_pred)
        print(f'  [OK] {name}: {n_samples} samples bit-exact')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


_DSP_ADD_ANY = 3  # bit 0 (clocked) | bit 1 (combinational)


def test_dsp_adder_wide_clocked():
    """Wide vadd ops get promoted to clocked DSP-adder (registered output)."""
    rng = np.random.default_rng(0)
    inp = _inp(rng, 8, b_low=8, b_high=12)
    out = (inp[:4] + inp[4:]).reshape((4,))  # 4 wide vadds
    comb = comb_trace(inp._vars.tolist(), out._vars.tolist())
    n_vadd_pre = sum(1 for op in comb.ops if op.opcode in (0, 1))
    comb = mark_dsp_adder(comb, predicate=lambda b0, b1, bo: bo >= 10,
                          latency_cutoff=CUTOFF, clocked=True)
    n_promoted = sum(1 for op in comb.ops if op.opcode in (0, 1) and (op.impl & 1))
    print(f'dsp_adder_wide_clocked: {n_vadd_pre} vadds; {n_promoted} promoted')
    assert n_promoted > 0
    _check('dsp_adder_wide_clocked', comb)


def test_dsp_adder_wide_comb():
    """Default (combinational) mode: same predicate, NO extra latency."""
    rng = np.random.default_rng(0)
    inp = _inp(rng, 8, b_low=8, b_high=12)
    out = (inp[:4] + inp[4:]).reshape((4,))
    comb = comb_trace(inp._vars.tolist(), out._vars.tolist())
    lat_before = max(op.latency for op in comb.ops)
    comb = mark_dsp_adder(comb, predicate=lambda b0, b1, bo: bo >= 10,
                          latency_cutoff=CUTOFF)  # clocked=False default
    lat_after = max(op.latency for op in comb.ops)
    n_clocked = sum(1 for op in comb.ops if op.opcode in (0, 1, 4) and (op.impl & 1))
    n_comb = sum(1 for op in comb.ops if op.opcode in (0, 1, 4) and (op.impl & 2))
    print(f'dsp_adder_wide_comb: {n_clocked} clocked, {n_comb} comb; lat {lat_before} -> {lat_after}')
    assert n_clocked == 0 and n_comb > 0
    assert lat_after == lat_before, 'combinational mark_dsp_adder must not change latency'
    _check('dsp_adder_wide_comb', comb)


def test_dsp_adder_threshold():
    """Output-width threshold gates promotion (combinational)."""
    rng = np.random.default_rng(1)
    inp = _inp(rng, 8, b_low=4, b_high=12)
    out = (inp[:4] + inp[4:]).reshape((4,))
    comb = comb_trace(inp._vars.tolist(), out._vars.tolist())
    n_total = sum(1 for op in comb.ops if op.opcode in (0, 1))
    comb = mark_dsp_adder(comb, predicate=lambda b0, b1, bo: bo >= 12, latency_cutoff=CUTOFF)
    n_promoted = sum(1 for op in comb.ops if op.opcode in (0, 1) and (op.impl & _DSP_ADD_ANY))
    print(f'dsp_adder_threshold: {n_total} vadds; {n_promoted} >= 12 bits promoted')
    _check('dsp_adder_threshold', comb)


def test_dsp_adder_budget():
    """max_ops cap selects highest-bw_out candidates first."""
    rng = np.random.default_rng(2)
    inp = _inp(rng, 8, b_low=6, b_high=12)
    out = (inp[:4] + inp[4:]).reshape((4,))
    comb = comb_trace(inp._vars.tolist(), out._vars.tolist())
    comb = mark_dsp_adder(comb, predicate=lambda *_: True, latency_cutoff=CUTOFF,
                          max_ops=2, clocked=True)
    n_promoted = sum(1 for op in comb.ops if op.opcode in (0, 1) and (op.impl & 1))
    print(f'dsp_adder_budget(max=2): {n_promoted} promoted (<= 2)')
    assert n_promoted <= 2
    _check('dsp_adder_budget', comb)


def test_dsp_adder_cadd_signed():
    """cadd ops with negative constants: the impl flag must not collide
    with sign bits. Tested in both clocked and combinational modes."""
    rng = np.random.default_rng(3)
    for mode in ('clocked', 'comb'):
        clocked = (mode == 'clocked')
        inp = _inp(rng, 4, b_low=8, b_high=10)
        out = [v + c for v, c in zip(inp._vars.tolist(), (-100.5, 0.375, -7.0, 12.25))]
        comb = comb_trace(inp._vars.tolist(), out)
        n_cadd_pre = sum(1 for op in comb.ops if op.opcode == 4)
        assert n_cadd_pre > 0
        comb = mark_dsp_adder(comb, predicate=lambda *_: True, latency_cutoff=CUTOFF,
                              clocked=clocked)
        n_cadd_promoted = sum(1 for op in comb.ops if op.opcode == 4 and (op.impl & _DSP_ADD_ANY))
        print(f'dsp_adder_cadd_{mode}: {n_cadd_pre} cadds; {n_cadd_promoted} promoted')
        assert n_cadd_promoted > 0
        _check(f'dsp_adder_cadd_{mode}', comb)


def test_dsp_adder_plus_bram():
    """Mixed: BRAM lookups + (combinational) DSP-mapped adders."""
    rng = np.random.default_rng(4)
    inp = _inp(rng, 4, b_low=8, b_high=10)
    iv = inp._vars
    v0 = iv.flat[0]
    n_entries = round(float(v0.high - v0.low) / float(v0.step)) + 1
    table = (np.tanh(np.linspace(-2, 2, n_entries)) * 32).astype(np.int32).astype(np.float64) / 32
    looked_up = v0.lookup(table)
    out = [looked_up + iv.flat[1], iv.flat[2] + iv.flat[3]]
    comb = comb_trace([v for v in iv.flat], out)
    comb = mark_bram(comb, predicate=lambda *_: True, latency_cutoff=CUTOFF)
    comb = mark_dsp_adder(comb, predicate=lambda b0, b1, bo: bo >= 8, latency_cutoff=CUTOFF)
    n_bram = sum(1 for op in comb.ops if op.opcode == 8 and (op.data >> 32) & 1)
    n_dsp_add = sum(1 for op in comb.ops if op.opcode in (0, 1, 4) and (op.impl & _DSP_ADD_ANY))
    print(f'dsp_adder_plus_bram: {n_bram} BRAM lookups, {n_dsp_add} DSP-adders (combinational)')
    assert n_bram >= 1 and n_dsp_add >= 1
    _check('dsp_adder_plus_bram', comb)


def test_dsp_adder_plus_dsp_offload():
    """Stack with dsp_offload (var x const vmul → DSP-mul) + DSP-mapped sums."""
    rng = np.random.default_rng(5)
    offload = dsp_offload(min_csd_terms=2, min_var_bits=4)
    inp_arr = FixedVariableArray.from_kif(
        np.ones(8, dtype=np.int8), np.ones(8, dtype=np.int8),
        np.ones(8, dtype=np.int8) * 8,
        hwconf=TRACE_HWCONF,
        solver_options={'dsp_offload_fn': offload},
    )
    w = _weights(rng, 8, 4, scale=0.4)
    comb = comb_trace(inp_arr._vars.tolist(), (inp_arr @ w)._vars.tolist())
    comb = mark_dsp(comb, predicate=lambda *_: True, latency_cutoff=CUTOFF)
    comb = mark_dsp_adder(comb, predicate=lambda b0, b1, bo: bo >= 12, latency_cutoff=CUTOFF)
    n_mul = sum(1 for op in comb.ops if op.opcode == 7 and (op.data >> 33) & 1)
    n_add = sum(1 for op in comb.ops if op.opcode in (0, 1, 4) and (op.impl & _DSP_ADD_ANY))
    print(f'dsp_adder_plus_dsp_offload: {n_mul} DSP-mul, {n_add} DSP-adder')
    _check('dsp_adder_plus_offload', comb)


if __name__ == '__main__':
    if os.system('verilator --version > /dev/null 2>&1') != 0:
        print('verilator not found; skipping')
        sys.exit(0)

    test_dsp_adder_wide_clocked()
    test_dsp_adder_wide_comb()
    test_dsp_adder_threshold()
    test_dsp_adder_budget()
    test_dsp_adder_cadd_signed()
    test_dsp_adder_plus_bram()
    test_dsp_adder_plus_dsp_offload()
    print('\nAll mark_dsp_adder e2e tests passed.')
