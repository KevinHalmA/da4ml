"""Standalone end-to-end check for mark_dsp.

Builds a vmul-heavy model, promotes all vmuls to DSP via mark_dsp,
generates Verilog, compiles via Verilator, and compares predict()
against comb.predict() for bit-exact equality.

Trace with hwconf cutoff=-1 so the LUT-mult bit-serial dlat estimate
(which can exceed any reasonable latency cutoff for non-trivial widths)
doesn't trip the trace-time assertion. mark_dsp then takes the cutoff
explicitly when promoting and recomputes latencies.

Run directly: python tests/_dsp_e2e_test.py
"""
import os
import shutil
import sys
import tempfile

import numpy as np

from da4ml.codegen import RTLModel
from da4ml.trace import (
    FixedVariableArray,
    HWConfig,
    comb_trace,
    mark_bram,
    mark_dsp,
)


# Skip under pytest when verilator is unavailable (e.g. CI runners).
if shutil.which('verilator') is None:
    import pytest

    pytest.skip('verilator not found', allow_module_level=True)

CUTOFF = 5.0
TRACE_HWCONF = HWConfig(1, -1, -1)  # no cutoff at trace time


def _kif_inputs(rng, shape, b_low=4, b_high=10, hwconf=TRACE_HWCONF):
    n = int(np.prod(shape))
    b = rng.integers(b_low, b_high, size=n)
    i = rng.integers(0, 4, size=n)
    k = rng.integers(0, 2, size=n)
    return FixedVariableArray.from_kif(k, i, b - i, hwconf=hwconf).reshape(shape)


def _build_rtl(comb, name, cutoff=CUTOFF):
    tmp = tempfile.mkdtemp(prefix=f'da4ml_dsp_e2e_{name}_')
    rtl = RTLModel(comb, prj_name=name, path=tmp, flavor='verilog', latency_cutoff=cutoff)
    rtl.compile(nproc=1)
    return rtl, tmp


def _check(name, comb, n_samples=256, seed=42, cutoff=CUTOFF):
    rng = np.random.default_rng(seed)
    inp_size, _ = comb.shape
    data = (rng.standard_normal((n_samples, inp_size)) * 8).astype(np.float32)

    rtl, tmp = _build_rtl(comb, name, cutoff=cutoff)
    try:
        print(f'\n=== {name} ===')
        print(rtl)
        comb_pred = comb.predict(data, n_threads=1)
        rtl_pred = rtl.predict(data, n_threads=1)
        np.testing.assert_equal(rtl_pred, comb_pred)
        print(f'  [OK] {name}: {n_samples} samples bit-exact')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_pure_dsp():
    """Pairwise multiply, all promoted to DSP."""
    rng = np.random.default_rng(0)
    inp = _kif_inputs(rng, (8,), b_low=6, b_high=12)
    out = inp[0:4] * inp[4:8]
    comb = comb_trace(inp, out)
    n_vmul_pre = sum(1 for op in comb.ops if op.opcode == 7)
    comb = mark_dsp(comb, predicate=lambda *_: True, latency_cutoff=CUTOFF)
    n_dsp = sum(1 for op in comb.ops if op.opcode == 7 and (op.data >> 33) & 1)
    print(f'pure_dsp: {n_vmul_pre} vmuls, {n_dsp} promoted to DSP')
    assert n_dsp == n_vmul_pre
    _check('pure_dsp', comb)


def test_dsp_threshold():
    """Mixed: wide products go to DSP; narrow ones stay LUT-mult.

    Narrow*narrow products must fit the LUT-mult atomic latency budget;
    wide*wide products exceed the predicate threshold and get promoted.
    """
    n = 8
    b = np.array([2, 2, 2, 2, 8, 8, 8, 8])
    i = np.array([1, 1, 1, 1, 3, 3, 3, 3])
    k = np.array([1, 1, 1, 1, 1, 1, 1, 1])
    inp = FixedVariableArray.from_kif(k, i, b - i, hwconf=TRACE_HWCONF).reshape((n,))
    # Pair narrow*narrow and wide*wide so non-promoted vmul fits cutoff
    out = [
        inp[0] * inp[1],  # narrow*narrow → LUT-mult
        inp[2] * inp[3],  # narrow*narrow → LUT-mult
        inp[4] * inp[5],  # wide*wide → DSP
        inp[6] * inp[7],  # wide*wide → DSP
    ]
    comb = comb_trace(inp, out)
    comb = mark_dsp(comb, predicate=lambda b0, b1, bo: b0 + b1 >= 12, latency_cutoff=CUTOFF)
    n_total_vmul = sum(1 for op in comb.ops if op.opcode == 7)
    n_dsp = sum(1 for op in comb.ops if op.opcode == 7 and (op.data >> 33) & 1)
    n_lut_mul = n_total_vmul - n_dsp
    print(f'dsp_threshold: {n_total_vmul} vmuls, {n_dsp} DSP, {n_lut_mul} LUT-mult')
    assert n_dsp > 0 and n_lut_mul > 0, 'Need both promoted and non-promoted vmuls to test mixing'
    _check('dsp_threshold', comb)


def test_mixed_bram_dsp():
    """Both BRAM lookups and DSP vmuls in the same pipeline.

    Order: mark_dsp BEFORE mark_bram. If wide vmuls exist with bit-serial
    dlat > cutoff, mark_bram (or any sweep without dsp_predicate firing)
    would trip on the unpromoted vmul atomic-latency assertion. Promoting
    DSP first short-circuits that path; subsequent mark_bram preserves the
    DSP flag via its already_dsp check.
    """
    n = 4
    b = np.array([8, 8, 8, 8])
    i = np.array([2, 2, 2, 2])
    k = np.array([1, 1, 1, 1])
    inp = FixedVariableArray.from_kif(k, i, b - i, hwconf=TRACE_HWCONF).reshape((n,))
    inp_vars = inp._vars  # underlying FixedVariable array

    # Build a tanh-shaped lookup table over inp[0]'s range.
    v0 = inp_vars.flat[0]
    n_entries = round(float(v0.high - v0.low) / float(v0.step)) + 1
    raw = np.tanh(np.linspace(-2, 2, n_entries)).astype(np.float64)
    table = (raw * 64).astype(np.int32).astype(np.float64) / 64  # quantize values
    looked_up = v0.lookup(table)  # FixedVariable from lookup
    # Multiply lookup output by another input: gives DSP candidate vmul.
    p = looked_up * inp_vars.flat[1]
    out = [p]

    comb = comb_trace([v for v in inp_vars.flat], out)
    comb = mark_dsp(comb, predicate=lambda *_: True, latency_cutoff=CUTOFF)
    comb = mark_bram(comb, predicate=lambda *_: True, latency_cutoff=CUTOFF)
    n_dsp = sum(1 for op in comb.ops if op.opcode == 7 and (op.data >> 33) & 1)
    n_bram = sum(1 for op in comb.ops if op.opcode == 8 and (op.data >> 32) & 1)
    print(f'mixed_bram_dsp: {n_dsp} DSP vmuls, {n_bram} BRAM lookups')
    assert n_dsp >= 1 and n_bram >= 1, 'Need both BRAM and DSP ops in this test'
    _check('mixed_bram_dsp', comb)


def test_no_promotion():
    """Regression: vmul with no DSP promotion still works."""
    n = 4
    b = np.array([3, 3, 3, 3])
    i = np.array([1, 1, 1, 1])
    k = np.array([0, 0, 0, 0])
    inp = FixedVariableArray.from_kif(k, i, b - i, hwconf=TRACE_HWCONF).reshape((n,))
    out = inp[0:2] * inp[2:4]
    comb = comb_trace(inp, out)
    _check('no_promotion', comb)


def test_bram_dsp_same_stage():
    """BRAM and DSP whose parents land in the same source stage -
    both promoted ops should co-occupy the next stage. Their internal
    flops align (both read at posedge), so this is the case the user
    explicitly wanted supported.
    """
    n = 4
    b = np.array([8, 8, 8, 8])
    i = np.array([2, 2, 2, 2])
    k = np.array([1, 1, 1, 1])
    inp = FixedVariableArray.from_kif(k, i, b - i, hwconf=TRACE_HWCONF).reshape((n,))
    iv = inp._vars

    # Both lookup(inp[0]) and inp[1]*inp[2] have parents in stage 0,
    # so both clocked ops should land in stage 1.
    v0 = iv.flat[0]
    n_entries = round(float(v0.high - v0.low) / float(v0.step)) + 1
    table = (np.tanh(np.linspace(-2, 2, n_entries)) * 32).astype(np.int32).astype(np.float64) / 32
    looked_up = v0.lookup(table)
    product = iv.flat[1] * iv.flat[2]
    # Independent outputs from each clocked op.
    out = [looked_up, product, iv.flat[3]]

    comb = comb_trace([v for v in iv.flat], out)
    comb = mark_dsp(comb, predicate=lambda *_: True, latency_cutoff=CUTOFF)
    comb = mark_bram(comb, predicate=lambda *_: True, latency_cutoff=CUTOFF)

    # Verify same-stage coexistence: bin clocked ops by stage.
    from math import floor
    stage_of = lambda lat: floor(lat / (CUTOFF + 1e-9))
    bram_stages = {stage_of(op.latency) for op in comb.ops if op.opcode == 8 and (op.data >> 32) & 1}
    dsp_stages = {stage_of(op.latency) for op in comb.ops if op.opcode == 7 and (op.data >> 33) & 1}
    print(f'same_stage: bram_stages={bram_stages} dsp_stages={dsp_stages}')
    assert bram_stages & dsp_stages, (
        f'Expected BRAM and DSP to share at least one stage; got bram={bram_stages} dsp={dsp_stages}'
    )
    _check('same_stage', comb)


if __name__ == '__main__':
    if os.system('verilator --version > /dev/null 2>&1') != 0:
        print('verilator not found; skipping')
        sys.exit(0)

    test_no_promotion()
    test_pure_dsp()
    test_dsp_threshold()
    test_mixed_bram_dsp()
    test_bram_dsp_same_stage()
    print('\nAll e2e tests passed.')
