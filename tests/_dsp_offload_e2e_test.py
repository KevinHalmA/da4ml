"""End-to-end test for cmvm.dsp_offload: emits var x const vmuls bypassing
the CSD decomposition. Default: combinational multiplier.v (Vivado decides
DSP inference). With mark_dsp(): forced multiplier_dsp.v (clocked, use_dsp).
"""
import os
import shutil
import sys
import tempfile
from collections import Counter

import numpy as np

from da4ml.codegen import RTLModel
from da4ml.cmvm import dsp_offload
from da4ml.trace import FixedVariableArray, HWConfig, comb_trace, mark_dsp


# Skip under pytest when verilator is unavailable (e.g. CI runners).
if shutil.which('verilator') is None:
    import pytest

    pytest.skip('verilator not found', allow_module_level=True)

CUTOFF = 5.0


def _build_inp(n_in, *, b=6, hwconf=HWConfig(1, -1, -1), solver_options=None):
    return FixedVariableArray.from_kif(
        np.ones(n_in, dtype=np.int8),
        np.ones(n_in, dtype=np.int8),
        np.ones(n_in, dtype=np.int8) * b,
        hwconf=hwconf,
        solver_options=solver_options,
    )


def _build_weights(rng, n_in, n_out, scale=0.3, frac=6):
    w = rng.standard_normal((n_in, n_out)) * scale
    return (w * (1 << frac)).astype(np.int32).astype(np.float32) / (1 << frac)


def _check(name, comb, cutoff=CUTOFF, n_samples=256, seed=42):
    tmp = tempfile.mkdtemp(prefix=f'da4ml_dspoff_{name}_')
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


def test_offload_combinational():
    """Default path: bypass produces vmuls; no mark_dsp; the existing
    combinational multiplier.v module handles them. Vivado would decide
    whether to map to DSP."""
    rng = np.random.default_rng(0)
    fn = dsp_offload(min_csd_terms=2, min_var_bits=4)
    inp = _build_inp(8, solver_options={'dsp_offload_fn': fn})
    w = _build_weights(rng, 8, 6)
    comb = comb_trace(inp._vars.tolist(), (inp @ w)._vars.tolist())
    hist = Counter(op.opcode for op in comb.ops)
    print(f'offload_combinational: vmul={hist.get(7, 0)}, opcodes={dict(sorted(hist.items()))}')
    assert hist.get(7, 0) > 0
    _check('offload_combinational', comb)


def test_offload_threshold():
    """Threshold mode: only weights with >= 3 CSD terms get offloaded."""
    rng = np.random.default_rng(1)
    fn = dsp_offload(min_csd_terms=3, min_var_bits=4)
    inp = _build_inp(8, solver_options={'dsp_offload_fn': fn})
    w = _build_weights(rng, 8, 6, scale=0.4)
    comb = comb_trace(inp._vars.tolist(), (inp @ w)._vars.tolist())
    hist = Counter(op.opcode for op in comb.ops)
    n_vmul = hist.get(7, 0)
    print(f'offload_threshold: vmul={n_vmul}')
    _check('offload_threshold', comb)


def test_offload_budget():
    """Budget mode: cap to N total offloads across all CMVM calls."""
    rng = np.random.default_rng(2)
    fn = dsp_offload(min_csd_terms=2, min_var_bits=4, max_ops=5)
    inp = _build_inp(8, solver_options={'dsp_offload_fn': fn})
    w = _build_weights(rng, 8, 6, scale=0.4)
    comb = comb_trace(inp._vars.tolist(), (inp @ w)._vars.tolist())
    hist = Counter(op.opcode for op in comb.ops)
    n_vmul = hist.get(7, 0)
    print(f'offload_budget(max=5): vmul={n_vmul}')
    assert n_vmul <= 5
    _check('offload_budget', comb)


def test_offload_plus_mark_dsp():
    """Offload → mark_dsp: forces clocked DSP placement on the bypassed
    weights. multiplier_dsp.v instances appear in the generated RTL."""
    rng = np.random.default_rng(3)
    fn = dsp_offload(min_csd_terms=2, min_var_bits=4)
    inp = _build_inp(8, b=8, solver_options={'dsp_offload_fn': fn})
    w = _build_weights(rng, 8, 4, scale=0.4)
    comb = comb_trace(inp._vars.tolist(), (inp @ w)._vars.tolist())
    n_vmul_pre = sum(1 for op in comb.ops if op.opcode == 7)
    comb = mark_dsp(comb, predicate=lambda *_: True, latency_cutoff=CUTOFF)
    n_dsp = sum(1 for op in comb.ops if op.opcode == 7 and (op.data >> 33) & 1)
    print(f'offload + mark_dsp: vmul={n_vmul_pre} -> {n_dsp} clocked DSP')
    assert n_dsp == n_vmul_pre
    _check('offload_plus_mark_dsp', comb)


def test_global_budget_across_layers():
    """Two-layer model with a shared dsp_offload callable: total vmul count
    must not exceed the global budget."""
    rng = np.random.default_rng(4)
    fn = dsp_offload(min_csd_terms=2, min_var_bits=4, max_ops=8)
    inp = _build_inp(8, solver_options={'dsp_offload_fn': fn})
    w1 = _build_weights(rng, 8, 6, scale=0.4)
    w2 = _build_weights(rng, 6, 4, scale=0.4)
    h = inp @ w1
    out = h @ w2
    comb = comb_trace(inp._vars.tolist(), out._vars.tolist())
    n_vmul = sum(1 for op in comb.ops if op.opcode == 7)
    print(f'global_budget(max=8 across 2 layers): vmul={n_vmul}')
    assert n_vmul <= 8


if __name__ == '__main__':
    if os.system('verilator --version > /dev/null 2>&1') != 0:
        print('verilator not found; skipping')
        sys.exit(0)

    test_offload_combinational()
    test_offload_threshold()
    test_offload_budget()
    test_offload_plus_mark_dsp()
    test_global_budget_across_layers()
    print('\nAll dsp_offload e2e tests passed.')
