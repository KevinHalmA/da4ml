"""End-to-end test for mark_bram(relaxed=True) stage sharing.

Validates:
  1. Relaxed staging produces a shallower pipeline than default staging
     on a model where combinational work naturally lands in the clocked
     band.
  2. The clocked stage actually contains combinational ops (sharing
     happened, not just a different slicing).
  3. Bit-exact equivalence of the relaxed RTL against comb.predict via
     Verilator, including the address-sharing case where a combinational
     op reads the same input as a promoted lookup (which must be evicted
     from the clocked stage, never read un-registered).

Default-path behaviour is covered by _bram_pair_e2e_test.py and the
pytest suite; this file only exercises the relaxed mode.
"""

import shutil
import sys
import tempfile

import numpy as np

from da4ml.codegen import RTLModel
from da4ml.trace import FixedVariableArray, HWConfig, comb_trace, mark_bram
from da4ml.trace.pipeline import to_pipeline

# Skip under pytest when verilator is unavailable (e.g. CI runners).
if shutil.which('verilator') is None:
    import pytest

    pytest.skip('verilator not found', allow_module_level=True)

CUTOFF = 5.0
TRACE_HWCONF = HWConfig(1, -1, -1)


def _build_mixed_model(rng, n_lookups=4, b_in=8, n_adds=10, share_address=False):
    """Lookups (promotable to BRAM) in parallel with an adder chain deep
    enough that its tail lands in the clocked band. With
    ``share_address=True`` the chain also consumes the first lookup's
    input, exercising the eviction guard for un-registered address
    wires."""
    n_in = n_lookups + n_adds
    inp = FixedVariableArray.from_kif(
        np.ones(n_in, dtype=np.int8),
        np.zeros(n_in, dtype=np.int8),
        np.full(n_in, b_in, dtype=np.int8),
        hwconf=TRACE_HWCONF,
    )
    F_OUT = 6
    SCALE = 1 << F_OUT
    LO, HI = -2.0, 2.0 - 1.0 / SCALE

    outs = []
    for k in range(n_lookups):
        v = inp._vars.flat[k]
        n = round(float(v.high - v.low) / float(v.step)) + 1
        seed = rng.integers(0, 2**24, dtype=np.int64)
        rng_local = np.random.default_rng(int(seed))
        raw = np.clip(rng_local.standard_normal(n) * 0.6, LO, HI)
        raw[0] = LO
        raw[-1] = HI
        table = (raw * SCALE).astype(np.int32).astype(np.float64) / SCALE
        outs.append(v.lookup(table))

    acc = inp._vars.flat[n_lookups]
    for j in range(n_lookups + 1, n_in):
        acc = acc + inp._vars.flat[j]
    if share_address:
        acc = acc + inp._vars.flat[0]
    outs.append(acc)

    return [v for v in inp._vars.flat], outs


def _stage_stats(pipe):
    """Per-stage (n_bram, n_comb) where n_comb counts real combinational
    ops (not passthroughs, not clocked)."""
    stats = []
    for sol in pipe.solutions:
        n_bram = sum(1 for op in sol.ops if op.opcode == 8 and ((op.data >> 32) & 1))
        n_comb = sum(1 for op in sol.ops if op.opcode != -1 and not (op.opcode == 8 and ((op.data >> 32) & 1)))
        stats.append((n_bram, n_comb))
    return stats


def _no_unregistered_address_readers(pipe):
    """In every clocked stage, no combinational op may share a parent with
    a BRAM op (that parent is emitted as an un-registered wire)."""
    for sol in pipe.solutions:
        addr_idxs = {op.id0 for op in sol.ops if op.opcode == 8 and ((op.data >> 32) & 1)}
        if not addr_idxs:
            continue
        for op in sol.ops:
            if op.opcode == -1 or (op.opcode == 8 and ((op.data >> 32) & 1)):
                continue
            if op.id0 in addr_idxs or op.id1 in addr_idxs:
                return False
    return True


def _check_bit_exact_relaxed(name, comb, pipe, n_samples=256, seed=42):
    tmp = tempfile.mkdtemp(prefix=f'da4ml_relaxed_{name}_')
    rng = np.random.default_rng(seed)
    inp_size, _ = comb.shape
    data = (rng.standard_normal((n_samples, inp_size)) * 1.5).astype(np.float32)
    try:
        rtl = RTLModel(pipe, prj_name=name, path=tmp, flavor='verilog')
        rtl.compile(nproc=1)
        print(f'\n=== {name} ===')
        print(rtl)
        comb_pred = comb.predict(data, n_threads=1)
        rtl_pred = rtl.predict(data, n_threads=1)
        np.testing.assert_equal(rtl_pred, comb_pred)
        print(f'  [OK] {name}: {n_samples} samples bit-exact')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_relaxed_shares_and_shrinks():
    """Relaxed staging must (a) be no deeper than default staging, (b) put
    combinational ops in the BRAM stage, and (c) stay bit-exact in RTL."""
    rng = np.random.default_rng(0)
    inp, out = _build_mixed_model(rng)
    comb = comb_trace(inp, out)

    marked_def = mark_bram(comb, predicate=lambda *_: True, latency_cutoff=CUTOFF)
    pipe_def = to_pipeline(marked_def, CUTOFF, verbose=False)
    marked_rlx = mark_bram(comb, predicate=lambda *_: True, latency_cutoff=CUTOFF, relaxed=True)
    pipe_rlx = to_pipeline(marked_rlx, CUTOFF, verbose=False, relaxed=True)

    d_def, d_rlx = len(pipe_def.solutions), len(pipe_rlx.solutions)
    print(f'depth: default={d_def} relaxed={d_rlx}')
    print(f'stage stats default: {_stage_stats(pipe_def)}')
    print(f'stage stats relaxed: {_stage_stats(pipe_rlx)}')
    assert d_rlx <= d_def, f'relaxed ({d_rlx}) deeper than default ({d_def})'
    shared = any(nb > 0 and nc > 0 for nb, nc in _stage_stats(pipe_rlx))
    assert shared, 'no stage shares BRAM and combinational ops under relaxed staging'
    assert _no_unregistered_address_readers(pipe_rlx), 'comb op reads un-registered BRAM address'

    _check_bit_exact_relaxed('relaxed_share', comb, pipe_rlx)


def test_relaxed_address_share_guard():
    """An adder consuming a promoted lookup's input must be evicted from
    the clocked stage and the RTL must stay bit-exact."""
    rng = np.random.default_rng(1)
    inp, out = _build_mixed_model(rng, share_address=True)
    comb = comb_trace(inp, out)

    marked_rlx = mark_bram(comb, predicate=lambda *_: True, latency_cutoff=CUTOFF, relaxed=True)
    pipe_rlx = to_pipeline(marked_rlx, CUTOFF, verbose=False, relaxed=True)

    print(f'stage stats relaxed (address-share): {_stage_stats(pipe_rlx)}')
    assert _no_unregistered_address_readers(pipe_rlx), 'comb op reads un-registered BRAM address'

    _check_bit_exact_relaxed('relaxed_addr_guard', comb, pipe_rlx)


if __name__ == '__main__':
    test_relaxed_shares_and_shrinks()
    test_relaxed_address_share_guard()
    print('\nAll mark_bram(relaxed) e2e tests passed.')
    sys.exit(0)
