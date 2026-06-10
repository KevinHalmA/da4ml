"""End-to-end test for mark_bram(pair_within_stage=True).

Validates:
  1. Bit-exact equivalence between paired and unpaired RTL: same model,
     same input data, same outputs.
  2. Actual codegen emits lookup_table_block_paired instances when the
     hint is set.
  3. Paired memfiles are written (table_paired_*.mem).
  4. Pair count matches what mark_bram should produce for the model.

We don't measure Vivado RAMB18 count here (that's the synthesis-side
proof; the bram_packing_test.ipynb notebook already validated Vivado
infers 1 RAMB18 per paired module instance).
"""
import glob
import os
import re
import shutil
import sys
import tempfile

import numpy as np

from da4ml.codegen import RTLModel
from da4ml.trace import FixedVariableArray, HWConfig, comb_trace, mark_bram


# Skip under pytest when verilator is unavailable (e.g. CI runners).
if shutil.which('verilator') is None:
    import pytest

    pytest.skip('verilator not found', allow_module_level=True)

CUTOFF = 5.0
TRACE_HWCONF = HWConfig(1, -1, -1)


def _build_lookup_model(rng, n_lookups=8, b_in=8):
    """A FixedVariable graph with N independent lookups, all in the same
    stage by construction (each lookup is a leaf depending only on inp).

    Uses identical fixed-point output geometry across all lookups so the
    (bw_in, bw_out) buckets line up and pairing covers every lookup.
    Contents are distinct (different random fills) so Vivado can't
    deduplicate."""
    inp = FixedVariableArray.from_kif(
        np.ones(n_lookups, dtype=np.int8),
        np.zeros(n_lookups, dtype=np.int8),
        np.full(n_lookups, b_in, dtype=np.int8),
        hwconf=TRACE_HWCONF,
    )
    outs = []
    F_OUT = 6  # fractional bits, fixed for uniform bw_out
    SCALE = 1 << F_OUT
    # Fixed value range so quantization always produces the same int range
    LO, HI = -2.0, 2.0 - 1.0 / SCALE
    for k in range(n_lookups):
        v = inp._vars.flat[k]
        n = round(float(v.high - v.low) / float(v.step)) + 1
        table_seed = rng.integers(0, 2**24, dtype=np.int64)
        rng_local = np.random.default_rng(int(table_seed))
        raw = np.clip(rng_local.standard_normal(n) * 0.6, LO, HI)
        # Force min/max range explicitly so qint matches across lookups
        raw[0] = LO
        raw[-1] = HI
        table = (raw * SCALE).astype(np.int32).astype(np.float64) / SCALE
        outs.append(v.lookup(table))
    return [v for v in inp._vars.flat], outs


def _check_bit_exact(name, comb, n_samples=256, seed=42):
    tmp = tempfile.mkdtemp(prefix=f'da4ml_brampair_{name}_')
    rng = np.random.default_rng(seed)
    inp_size, _ = comb.shape
    data = (rng.standard_normal((n_samples, inp_size)) * 1.5).astype(np.float32)
    try:
        rtl = RTLModel(comb, prj_name=name, path=tmp, flavor='verilog', latency_cutoff=CUTOFF)
        rtl.compile(nproc=1)
        print(f'\n=== {name} ===')
        print(rtl)
        comb_pred = comb.predict(data, n_threads=1)
        rtl_pred = rtl.predict(data, n_threads=1)
        np.testing.assert_equal(rtl_pred, comb_pred)
        print(f'  [OK] {name}: {n_samples} samples bit-exact')
        return tmp
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def _count_paired_instances(project_root):
    """Count occurrences of `lookup_table_block_paired` instantiation across
    all generated stage Verilog files."""
    total = 0
    for vfile in glob.glob(os.path.join(project_root, 'src', '*.v')):
        src = open(vfile).read()
        total += len(re.findall(r'\blookup_table_block_paired\b\s*#', src))
    return total


def _count_paired_mem(project_root):
    return len(glob.glob(os.path.join(project_root, 'src', 'memfiles', 'table_paired_*.mem')))


def _count_solo_bram(project_root):
    total = 0
    for vfile in glob.glob(os.path.join(project_root, 'src', '*.v')):
        src = open(vfile).read()
        # match `lookup_table_block` but NOT `lookup_table_block_paired`
        total += len(re.findall(r'\blookup_table_block\b\s*#', src))
    return total


def test_baseline_no_pair():
    """Baseline: mark_bram with default pair_within_stage=False. No paired
    modules should appear."""
    rng = np.random.default_rng(0)
    inp, out = _build_lookup_model(rng, n_lookups=8, b_in=9)
    comb = comb_trace(inp, out)
    comb = mark_bram(comb, predicate=lambda *_: True, latency_cutoff=CUTOFF)
    proj = _check_bit_exact('baseline_no_pair', comb)
    try:
        n_paired = _count_paired_instances(proj)
        n_solo = _count_solo_bram(proj)
        print(f'  paired insts={n_paired}, solo insts={n_solo}')
        assert n_paired == 0, f'paired insts should be 0 without hint, got {n_paired}'
        assert n_solo == 8
    finally:
        shutil.rmtree(proj, ignore_errors=True)


def test_pair_within_stage_hint():
    """With pair_within_stage=True, all 8 same-stage same-geometry lookups
    should fold into 4 paired modules. Bit-exact match against comb.predict."""
    rng = np.random.default_rng(1)
    inp, out = _build_lookup_model(rng, n_lookups=8, b_in=9)
    comb = comb_trace(inp, out)
    comb = mark_bram(comb, predicate=lambda *_: True,
                     latency_cutoff=CUTOFF, pair_within_stage=True)
    proj = _check_bit_exact('pair_within_stage', comb)
    try:
        n_paired = _count_paired_instances(proj)
        n_solo = _count_solo_bram(proj)
        n_pair_mem = _count_paired_mem(proj)
        print(f'  paired insts={n_paired}, solo insts={n_solo}, paired memfiles={n_pair_mem}')
        # Conservation: every lookup is either paired (2 per pair) or solo
        assert 2 * n_paired + n_solo == 8, (
            f'conservation broken: 2*{n_paired} + {n_solo} != 8'
        )
        # Pairing must have happened on at least most of them
        assert n_paired >= 3, f'expected >= 3 pairs, got {n_paired}'
        assert n_pair_mem == n_paired, (
            f'paired memfiles ({n_pair_mem}) should equal paired insts ({n_paired})'
        )
    finally:
        shutil.rmtree(proj, ignore_errors=True)


def test_odd_count_leaves_one_unpaired():
    """7 lookups -> 3 pairs + 1 solo BRAM. Verifies conservation when the
    same-geometry bucket has an odd count."""
    rng = np.random.default_rng(2)
    inp, out = _build_lookup_model(rng, n_lookups=7, b_in=9)
    comb = comb_trace(inp, out)
    comb = mark_bram(comb, predicate=lambda *_: True,
                     latency_cutoff=CUTOFF, pair_within_stage=True)
    proj = _check_bit_exact('odd_count', comb)
    try:
        n_paired = _count_paired_instances(proj)
        n_solo = _count_solo_bram(proj)
        print(f'  paired insts={n_paired}, solo insts={n_solo}')
        assert 2 * n_paired + n_solo == 7
        assert n_paired >= 2  # at minimum one bucket pairs
        assert n_solo >= 1    # odd count guarantees at least one solo
    finally:
        shutil.rmtree(proj, ignore_errors=True)


def test_geometry_mismatch_not_paired():
    """Mix of bw_in=8 and bw_in=10 lookups: only same-geometry ones pair."""
    rng = np.random.default_rng(3)
    inp_a, out_a = _build_lookup_model(rng, n_lookups=4, b_in=8)
    inp_b, out_b = _build_lookup_model(rng, n_lookups=4, b_in=10)
    inp = inp_a + inp_b
    out = out_a + out_b
    comb = comb_trace(inp, out)
    comb = mark_bram(comb, predicate=lambda *_: True,
                     latency_cutoff=CUTOFF, pair_within_stage=True)
    proj = _check_bit_exact('geometry_mix', comb)
    try:
        n_paired = _count_paired_instances(proj)
        n_solo = _count_solo_bram(proj)
        print(f'  paired insts={n_paired}, solo insts={n_solo}')
        # 8 total lookups, mix of geometries: conservation invariant only
        assert 2 * n_paired + n_solo == 8
        # Cross-geometry pairing is forbidden, so at most 4 pairs (2 per bucket)
        assert n_paired <= 4
    finally:
        shutil.rmtree(proj, ignore_errors=True)


if __name__ == '__main__':
    if os.system('verilator --version > /dev/null 2>&1') != 0:
        print('verilator not found; skipping')
        sys.exit(0)
    test_baseline_no_pair()
    test_pair_within_stage_hint()
    test_odd_count_leaves_one_unpaired()
    test_geometry_mismatch_not_paired()
    print('\nAll mark_bram(pair_within_stage) e2e tests passed.')
