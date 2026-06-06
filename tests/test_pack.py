import numpy as np
import pytest

from da4ml.pack import (
    MarkConfig,
    ModelSpec,
    ResourceBudget,
    ResourceVector,
    anchor_configs,
    build_front,
    calibrate_from_synth,
    default_candidates,
    fit_model,
    pack,
    select_best,
)
from da4ml.pack._geometry import (
    _single_lookup_tiles,
    bram_tiles,
    dsp_adder_promotions,
    n_bram_promoted,
    pipeline_features,
)
from da4ml.trace import FixedVariableArray, HWConfig, comb_trace, mark_bram

CUTOFF = 5.0
HW = HWConfig(1, -1, -1)


def _build_mixed_model(n=8, b_in=8, f_out=6, seed=0):
    """``n`` independent lookups of uniform geometry, summed pairwise into
    n/2 adders, so both opcode-8 (BRAM-able) and opcode-0 (DSP-able) ops
    are present."""
    rng = np.random.default_rng(seed)
    inp = FixedVariableArray.from_kif(
        np.ones(n, dtype=np.int8), np.zeros(n, dtype=np.int8),
        np.full(n, b_in, dtype=np.int8), hwconf=HW,
    )
    scale = 1 << f_out
    lo, hi = -2.0, 2.0 - 1.0 / scale
    lks = []
    for k in range(n):
        v = inp._vars.flat[k]
        m = round(float(v.high - v.low) / float(v.step)) + 1
        raw = np.clip(rng.standard_normal(m) * 0.6, lo, hi)
        raw[0], raw[-1] = lo, hi
        table = (raw * scale).astype(np.int32).astype(np.float64) / scale
        lks.append(v.lookup(table))
    outs = [lks[i] + lks[i + 1] for i in range(0, n - 1, 2)]
    return [v for v in inp._vars.flat], outs


@pytest.fixture(scope='module')
def comb():
    inps, outs = _build_mixed_model()
    return comb_trace(inps, outs)


def test_single_lookup_tiles_thresholds():
    assert _single_lookup_tiles(1) == 0.5
    assert _single_lookup_tiles(18432) == 0.5  # exactly one RAMB18
    assert _single_lookup_tiles(18433) == 1.0  # spills to RAMB36
    assert _single_lookup_tiles(36864) == 1.0
    assert _single_lookup_tiles(36865) == 2.0


def test_bram_tiles_matches_codegen_module_count(comb, tmp_path):
    """For uniform small lookups every module is a RAMB18 (0.5 tile), so
    bram_tiles must equal 0.5 * (#paired + #single) the codegen emits."""
    import re

    from da4ml.codegen import RTLModel

    marked = mark_bram(comb, predicate=lambda a, b: a >= 4 and b >= 4,
                       latency_cutoff=CUTOFF, pair_within_stage=True)
    assert n_bram_promoted(marked) > 0

    d = tmp_path / 'prj'
    RTLModel(marked, 'jsc', str(d), latency_cutoff=CUTOFF, flavor='verilog').write()
    txt = ''.join(p.read_text() for p in (d / 'src').glob('jsc_stage*.v'))
    n_pair = len(re.findall(r'\blookup_table_block_paired\b', txt))
    n_single = len(re.findall(r'\blookup_table_block\b(?!_paired)', txt))

    assert bram_tiles(marked, CUTOFF) == pytest.approx(0.5 * (n_pair + n_single))


def test_bram_tiles_zero_without_marks(comb):
    assert bram_tiles(comb, CUTOFF) == 0.0
    assert n_bram_promoted(comb) == 0


def test_dsp_adder_promotions_width_weighted(comb):
    cost0, n0 = dsp_adder_promotions(comb)
    assert (cost0, n0) == (0.0, 0)
    marked = MarkConfig(dsp_bo=4).apply(comb, CUTOFF)
    s, n = dsp_adder_promotions(marked)
    assert n > 0 and s > 0  # promoted adders keep their original op.cost


def test_pipeline_features(comb):
    reg_bits, n_stages = pipeline_features(comb, CUTOFF)
    assert reg_bits > 0 and n_stages >= 1


def test_resource_vector_arithmetic():
    v = ResourceVector(100, 200, 4.0, 8, latency=3)
    assert (v * 3).lut == 300 and (v * 3).bram == 12.0
    assert (v + v).dsp == 16 and (v + v).latency == 3


def test_budget_usable_and_fits():
    b = ResourceBudget(1000, 1000, 100, 100, margins=dict(lut=0.1, ff=0.1, bram=0.05, dsp=0.05))
    assert b.usable().lut == pytest.approx(900)
    assert b.fits(ResourceVector(900, 900, 95, 95))
    assert not b.fits(ResourceVector(901, 0, 0, 0))
    assert b.binding(ResourceVector(901, 0, 200, 0)) == ['lut', 'bram']


def test_calibrate_from_synth_recovers_line(comb):
    """Feed measured numbers generated from a known line; the recovered model
    must reproduce them and predict the baseline back exactly."""
    anchors = anchor_configs(bram_floor=(4, 4), bo_cal=4)
    A, B = 1000.0, 0.5  # LUT* = A + B*cost
    Aff, Bff = 500.0, 0.3  # FF*  = Aff + Bff*reg_bits
    KAPPA, RATE = 1.2, 0.8  # LUT saved per adder-cost; DSP per adder

    feats = {}
    for label, cfg in anchors.items():
        m = cfg.apply(comb, CUTOFF)
        s, n = dsp_adder_promotions(m)
        rb, _ = pipeline_features(m, CUTOFF)
        feats[label] = dict(cost=m.cost, reg_bits=rb, s=s, n=n)

    measured = {}
    for label, fa in feats.items():
        lut = A + B * fa['cost'] - KAPPA * fa['s']
        ff = Aff + Bff * fa['reg_bits']
        measured[label] = dict(lut=lut, ff=ff, bram=0.0, dsp=RATE * fa['n'])

    rm = calibrate_from_synth(comb, CUTOFF, anchors, measured,
                              synth_to_route_lut=1.0, synth_to_route_ff=1.0)
    assert rm.a_lut == pytest.approx(A, rel=1e-6)
    assert rm.b_lut == pytest.approx(B, rel=1e-6)
    assert rm.a_ff == pytest.approx(Aff, rel=1e-6)
    assert rm.b_ff == pytest.approx(Bff, rel=1e-6)
    assert rm.kappa_lut == pytest.approx(KAPPA, rel=1e-6)
    assert rm.dsp_per_adder == pytest.approx(RATE, rel=1e-6)

    base = rm.predict(comb, MarkConfig())
    assert base.lut == pytest.approx(measured['A0_baseline']['lut'], rel=1e-6)
    assert base.ff == pytest.approx(measured['A0_baseline']['ff'], rel=1e-6)


def test_calibrate_requires_two_line_anchors(comb):
    anchors = {'A0_baseline': MarkConfig()}
    with pytest.raises(ValueError):
        calibrate_from_synth(comb, CUTOFF, anchors, {'A0_baseline': dict(lut=1, ff=1, bram=0, dsp=0)})


def _toy_model(comb):
    anchors = anchor_configs(bram_floor=(4, 4), bo_cal=4)
    feats = {l: c.apply(comb, CUTOFF) for l, c in anchors.items()}
    measured = {
        'A0_baseline': dict(lut=1000 + 0.5 * feats['A0_baseline'].cost, ff=400, bram=0, dsp=0),
        'A1_bram_max': dict(lut=1000 + 0.5 * feats['A1_bram_max'].cost, ff=600, bram=0, dsp=0),
        'A2_dsp_cal':  dict(lut=1000 + 0.5 * feats['A2_dsp_cal'].cost - 50, ff=400, bram=0,
                            dsp=0.8 * dsp_adder_promotions(feats['A2_dsp_cal'])[1]),
    }
    return calibrate_from_synth(comb, CUTOFF, anchors, measured)


def test_build_front_and_select(comb):
    rm = _toy_model(comb)
    configs = default_candidates(bram_floor=(4, 4))
    front = build_front(rm, comb, configs)
    assert len(front) == len(configs)
    assert all(c.predicted.lut > 0 for c in front)

    big = ResourceBudget(1e9, 1e9, 1e9, 1e9)
    best = select_best(front, big, objective=('min_dsp', 'min_bram'))
    assert best is not None
    # min-DSP objective must not choose a DSP-promoting predicate when a
    # zero-DSP one is available.
    assert best.predicted.dsp == 0

    tiny = ResourceBudget(1, 1, 1, 1)
    assert select_best(front, tiny, objective=('min_dsp',)) is None


def test_fit_model_with_precalibrated_model(comb):
    rm = _toy_model(comb)
    res = fit_model(comb, dict(lut=1e9, ff=1e9, bram=1e9, dsp=1e9), model=rm, verbose=False)
    assert res.feasible and res.config is not None
    assert 'FIT' in res.summary()

    infeasible = fit_model(comb, dict(lut=1, ff=1, bram=1, dsp=1), model=rm, verbose=False)
    assert not infeasible.feasible and infeasible.binding


def test_fit_model_needs_model_or_vivado(comb):
    with pytest.raises(ValueError):
        fit_model(comb, dict(lut=1, ff=1, bram=1, dsp=1), verbose=False)


def test_pack_single_model_delegates(comb):
    rm = _toy_model(comb)
    spec = ModelSpec(comb_base=comb, model=rm, n_instances=2)
    res = pack([spec], dict(lut=1e9, ff=1e9, bram=1e9, dsp=1e9))
    assert res.feasible and res.n_instances == 2


def test_pack_multi_model_not_implemented(comb):
    rm = _toy_model(comb)
    specs = [ModelSpec(comb, rm), ModelSpec(comb, rm)]
    with pytest.raises(NotImplementedError):
        pack(specs, dict(lut=1e9, ff=1e9, bram=1e9, dsp=1e9))
