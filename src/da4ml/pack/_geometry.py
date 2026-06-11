"""IR-derived resource features: promotion counts, the exact RAMB tile count
codegen would emit, the registered-bit count and the pipeline depth. All are
closed-form functions of the (marked) ``CombLogic``; no Vivado involved."""

from math import ceil

from ..codegen.rtl.verilog.comb import _compute_bram_pairings
from ..trace.pipeline import to_pipeline
from ..types import CombLogic, Op, minimal_kif

# UltraScale+ block-RAM capacities (bits). A tile is two RAMB18 or one RAMB36;
# _compute_bram_pairings uses the same RAMB18 bound for pair eligibility.
_RAMB18_BITS = 18432
_RAMB36_BITS = 36864

# IR flag masks, mirroring trace/pipeline.py.
_BRAM_FLAG = 1 << 32  # op.data bit 32: BRAM-backed lookup (opcode 8)
_DSP_ADDER_MASK = 0b11  # op.impl bits 0/1: DSP-adder promoted (opcode 0/1/4)


def _is_bram_lookup(op: Op) -> bool:
    return op.opcode == 8 and bool((op.data >> 32) & 1)


def _is_dsp_adder(op: Op) -> bool:
    return op.opcode in (0, 1, 4) and bool(op.impl & _DSP_ADDER_MASK)


def n_bram_promoted(comb: CombLogic) -> int:
    """Number of lookup ops promoted to BRAM."""
    return sum(1 for op in comb.ops if _is_bram_lookup(op))


def dsp_adder_promotions(comb: CombLogic) -> tuple[float, int]:
    """Return ``(cost_sum, count)`` over DSP-adder-promoted ops.

    ``mark_dsp_adder`` leaves ``op.cost`` untouched, so ``cost_sum`` is the
    size-weighted LUT/carry cost the promoted adders would have consumed in
    fabric, i.e. the LUT budget the DSP offload removes.
    """
    cost_sum = 0.0
    count = 0
    for op in comb.ops:
        if _is_dsp_adder(op):
            cost_sum += op.cost
            count += 1
    return cost_sum, count


def _single_lookup_tiles(bits: int) -> float:
    """Tile cost of one unpaired ``lookup_table_block`` of ``bits`` ROM bits."""
    if bits <= _RAMB18_BITS:
        return 0.5  # one RAMB18
    if bits <= _RAMB36_BITS:
        return 1.0  # one RAMB36
    return float(ceil(bits / _RAMB36_BITS))


def bram_tiles(comb: CombLogic, latency_cutoff: float, relaxed: bool = False) -> float:
    """Exact RAMB tile count codegen would emit for the promoted lookups.

    Mirrors the codegen path: split into stages (:func:`to_pipeline`), apply
    the same per-stage pairing decision (:func:`_compute_bram_pairings`), then
    charge each emitted module by its ROM geometry. A paired module or a small
    single lookup is one RAMB18 (0.5 tile); a larger single lookup takes one
    or more RAMB36.

    Parameters
    ----------
    comb : CombLogic
        BRAM-marked logic. Mark with ``mark_bram(..., pair_within_stage=True)``
        so the pair hints are present; without them every lookup is charged
        solo.
    latency_cutoff : float
        The pipelining cutoff used for staging; must match the build's cutoff.
    relaxed : bool, default False
        Staging mode; must match the mark.

    Returns
    -------
    float
        Block-RAM tiles (RAMB18 = 0.5, RAMB36 = 1.0).
    """
    if latency_cutoff <= 0 or n_bram_promoted(comb) == 0:
        return 0.0
    pipe = to_pipeline(comb, latency_cutoff, verbose=False, relaxed=relaxed)
    tiles = 0.0
    for sol in pipe.solutions:
        pair_a_of, pair_b_of = _compute_bram_pairings(sol)
        for i, op in enumerate(sol.ops):
            if not _is_bram_lookup(op):
                continue
            if i in pair_b_of:
                continue  # B-side: counted by its A partner
            if i in pair_a_of:
                tiles += 0.5
                continue
            bw_in = sum(minimal_kif(sol.ops[op.id0].qint))
            bw_out = sum(minimal_kif(op.qint))
            tiles += _single_lookup_tiles((1 << bw_in) * bw_out)
    return tiles


def pipeline_features(comb: CombLogic, latency_cutoff: float, relaxed: bool = False) -> tuple[int, int]:
    """Return ``(reg_bits, n_stages)`` for the pipelined logic.

    ``reg_bits`` is the total registered bit count (the FF feature);
    ``n_stages`` is the cycle latency, exact pre-Vivado.
    """
    if latency_cutoff <= 0:
        return 0, 1
    pipe = to_pipeline(comb, latency_cutoff, verbose=False, relaxed=relaxed)
    return pipe.reg_bits, len(pipe.solutions)
