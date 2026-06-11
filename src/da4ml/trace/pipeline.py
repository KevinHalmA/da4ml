from collections.abc import Callable
from math import ceil, floor, log2

from .._binary.cmvm_bin import cost_add
from ..types import CombLogic, Op, Pipeline, minimal_kif
from .fixed_variable import FixedVariable, HWConfig
from .tracer import comb_trace


def retime_pipeline(csol: Pipeline, verbose: bool = True) -> Pipeline:
    # Retiming replays the pipeline through fresh FixedVariables, which
    # drops the clocked-op flags. Skip when any clocked placement has
    # been pinned at trace time or by a mark_* pass.
    has_clocked = any(_is_clocked_op(op) for sol in csol.solutions for op in sol.ops)
    if has_clocked:
        if verbose:
            print('retime_pipeline: skipping (clocked-op placements present)')
        return csol

    n_stages = len(csol[0])
    cutoff_high = max(max(sol.out_latency) / (i + 1) for i, sol in enumerate(csol[0]))
    cutoff_low = max(csol.out_latencies) / n_stages
    adder_size, carry_size = csol[0][0].adder_size, csol[0][0].carry_size
    best = csol
    while cutoff_high - cutoff_low > 1:
        cutoff = (cutoff_high + cutoff_low) // 2
        _hwconf = HWConfig(adder_size, carry_size, cutoff)
        inp = [FixedVariable(*qint, hwconf=_hwconf) for qint in csol.inp_qint]
        try:
            out = list(csol(inp))
        except AssertionError:
            cutoff_low = cutoff
            continue
        _sol = to_pipeline(comb_trace(inp, out), cutoff, retiming=False)
        if len(_sol[0]) > n_stages:
            cutoff_low = cutoff
        else:
            cutoff_high = cutoff
            best = _sol
    if verbose:
        print(f'actual cutoff: {cutoff_high}')
    return best


def _get_new_idx(
    idx: int,
    locator: list[dict[int, int]],
    opd: dict[int, list[Op]],
    out_idxd: dict[int, list[int]],
    ops: list[Op],
    stage: int,
    latency_cutoff: float,
):
    if idx < 0:
        return idx
    p0_stages = locator[idx].keys()
    if stage not in p0_stages:
        # Need to copy parent to later states
        p0_stage = max(p0_stages)
        p0_idx = locator[idx][p0_stage]
        for j in range(p0_stage, stage):
            op0 = ops[idx]
            latency = float(latency_cutoff * (j + 1))
            out_idxd.setdefault(j, []).append(locator[idx][j])
            _copy_op = Op(len(out_idxd[j]) - 1, -1, -1, 0, op0.qint, latency, 0.0)
            opd.setdefault(j + 1, []).append(_copy_op)
            p0_idx = len(opd[j + 1]) - 1
            locator[idx][j + 1] = p0_idx
    else:
        p0_idx = locator[idx][stage]
    return p0_idx


def to_pipeline(
    comb: CombLogic, latency_cutoff: float, retiming: bool = True, verbose: bool = True, relaxed: bool = False
) -> Pipeline:
    """Split the record into multiple stages based on the latency of the operations.
    Only useful for HDL generation.

    Parameters
    ----------
    sol : CombLogic
        The combinational logic to be pipelined into multiple stages.
    latency_cutoff : float
        The latency cutoff for splitting the operations.
    retiming : bool
        Whether to retime the solution after splitting. Default is True.
        If False, new stages are created when the propagation latency exceeds the cutoff.
        If True, after the first round of splitting, the solution is retimed balance the delay within each stage.
    verbose : bool
        Whether to print the actual cutoff used for splitting. Only used if rebalance is True.
        Default is True.
    relaxed : bool
        Skip the stage-isolation safety net. Use with ``mark_*(relaxed=True)``,
        which leaves combinational ops sharing clocked stages on purpose.
        Default is False.

    Returns
    -------
    CascadedSolution
        The cascaded solution with multiple stages.
    """
    assert len(comb.ops) > 0, 'No operations in the record'
    for i, op in enumerate(comb.ops):
        if op.id1 != -1:
            break

    def get_stage(op: Op) -> int:
        return floor(op.latency / (latency_cutoff + 1e-9)) if latency_cutoff > 0 else 0

    # Safety net for trace-time clocked placements (e.g. FixedVariable.lookup(impl='bram')):
    # if any combinational op landed in a stage holding a clocked op, re-run the
    # mark_bram sweep with a false predicate to enforce stage isolation.
    # Skipped under relaxed staging, where the sharing is intentional.
    if latency_cutoff > 0 and not relaxed and any(_is_clocked_op(op) for op in comb.ops):
        clocked_stages = {get_stage(op) for op in comb.ops if _is_clocked_op(op)}
        mixed = any(
            (op.opcode != -1) and (not _is_clocked_op(op)) and (get_stage(op) in clocked_stages)
            for op in comb.ops
        )
        if mixed:
            comb = mark_bram(comb, predicate=lambda *_: False, latency_cutoff=latency_cutoff)

    opd: dict[int, list[Op]] = {}
    out_idxd: dict[int, list[int]] = {}

    locator: list[dict[int, int]] = []

    ops = comb.ops.copy()
    lat = max(ops[i].latency for i in comb.out_idxs)
    for i in comb.out_idxs:
        op_out = ops[i]
        ops.append(Op(i, -1001, -1001, 0, op_out.qint, lat, 0.0))

    for i, op in enumerate(ops):
        stage = get_stage(op)
        if op.opcode == -1:
            # Copy from external buffer
            opd.setdefault(stage, []).append(op)
            locator.append({stage: len(opd[stage]) - 1})
            continue

        p0_idx = _get_new_idx(op.id0, locator, opd, out_idxd, ops, stage, latency_cutoff)
        p1_idx = _get_new_idx(op.id1, locator, opd, out_idxd, ops, stage, latency_cutoff)
        if op.opcode in (6, -6):
            k = op.data & 0xFFFFFFFF
            _shift = (op.data >> 32) & 0xFFFFFFFF
            k = _get_new_idx(k, locator, opd, out_idxd, ops, stage, latency_cutoff)
            data = _shift << 32 | k
        else:
            data = op.data

        if p1_idx == -1001:
            # Output to external buffer
            out_idxd.setdefault(stage, []).append(p0_idx)
        else:
            _Op = Op(p0_idx, p1_idx, op.opcode, data, op.qint, op.latency, op.cost, op.impl)
            opd.setdefault(stage, []).append(_Op)
            locator.append({stage: len(opd[stage]) - 1})
    sols = []
    max_stage = max(opd.keys())
    n_in = comb.shape[0]
    for stage in range(len(opd.keys())):
        _ops = opd[stage]
        _out_idx = out_idxd[stage]
        n_out = len(_out_idx)

        if stage == max_stage:
            out_shifts = comb.out_shifts
            out_negs = comb.out_negs
        else:
            out_shifts = [0] * len(_out_idx)
            out_negs = [False] * len(_out_idx)

        if comb.lookup_tables is not None:
            _ops, lookup_tables = remap_table_idxs(comb, _ops)
        else:
            lookup_tables = None
        _sol = CombLogic(
            shape=(n_in, n_out),
            inp_shifts=[0] * n_in,
            out_idxs=_out_idx,
            out_shifts=out_shifts,
            out_negs=out_negs,
            ops=_ops,
            carry_size=comb.carry_size,
            adder_size=comb.adder_size,
            lookup_tables=lookup_tables,
        )
        sols.append(_sol)

        n_in = n_out
    csol = Pipeline(tuple(sols))

    if retiming:
        csol = retime_pipeline(csol, verbose=verbose)
    return csol


def remap_table_idxs(comb: CombLogic, _ops: list[Op]) -> tuple[list[Op], tuple]:
    assert comb.lookup_tables is not None
    # op.data carries the table index in bits [31:0] and codegen flags
    # (impl in bit 32) in the upper bits; remap on the table index only
    # and preserve the upper bits.
    _IDX_MASK = 0xFFFFFFFF
    table_idxs = sorted({op.data & _IDX_MASK for op in _ops if op.opcode == 8})
    remap = {j: i for i, j in enumerate(table_idxs)}
    _ops_remap: list[Op] = []
    for op in _ops:
        if op.opcode == 8:
            high_bits = op.data & ~_IDX_MASK
            new_data = remap[op.data & _IDX_MASK] | high_bits
            op = Op(op.id0, op.id1, op.opcode, new_data, op.qint, op.latency, op.cost, op.impl)
        _ops_remap.append(op)
    lookup_tables = tuple(comb.lookup_tables[i] for i in table_idxs)
    return _ops_remap, lookup_tables


# Codegen flag layout
# -------------------
# op.data bit 32 — BRAM ROM for opcode 8 (lookup table). The remaining 32
#                  bits hold the table index, hence the high-bit trick.
# op.data bit 33 — DSP48 multiplier for opcode 7 (vmul). Same rationale.
# op.impl bit 0  — clocked DSP-adder (registered, +1 cycle, guaranteed DSP).
# op.impl bit 1  — combinational DSP-adder (use_dsp attribute, no latency).
# op.impl bit 4  — same-stage BRAM pair hint, consumed by codegen.
# cadd's op.data is signed, so its DSP-adder flag lives in op.impl rather
# than op.data to avoid sign-extension collisions.
_BRAM_BIT = 1 << 32
_DSP_BIT = 1 << 33
_DSP_ADD_BIT = 1
_DSP_ADD_COMB_BIT = 1 << 1
_BRAM_PAIR_HINT_BIT = 1 << 4


def _is_bram_op(op: Op) -> bool:
    return op.opcode == 8 and bool((op.data >> 32) & 1)


def _is_dsp_op(op: Op) -> bool:
    return op.opcode == 7 and bool((op.data >> 33) & 1)


def _is_dsp_adder_op(op: Op) -> bool:
    return op.opcode in (0, 1, 4) and bool(op.impl & _DSP_ADD_BIT)


def _is_clocked_op(op: Op) -> bool:
    """True if the op carries an internal output flop (BRAM readout or DSP
    P-register). The combinational DSP-adder is not clocked."""
    return _is_bram_op(op) or _is_dsp_op(op) or _is_dsp_adder_op(op)


def _atomic_dlat(op: Op, parents: list[Op], adder_size: int, carry_size: int) -> float:
    """Atomic dlat an op adds on top of its parents' latency. Mirrors the
    math in :py:meth:`FixedVariable.get_cost_and_latency`, but works on Op
    tuples so the sweep doesn't need the FixedVariable graph."""
    code = op.opcode
    if code in (-1, 2, -2, 3, -3, 4, 5):
        return 0.0
    if code in (0, 1, 6, -6):
        return cost_add(parents[0].qint, parents[1].qint, 0, False, adder_size, carry_size)[0]
    if code == 7:
        p0, p1 = parents
        b0, b1 = sum(minimal_kif(p0.qint)), sum(minimal_kif(p1.qint))
        dlat0 = cost_add(p0.qint, p0.qint, 0, False, adder_size, carry_size)[0]
        dlat1 = cost_add(p1.qint, p1.qint, 0, False, adder_size, carry_size)[0]
        return max(dlat0 * b1, dlat1 * b0)
    if code == 8:
        bw_in = sum(minimal_kif(parents[0].qint))
        return float(max(bw_in - 6, 1))
    if code in (9, -9):
        return 1.0 if op.data != 0 else 0.0
    if code == 10:
        return 1.0
    raise NotImplementedError(f'unknown opcode {code} for latency recompute')


def _atomic_cost(op: Op, parents: list[Op], adder_size: int, carry_size: int, *, is_bram: bool = False) -> float:
    """Cost recompute for a single op. Only the BRAM-promoted lookup
    cost changes after the sweep; everything else keeps its original cost."""
    if op.opcode != 8:
        return op.cost
    bw_in = sum(minimal_kif(parents[0].qint))
    bw_out = sum(minimal_kif(op.qint))
    if is_bram:
        return bw_out * 0.05
    cost = (2 ** max(bw_in - 5, 0)) * ceil(bw_out / 2)
    if bw_in < 5:
        cost *= bw_in / 5
    return float(cost)


def _parent_indices(op: Op) -> list[int]:
    out: list[int] = []
    if op.id0 >= 0:
        out.append(op.id0)
    if op.id1 >= 0:
        out.append(op.id1)
    if abs(op.opcode) == 6:
        out.append(op.data & 0xFFFFFFFF)
    return out


_FALSE_BRAM_PREDICATE: Callable[[int, int], bool] = lambda *_: False
_FALSE_DSP_PREDICATE: Callable[[int, int, int], bool] = lambda *_: False


def _mark_clocked_sweep(
    comb: CombLogic,
    bram_predicate: Callable[[int, int], bool],
    dsp_predicate: Callable[[int, int, int], bool],
    latency_cutoff: float,
    clocked_stages_to_avoid: set[int],
    relaxed: bool = False,
    clocked_parent_idxs: set[int] | None = None,
) -> tuple[list[Op], set[int], set[int], set[int], set[int]]:
    """Single forward sweep of the clocked-op promotion algorithm.

    Promotes opcode-8 lookups to BRAM and opcode-7 vmuls to DSP when the
    respective predicates fire, recomputes downstream latencies, and pushes
    non-clocked ops out of ``clocked_stages_to_avoid``. Clocked ops may
    co-occupy a stage (their internal output flops align); combinational
    ops may not (they would feed the inter-stage register a cycle ahead
    of the clocked output). With ``relaxed``, only ops reading a clocked
    op's un-registered direct input are evicted; the rest share the stage.

    Returns ``(new_ops, bram_stages, dsp_stages, dsp_adder_stages,
    clocked_parents)``; ``clocked_parents`` holds the graph indices of
    the clocked ops' direct parents.
    """
    new_ops: list[Op] = []
    bram_stages: set[int] = set()
    dsp_stages: set[int] = set()
    dsp_adder_stages: set[int] = set()
    clocked_parents: set[int] = set()
    if clocked_parent_idxs is None:
        clocked_parent_idxs = set()
    adder_size, carry_size = comb.adder_size, comb.carry_size

    def stage_of(lat: float) -> int:
        return floor(lat / (latency_cutoff + 1e-9))

    for i, op in enumerate(comb.ops):
        if op.opcode == -1:
            new_ops.append(op)
            continue

        parent_ids = _parent_indices(op)
        parents = [new_ops[pid] for pid in parent_ids]
        parent_lat = max((p.latency for p in parents), default=0.0)

        new_data = op.data
        new_impl = op.impl

        # Clocked promotions all use the same placement: the clocked op lands
        # in parent_stage+1 and consumers in parent_stage+2. The wrapper's
        # stage_inp register is dropped in codegen for clocked stages, so the
        # primitive's internal flop becomes the inter-stage register and a
        # clocked stage costs one cycle.
        if op.opcode == 8:
            assert len(parents) == 1
            bw_in = sum(minimal_kif(parents[0].qint))
            bw_out = sum(minimal_kif(op.qint))
            already_bram = bool((op.data >> 32) & 1)
            if already_bram or bool(bram_predicate(bw_in, bw_out)):
                new_data = op.data | _BRAM_BIT
                parent_stage = floor(parent_lat / (latency_cutoff + 1e-9))
                new_lat = (parent_stage + 2) * latency_cutoff - 1e-6
                new_cost = _atomic_cost(op, parents, adder_size, carry_size, is_bram=True)
                new_ops.append(Op(op.id0, op.id1, op.opcode, new_data, op.qint, new_lat, new_cost, new_impl))
                bram_stages.add(stage_of(new_lat))
                clocked_parents.update(parent_ids)
                continue

        elif op.opcode == 7:
            assert len(parents) == 2
            bw0 = sum(minimal_kif(parents[0].qint))
            bw1 = sum(minimal_kif(parents[1].qint))
            bw_out = sum(minimal_kif(op.qint))
            already_dsp = bool((op.data >> 33) & 1)
            if already_dsp or bool(dsp_predicate(bw0, bw1, bw_out)):
                new_data = op.data | _DSP_BIT
                parent_stage = floor(parent_lat / (latency_cutoff + 1e-9))
                new_lat = (parent_stage + 2) * latency_cutoff - 1e-6
                new_cost = 0.0  # DSP slice; LUT charge is zero.
                new_ops.append(Op(op.id0, op.id1, op.opcode, new_data, op.qint, new_lat, new_cost, new_impl))
                dsp_stages.add(stage_of(new_lat))
                clocked_parents.update(parent_ids)
                continue

        elif op.opcode in (0, 1, 4) and bool(op.impl & _DSP_ADD_BIT):
            # Pre-flagged by mark_dsp_adder; just recompute latency for
            # clocked placement.
            parent_stage = floor(parent_lat / (latency_cutoff + 1e-9))
            new_lat = (parent_stage + 2) * latency_cutoff - 1e-6
            new_ops.append(Op(op.id0, op.id1, op.opcode, new_data, op.qint, new_lat, 0.0, new_impl))
            dsp_adder_stages.add(stage_of(new_lat))
            clocked_parents.update(parent_ids)
            continue

        dlat = _atomic_dlat(op, parents, adder_size, carry_size)
        naive = parent_lat + dlat
        new_lat = naive

        # Snap to the stage boundary for ops with non-zero atomic latency.
        if op.opcode in (0, 1, 6, -6, 7) and dlat > 0:
            if ceil(naive / latency_cutoff) > ceil(parent_lat / latency_cutoff):
                assert dlat <= latency_cutoff, (
                    f'op {i} (opcode {op.opcode}) atomic dlat {dlat} exceeds latency_cutoff {latency_cutoff}'
                )
                new_lat = ceil(parent_lat / latency_cutoff) * latency_cutoff + dlat

        # Force consumers of clocked ops past the clocked stage boundary,
        # even when their atomic dlat is zero.
        if any(_is_clocked_op(p) for p in parents):
            min_stage_lat = ceil(parent_lat / latency_cutoff) * latency_cutoff + max(dlat, 1e-6)
            if min_stage_lat > new_lat:
                new_lat = min_stage_lat

        # Non-clocked ops avoid stages occupied by clocked ops. Under relaxed
        # staging only readers of a clocked op's direct input are evicted:
        # that signal is emitted un-registered for the primitive's internal
        # flop, so a combinational reader would see next-token data.
        if clocked_stages_to_avoid and (not relaxed or any(pid in clocked_parent_idxs for pid in parent_ids)):
            tgt = stage_of(new_lat)
            while tgt in clocked_stages_to_avoid:
                tgt += 1
            min_lat = tgt * latency_cutoff + max(dlat, 1e-6)
            if min_lat > new_lat:
                new_lat = min_lat

        new_cost = _atomic_cost(op, parents, adder_size, carry_size, is_bram=False) if op.opcode == 8 else op.cost
        new_ops.append(Op(op.id0, op.id1, op.opcode, new_data, op.qint, new_lat, new_cost, new_impl))

    return new_ops, bram_stages, dsp_stages, dsp_adder_stages, clocked_parents


def _mark_clocked(
    comb: CombLogic,
    bram_predicate: Callable[[int, int], bool],
    dsp_predicate: Callable[[int, int, int], bool],
    latency_cutoff: float,
    *,
    max_iter: int = 256,
    fn_name: str = 'mark_clocked',
    relaxed: bool = False,
) -> CombLogic:
    """Fixed-point driver behind :func:`mark_bram` / :func:`mark_dsp` /
    :func:`mark_dsp_adder`. Sweeps until the union of BRAM, DSP and
    DSP-adder stages is stable: each iteration may push non-clocked ops
    forward, which shifts parent latencies of downstream clocked ops,
    which shifts the clocked-stage set. Typically converges in a handful
    of iterations; deep dependency chains need more."""
    assert latency_cutoff > 0, f'{fn_name} requires a positive latency_cutoff'

    new_ops, bram_stages, dsp_stages, dsp_adder_stages, clocked_parents = _mark_clocked_sweep(
        comb, bram_predicate, dsp_predicate, latency_cutoff, set(), relaxed
    )
    clocked_stages = bram_stages | dsp_stages | dsp_adder_stages

    if not clocked_stages:
        return comb._replace(ops=new_ops)

    for _ in range(max_iter):
        new_ops, bram_stages, dsp_stages, dsp_adder_stages, next_parents = _mark_clocked_sweep(
            comb, bram_predicate, dsp_predicate, latency_cutoff, clocked_stages, relaxed, clocked_parents
        )
        next_clocked = bram_stages | dsp_stages | dsp_adder_stages
        if next_clocked == clocked_stages and next_parents == clocked_parents:
            return comb._replace(ops=new_ops)
        clocked_stages = next_clocked
        clocked_parents = next_parents

    raise RuntimeError(
        f'{fn_name}: clocked-stage fixed point did not converge in {max_iter} iterations. '
        'Each iteration only advances the dependency cascade by one stage; raise max_iter '
        '(try 1024) or loosen the predicate.'
    )


def mark_bram(
    comb: CombLogic,
    predicate: Callable[[int, int], bool],
    latency_cutoff: float,
    *,
    pair_within_stage: bool = False,
    max_iter: int = 256,
    relaxed: bool = False,
) -> CombLogic:
    """Post-trace BRAM promotion of opcode-8 (lookup) ops.

    For every lookup op where ``predicate(bw_in, bw_out)`` returns True,
    set the BRAM flag (``op.data`` bit 32) and recompute that op's
    latency + cost using the BRAM cost model. Downstream latencies are
    swept forward so the IR stays consistent and :func:`to_pipeline`
    places stages identically to a trace-time pin.

    BRAM lookups have a 1-cycle internal output flop, so BRAM stages are
    kept clear of combinational ops to avoid mixing cycle-K data with
    cycle-(K-1) data at the inter-stage register. BRAM and DSP ops may
    share a stage; already-marked DSP ops are preserved.

    Parameters
    ----------
    comb : CombLogic
        Traced combinational logic to transform.
    predicate : callable
        ``predicate(bw_in, bw_out) -> bool``. Bit widths are the
        ``sum(minimal_kif(qint))`` of the lookup's input and output.
    latency_cutoff : float
        Pipelining cutoff (must be > 0).
    pair_within_stage : bool, default False
        Tag promoted lookups with the BRAM-pair hint (``op.impl`` bit 4).
        At codegen time, same-stage BRAM lookups with matching
        ``(bw_in, bw_out)`` geometry are emitted as
        ``lookup_table_block_paired`` modules instead of two solo
        ``lookup_table_block``s, packing onto one RAMB18 tile via the
        dual-port pattern. The functional behaviour is bit-exact; only
        the physical resource mapping shifts. Pairing is strict
        same-stage scope.
    max_iter : int
        Safety cap on the clocked-stage fixed-point iteration.
    relaxed : bool, default False
        Let combinational ops share clocked stages instead of evicting
        them; only ops reading a clocked op's direct input are still
        pushed out. Pass ``relaxed=True`` to :func:`to_pipeline` as well,
        or its isolation safety net will undo the relaxation.
    """
    out = _mark_clocked(
        comb,
        bram_predicate=predicate,
        dsp_predicate=_FALSE_DSP_PREDICATE,
        latency_cutoff=latency_cutoff,
        max_iter=max_iter,
        fn_name='mark_bram',
        relaxed=relaxed,
    )
    if pair_within_stage:
        out = _set_bram_pair_hint(out)
    return out


def _set_bram_pair_hint(comb: CombLogic) -> CombLogic:
    new_ops = [
        op._replace(impl=op.impl | _BRAM_PAIR_HINT_BIT) if _is_bram_op(op) else op
        for op in comb.ops
    ]
    return comb._replace(ops=new_ops)


def mark_dsp(
    comb: CombLogic,
    predicate: Callable[[int, int, int], bool],
    latency_cutoff: float,
    *,
    max_iter: int = 256,
    relaxed: bool = False,
) -> CombLogic:
    """Post-trace DSP promotion of opcode-7 (vmul) ops.

    For every vmul op where ``predicate(bw0, bw1, bw_out)`` returns True,
    set the DSP flag (``op.data`` bit 33) and recompute latency for
    clocked placement. The codegen emits a registered ``a * b`` and tags
    it with the ``use_dsp = "yes"`` synthesis attribute so Vivado infers
    a DSP48E2 slice; the P-register provides the 1-cycle internal flop
    and stage isolation matches :func:`mark_bram`. Already-marked BRAM
    ops are preserved.

    Parameters
    ----------
    comb : CombLogic
        Traced combinational logic to transform.
    predicate : callable
        ``predicate(bw0, bw1, bw_out) -> bool``. Bit widths are the sum
        of the ``kif`` precision of the operands and the output.
    latency_cutoff : float
        Pipelining cutoff (must be > 0).
    max_iter : int
        Safety cap on the clocked-stage fixed-point iteration.
    relaxed : bool, default False
        See :func:`mark_bram`.
    """
    return _mark_clocked(
        comb,
        bram_predicate=_FALSE_BRAM_PREDICATE,
        dsp_predicate=predicate,
        latency_cutoff=latency_cutoff,
        max_iter=max_iter,
        fn_name='mark_dsp',
        relaxed=relaxed,
    )


def _cadd_const_bits(op_data: int) -> int:
    """Magnitude bit width of a cadd constant."""
    mag = abs(int(op_data))
    if mag == 0:
        return 0
    return max(1, int(ceil(log2(mag + 1))))


def mark_dsp_adder(
    comb: CombLogic,
    predicate: Callable[[int, int, int], bool],
    latency_cutoff: float,
    *,
    clocked: bool = False,
    max_ops: int | None = None,
    max_iter: int = 256,
    relaxed: bool = False,
) -> CombLogic:
    """Post-trace DSP-adder promotion of opcode-0/1/4 (vadd, vsub, cadd) ops.

    Wide adders that would otherwise consume a long LUT carry chain can
    be mapped onto a DSP48 slice's 48-bit ALU. Two emission modes:

    * ``clocked=False`` (default): combinational ``shift_adder_dsp_comb``
      with ``use_dsp = "yes"`` on the accumulator. Vivado infers a DSP
      when widths warrant, otherwise falls back to LUT. No latency cost.
    * ``clocked=True``: registered ``shift_adder_dsp``. Each promoted op
      adds one cycle (its own clocked stage; may share with other
      clocked ops whose parent latencies align). Guaranteed DSP placement.

    Candidates are ranked by output bit width (proxy for LUTs saved);
    ``max_ops`` caps the global promotion budget. Already-marked BRAM and
    DSP-mul ops are preserved.

    Parameters
    ----------
    comb : CombLogic
        Traced combinational logic to transform.
    predicate : callable
        ``predicate(bw0, bw1, bw_out) -> bool``. For cadd, ``bw1`` is the
        constant's magnitude bit width.
    latency_cutoff : float
        Pipelining cutoff (must be > 0).
    clocked : bool, default False
        Emit clocked (``True``) or combinational (``False``) DSP-adders.
    max_ops : int | None
        Optional cap on the number of adders promoted.
    max_iter : int
        Safety cap on the clocked-stage fixed-point iteration.
    relaxed : bool, default False
        See :func:`mark_bram`.
    """
    assert latency_cutoff > 0, 'mark_dsp_adder requires a positive latency_cutoff'

    candidates: list[tuple[int, int]] = []  # (bw_out, op_index)
    for i, op in enumerate(comb.ops):
        if op.opcode not in (0, 1, 4) or op.id0 < 0:
            continue
        bw0 = sum(minimal_kif(comb.ops[op.id0].qint))
        if op.opcode == 4:
            bw1 = _cadd_const_bits(op.data)
        else:
            if op.id1 < 0:
                continue
            bw1 = sum(minimal_kif(comb.ops[op.id1].qint))
        bw_out = sum(minimal_kif(op.qint))
        if predicate(bw0, bw1, bw_out):
            candidates.append((bw_out, i))

    candidates.sort(key=lambda t: -t[0])
    if max_ops is not None:
        candidates = candidates[:max_ops]
    chosen = {i for _, i in candidates}

    bit_to_set = _DSP_ADD_BIT if clocked else _DSP_ADD_COMB_BIT
    bit_to_clear = _DSP_ADD_COMB_BIT if clocked else _DSP_ADD_BIT

    new_ops = [
        op._replace(impl=(op.impl & ~bit_to_clear) | bit_to_set) if i in chosen else op
        for i, op in enumerate(comb.ops)
    ]
    flagged = comb._replace(ops=new_ops)

    return _mark_clocked(
        flagged,
        bram_predicate=_FALSE_BRAM_PREDICATE,
        dsp_predicate=_FALSE_DSP_PREDICATE,
        latency_cutoff=latency_cutoff,
        max_iter=max_iter,
        fn_name='mark_dsp_adder',
        relaxed=relaxed,
    )
